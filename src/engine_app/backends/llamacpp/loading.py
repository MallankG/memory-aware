"""Opens a GGUF file and decides how many cache cells fit the budget."""

import re
from dataclasses import dataclass
from pathlib import Path

import psutil

from engine_app.contracts.errors import AllocationFailed, BackendError
from engine_app.contracts.memory import MIB, UNIFIED, CacheGeometry, Pool, PoolId

from . import native
from .gpu import GpuMemory
from .tokenizer import LlamaCppTokenizer

MAX_ROWS_PER_GROUP = 16
MAX_GROUPS = 8
MOST_CELLS = 65_536
FEWEST_CELLS = 1024
PROCESS_ALLOWANCE = 512 * MIB
"""For Python and its libraries, which count against a shared memory budget."""
VALUE_BYTES = 2
"""The cache holds 16-bit numbers, the default of llama.cpp."""


@dataclass(slots=True)
class LoadedModel:
    model: native.Model
    context: native.Context
    tokenizer: LlamaCppTokenizer
    geometry: CacheGeometry
    cells_pool: Pool
    context_tokens: int
    device_bytes: int
    """Buffers in the pool that holds the cache."""
    host_bytes: int
    """Buffers in system memory beside a separate GPU."""


def model_file(path: Path) -> Path:
    """The file itself, or the only model in a folder. A split model gives its first part."""
    if path.is_file():
        return path
    files = sorted(path.glob("*.gguf"))
    first = [
        f for f in files if not re.search(r"-\d{5}-of-\d{5}$", f.stem) or "-00001-of-" in f.stem
    ]
    if len(first) != 1:
        raise BackendError(f"the model folder must hold one GGUF model, not {len(first)}")
    return first[0]


def weight_bytes(file: Path) -> int:
    parts = file.parent.glob(re.sub(r"-00001-of-", "-*-of-", file.name))
    return sum(part.stat().st_size for part in parts)


def headroom(budget: int) -> int:
    """What the engine keeps free: its margin and the smallest temporary memory it assumes.

    From PRD section 7. If the cells took this space too, no request could ever start.
    """
    return max(384 * MIB, -(-budget // (10 * MIB)) * MIB) + 256 * MIB


def choose_cells(budget: int | None, fixed: int, bytes_per_token: int) -> int:
    """The most cells beside `fixed` bytes. Can be too few to be useful."""
    if budget is None:
        return MOST_CELLS
    free = budget - headroom(budget) - fixed
    return min(MOST_CELLS, max(0, free) // bytes_per_token) // native.CELL_STEP * native.CELL_STEP


def load_local(
    path: Path, budget: int | None, device: native.Device | None, gpu: GpuMemory | None
) -> LoadedModel:
    file = model_file(path)
    if budget is not None and weight_bytes(file) > budget:
        raise AllocationFailed("the model does not fit its budget")
    tokenizer = LlamaCppTokenizer(native.Model(file, vocab_only=True))
    if gpu is not None:
        gpu.loading()
    model = native.Model(file, device)
    try:
        per_token = bytes_per_token(model)
        weights, _ = split(model.buffers, device)
        fixed = weights + (0 if gpu else PROCESS_ALLOWANCE)
        cells = choose_cells(budget, fixed, per_token)
        while True:
            if cells < FEWEST_CELLS:
                raise AllocationFailed("the budget leaves no room for a cache beside the model")
            context = _create(model, cells)
            try:
                buffers = {**model.buffers, **context.buffers}
                check_cache(context, per_token)
                inside, outside = split(buffers, device)
                if gpu is not None:
                    gpu.loaded(inside)
                    fixed = gpu.in_use(inside) - context.cells * per_token
                else:
                    fixed = inside - context.cells * per_token + PROCESS_ALLOWANCE
                # The working buffers are only known now, and may need some of the cells.
                fitting = choose_cells(budget, fixed, per_token)
            except BaseException:
                context.close()
                raise
            if fitting >= cells:
                break
            context.close()
            # A smaller cache also needs smaller working buffers, so do not give up at once.
            smaller = cells // 2 // native.CELL_STEP * native.CELL_STEP
            cells = fitting if fitting >= FEWEST_CELLS else smaller
    except BaseException:
        model.free()
        raise
    pool: PoolId = "gpu:0" if device else UNIFIED
    size = context.cells * per_token
    cells_pool = Pool(f"cells:{pool}", "cells", total=size, budget=size)
    return LoadedModel(
        model=model,
        context=context,
        tokenizer=tokenizer,
        geometry=CacheGeometry("cells", per_token, 1, cells_pool.id),
        cells_pool=cells_pool,
        context_tokens=min(model.context_tokens, context.cells),
        device_bytes=inside,
        host_bytes=outside,
    )


def _create(model: native.Model, cells: int) -> native.Context:
    return native.Context(
        model,
        cells,
        sequences=MAX_ROWS_PER_GROUP * MAX_GROUPS,
        # The threads wait for each other in busy loops. With one per core, a single other
        # program can slow every step down many times.
        threads=max(1, (psutil.cpu_count(logical=False) or 1) - 1),
    )


def split(buffers: dict[tuple[str, str], int], device: native.Device | None) -> tuple[int, int]:
    """Bytes in the pool of the cache, and in system memory beside it."""
    total = sum(buffers.values())
    if device is None:
        return total, 0
    inside = sum(size for (place, _), size in buffers.items() if place == device.name)
    return inside, total - inside


def bytes_per_token(model: native.Model) -> int:
    """2 x layers x KV heads x head width x bytes per value, from the file's own description."""
    if not model.is_plain_decoder:
        raise BackendError("this kind of model is not supported")
    kind = model.text("general.architecture")

    def number(name: str) -> int | None:
        return model.number(f"{kind}.{name}")

    layers, heads = number("block_count"), number("attention.head_count")
    width = number("embedding_length")
    if not layers or not heads or not width:
        raise BackendError("the model file does not describe its cache")
    kv_heads = number("attention.head_count_kv") or heads
    key = number("attention.key_length") or width // heads
    value = number("attention.value_length") or width // heads
    return layers * kv_heads * (key + value) * VALUE_BYTES


def check_cache(context: native.Context, per_token: int) -> None:
    """Compare the cache that was really created with the price of its cells.

    This also refuses models with a sliding window, shared layers or a compressed cache if
    their cells cost something else.
    """
    sizes = [size for (_, use), size in context.buffers.items() if use == "KV"]
    if not sizes:
        raise BackendError("this llama.cpp version reports its buffers differently")
    expected = context.cells * per_token
    if abs(sum(sizes) - expected) > len(sizes) * MIB // 100:
        raise BackendError(
            f"the cache uses {sum(sizes)} bytes but the model file implies {expected}"
        )
