"""llama.cpp behind the ModelBackend contract, with one context for all groups.

Every row is a sequence in one shared cache of fixed size. A group is only a list of rows, so a
step of one group never touches another.
"""

import contextlib
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from engine_app.contracts.backend import (
    BackendMemory,
    Capabilities,
    GroupId,
    ModelInfo,
    RowProgress,
    RowSpec,
    StepResult,
)
from engine_app.contracts.enums import FinishReason
from engine_app.contracts.errors import (
    BackendError,
    CapacityExceeded,
    DeviceLost,
    UnknownGroup,
    UnknownRow,
)
from engine_app.contracts.memory import HOST, UNIFIED, Bytes, PoolCapacity, PoolId
from engine_app.contracts.requests import ModelRef, RequestId

from . import native
from .gpu import GpuMemory, GpuReading, NvmlReader
from .loading import MAX_GROUPS, MAX_ROWS_PER_GROUP, LoadedModel, load_local
from .tokenizer import LlamaCppTokenizer


@dataclass(slots=True)
class _Row:
    spec: RowSpec
    sequence: int
    sampler: native.Sampler
    consumed: int = 0
    produced: int = 0
    last: int = 0
    """The newest reply token. It enters the cache in the next step."""

    @property
    def cells(self) -> int:
        return self.consumed + max(0, self.produced - 1)

    @property
    def positions(self) -> int:
        return len(self.spec.prompt) + self.spec.max_output_tokens


@dataclass(slots=True)
class _Group:
    rows: dict[RequestId, _Row] = field(default_factory=dict)
    failed: bool = False


class LlamaCppBackend:
    def __init__(self) -> None:
        self._device = native.cuda_device()
        self._gpu = _gpu_memory(self._device) if self._device else None
        self._groups: dict[GroupId, _Group] = {}
        self._free = list(range(MAX_ROWS_PER_GROUP * MAX_GROUPS))
        """Sequence numbers without a row."""
        self._loaded: LoadedModel | None = None
        self._owner: int | None = None
        self._lost = False
        self._highest = 0

    # Loading

    def device_pools(self) -> Sequence[PoolCapacity]:
        if self._gpu is None:
            return ()
        total, others = self._gpu.capacity()
        return (PoolCapacity(self._pool, "device", total, others),)

    def load(self, model: ModelRef, budgets: Bytes) -> ModelInfo:
        if self._loaded is not None:
            raise BackendError("a model is already loaded")
        self._owner = threading.get_ident()
        loaded = load_local(model.path, budgets.get(self._pool), self._device, self._gpu)
        self._loaded = loaded
        return ModelInfo(model.alias, loaded.context_tokens, loaded.geometry, loaded.cells_pool)

    def tokenizer(self) -> LlamaCppTokenizer:
        return self._model().tokenizer

    def capabilities(self) -> Capabilities:
        return Capabilities(
            max_rows_per_group=MAX_ROWS_PER_GROUP,
            max_groups=MAX_GROUPS,
            dynamic_chunk=True,
            mixed_step=True,
        )

    # Groups and rows

    def create_group(self, group: GroupId) -> None:
        self._check_owner()
        if group in self._groups:
            raise CapacityExceeded(f"group {group} already exists")
        if len(self._groups) >= MAX_GROUPS:
            raise CapacityExceeded("too many groups")
        self._groups[group] = _Group()

    def add_row(self, group: GroupId, row: RowSpec) -> None:
        held = self._usable(group)
        loaded = self._model()
        everyone = [other for g in self._groups.values() for other in g.rows.values()]
        if any(row.request_id == other.spec.request_id for other in everyone):
            raise CapacityExceeded(f"row {row.request_id} already exists")
        if len(held.rows) >= MAX_ROWS_PER_GROUP:
            raise CapacityExceeded("too many rows in the group")
        if not row.prompt or row.max_output_tokens < 1:
            raise CapacityExceeded("a row needs a prompt and an output limit")
        new = _Row(
            row, self._free[-1], native.Sampler(row.sampling.temperature, row.sampling.top_p)
        )
        if new.positions > loaded.context_tokens:
            raise CapacityExceeded("the row exceeds the model context")
        # Running out of cells in the middle of a reply would cost a whole group.
        if sum(other.positions for other in (*everyone, new)) > loaded.context.cells:
            raise CapacityExceeded("the cache has too few free cells for the row")
        if min(row.prompt) < 0 or max(row.prompt) >= loaded.model.vocabulary:
            raise CapacityExceeded("the prompt has a token the model does not know")
        self._free.pop()
        held.rows[row.request_id] = new

    def step(self, group: GroupId, chunk_tokens: int) -> StepResult:
        held = self._usable(group)
        if chunk_tokens < 1:
            raise CapacityExceeded("chunk_tokens must be positive")
        if not held.rows:
            return StepResult()
        feeds = [_feed(row, chunk_tokens) for row in held.rows.values()]
        context = self._model().context
        chosen = self._run(held, lambda: context.run(feeds))
        progress = []
        for row, feed in zip(list(held.rows.values()), feeds, strict=True):
            used = len(feed.tokens) if row.consumed < len(row.spec.prompt) else 0
            row.consumed += used
            tokens: tuple[int, ...] = ()
            finish = None
            if feed.sampler is not None:
                row.last = chosen[row.sequence]
                row.produced += 1
                tokens = (row.last,)
                if row.last in row.spec.end_token_ids:
                    finish = FinishReason.STOP
                elif row.produced >= row.spec.max_output_tokens:
                    finish = FinishReason.LENGTH
            progress.append(RowProgress(row.spec.request_id, used, tokens, finish))
        self._drop(held, [p.request_id for p in progress if p.finish is not None])
        return StepResult(tuple(progress))

    def remove_rows(self, group: GroupId, rows: Sequence[RequestId]) -> None:
        held = self._usable(group)
        for request_id in rows:
            if request_id not in held.rows:
                raise UnknownRow(request_id)
        self._drop(held, list(dict.fromkeys(rows)))

    def destroy_group(self, group: GroupId) -> None:
        held = self._group(group)
        try:
            self._drop(held, list(held.rows))
        finally:
            del self._groups[group]

    # Memory

    def release_unused(self) -> None:
        """Nothing to do. llama.cpp keeps no spare buffers, and the cells stay reserved."""
        self._check_owner()

    def synchronize(self) -> None:
        self._check_owner()
        self._model().context.synchronize()

    def measure(self) -> BackendMemory:
        self.synchronize()
        loaded = self._model()
        active = {self._pool: loaded.device_bytes}
        if self._gpu is not None:
            active = {self._pool: self._gpu.in_use(loaded.device_bytes), HOST: loaded.host_bytes}
        # Buffers never shrink while a model is loaded, so a peak is still visible afterwards.
        size = active[self._pool]
        peak = {**active, self._pool: max(size, self._highest)}
        self._highest = size
        cells = sum(row.cells for g in self._groups.values() for row in g.rows.values())
        live = {loaded.cells_pool.id: cells * loaded.geometry.bytes_per_token}
        return BackendMemory(active, dict.fromkeys(active, 0), peak, live)

    def close(self) -> None:
        if self._loaded is None:
            return
        self._check_thread()
        loaded, self._loaded = self._loaded, None
        self._groups.clear()
        self._free = list(range(MAX_ROWS_PER_GROUP * MAX_GROUPS))
        self._lost = False
        self._highest = 0
        loaded.context.close()
        loaded.model.free()

    # Internals

    @property
    def _pool(self) -> PoolId:
        return "gpu:0" if self._device else UNIFIED

    def _model(self) -> LoadedModel:
        if self._loaded is None:
            raise BackendError("no model is loaded")
        return self._loaded

    def _check_owner(self) -> None:
        self._model()
        self._check_thread()
        if self._lost:
            raise DeviceLost("the device failed earlier")

    def _check_thread(self) -> None:
        if threading.get_ident() != self._owner:
            raise BackendError("the backend was used from another thread")

    def _group(self, group: GroupId) -> _Group:
        self._check_owner()
        try:
            return self._groups[group]
        except KeyError:
            raise UnknownGroup(group) from None

    def _usable(self, group: GroupId) -> _Group:
        held = self._group(group)
        if held.failed:
            raise BackendError(f"group {group} failed earlier and can only be destroyed")
        return held

    def _run[T](self, held: _Group, work: Callable[[], T]) -> T:
        """Do device work for a group and give the group up if it fails."""
        try:
            return work()
        except DeviceLost:
            self._lost = True
            raise
        except BackendError:
            # A batch can fail halfway, so the rows no longer match their cells.
            held.failed = True
            with contextlib.suppress(BackendError):
                self._drop(held, list(held.rows))
            raise

    def _drop(self, held: _Group, rows: Sequence[RequestId]) -> None:
        context = self._model().context
        for request_id in rows:
            sequence = held.rows[request_id].sequence
            context.remove(sequence)
            del held.rows[request_id]
            self._free.append(sequence)


def _feed(row: _Row, chunk_tokens: int) -> native.Feed:
    prompt = row.spec.prompt
    if row.consumed == len(prompt):
        return native.Feed(row.sequence, row.cells, (row.last,), row.sampler)
    end = min(len(prompt), row.consumed + chunk_tokens)
    # The step that finishes the prompt also gives the first token.
    sampler = row.sampler if end == len(prompt) else None
    return native.Feed(row.sequence, row.consumed, prompt[row.consumed : end], sampler)


def _gpu_memory(device: native.Device) -> GpuMemory:
    if device.pci_id is not None:
        with contextlib.suppress(OSError):
            return GpuMemory(NvmlReader(device.pci_id))

    def read() -> GpuReading:
        free, total = native.device_memory(device)
        return GpuReading(total, total - free, None)

    return GpuMemory(read)
