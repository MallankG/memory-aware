"""Everything that can refuse a model before its weights are opened."""

from collections.abc import Callable, Mapping
from pathlib import Path

import engine_app.policy as policy
from engine_app.contracts.backend import (
    BackendPlugin,
    ModelBackend,
    ModelInfo,
    RowSpec,
    Tokenizer,
)
from engine_app.contracts.memory import MIB, PoolId
from engine_app.contracts.messages import Load, ToGateway
from engine_app.contracts.platform import Clock, Platform
from engine_app.contracts.requests import ChatMessage, Limits, ModelRef
from engine_app.engine import Engine, LearningModel, Ledger
from engine_app.memory import (
    CalibrationTable,
    LayoutMemoryModel,
    ReservationLedger,
    safety_margin,
    synthetic_table,
)

from .budgets import BadBudget, choose_budgets
from .calibration import CalibrationStore, calibration_source

FAKE = "fake"
"""The only backend that may run without measured memory."""
_WEIGHTS = (".safetensors", ".gguf")
_WARM_UP_TOKENS = 64


class LoadRefused(Exception):
    """This model cannot run here, now or after a restart. The message is safe to show."""


def prepare(
    command: Load,
    *,
    plugins: Mapping[str, BackendPlugin],
    platform: Platform,
    clock: Clock,
    emit: Callable[[ToGateway], None],
) -> tuple[Engine, ModelBackend]:
    """Build an engine that is ready for load(). Raises LoadRefused."""
    model, limits = command.model, command.limits
    plugin = plugins.get(model.backend)
    if plugin is None:
        raise LoadRefused(f"There is no backend named {model.backend!r}.")
    if not (available := plugin.probe()).ok:
        raise LoadRefused(f"The {model.backend} backend cannot run here: {available.reason}.")
    table = None
    if model.backend != FAKE:
        table = CalibrationStore(platform).find(model, calibration_source(model, available.reason))
        if table is None:
            raise LoadRefused(
                f"The memory use of {model.alias!r} has not been measured with this machine, "
                f"model revision and library version. Run: engine calibrate {model.alias}"
            )
    backend = plugin.create()
    devices = backend.device_pools()
    pools = (*platform.pools(), *devices)
    try:
        budgets = choose_budgets(pools, command.budgets)
    except BadBudget as error:
        raise LoadRefused(str(error)) from None
    # Weights live on the device if it has memory of its own.
    home = (devices or pools)[0].id
    if model.backend != FAKE:
        check_load_peak(model, budgets[home])

    def memory(info: ModelInfo) -> tuple[LearningModel, Ledger]:
        """Runs after loading and before the engine measures its idle baseline."""
        warm_up(backend, backend.tokenizer(), limits.chunk_tokens)
        return _memory(info, table or _invented(info, limits), home)

    engine = Engine(
        backend=backend,
        platform=platform,
        clock=clock,
        policy=policy,
        memory=memory,
        budgets=budgets,
        emit=emit,
        limits=limits,
    )
    return engine, backend


def check_load_peak(model: ModelRef, budget: int) -> None:
    """MEM-7. Looks at file sizes only, so no weight file is opened."""
    weights = weight_bytes(model.path)
    if weights == 0:
        raise LoadRefused(f"The files of {model.alias!r} are missing.")
    needed = weights + safety_margin(budget)
    if needed > budget:
        raise LoadRefused(
            f"Loading {model.alias!r} needs about {-(-needed // MIB):,} MiB. "
            f"The budget is {budget // MIB:,} MiB. Choose a smaller model or a larger budget."
        )


def weight_bytes(path: Path) -> int:
    try:
        files = [path] if path.is_file() else [p for p in path.iterdir() if p.suffix in _WEIGHTS]
        return sum(file.stat().st_size for file in files)
    except OSError:
        return 0


def warm_up(backend: ModelBackend, tokenizer: Tokenizer, chunk_tokens: int) -> None:
    """Run one short request, so that memory allocated once belongs to the idle baseline."""
    prompt = tokenizer.render([ChatMessage("user", "Hello")])[:_WARM_UP_TOKENS]
    group = 0  # The policy numbers its groups from 1.
    backend.create_group(group)
    backend.add_row(group, RowSpec("warm-up", tuple(prompt), 4))
    while backend.step(group, chunk_tokens).rows:
        pass
    backend.destroy_group(group)
    backend.synchronize()
    backend.release_unused()


def _memory(info: ModelInfo, table: CalibrationTable, home: PoolId) -> tuple[LearningModel, Ledger]:
    cells = info.geometry.layout == "cells"
    model = LayoutMemoryModel(info.geometry, table, home if cells else None)
    return model, ReservationLedger(model)


def _invented(info: ModelInfo, limits: Limits) -> CalibrationTable:
    return synthetic_table(
        info.geometry,
        max_rows=limits.max_active,
        max_positions=info.context_tokens,
        other_groups_bytes=512 * MIB,
        max_chunk_tokens=limits.chunk_tokens,
    )
