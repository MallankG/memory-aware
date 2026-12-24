"""Systems under test. To add one, write an adapter and add a line to TARGETS."""

import importlib.util
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

import psutil

from engine_app import discovery
from engine_app.contracts.backend import ModelBackend, ModelInfo
from engine_app.contracts.memory import MIB, UNIFIED, PoolId
from engine_app.contracts.requests import Limits, ModelRef
from engine_app.engine.calibration import home_pool, layout_model
from engine_app.memory import CalibrationTable, LayoutMemoryModel, synthetic_table

from ..target import Target
from .engine import EngineTarget
from .fifo import FifoTarget
from .mlx_lm import MlxLmTarget

FAKE = "fake"
FAKE_BUDGET = 8192 * MIB


class SetupError(Exception):
    """The requested benchmark cannot run. The message is safe to show."""


@dataclass(frozen=True, slots=True)
class Spec:
    """Everything needed to build a target. Sent to a child process, so it must pickle."""

    target: str
    backend: str = FAKE
    model_path: Path | None = None
    alias: str = "fake"
    revision: str = "0"
    budget_bytes: int | None = None
    """Budget of the device pool. None picks the automatic budget of PRD section 7."""
    limits: Limits = field(default_factory=Limits)
    calibration: CalibrationTable | None = None
    """Measured temporary memory. A real backend needs it for every target that has a budget."""

    @property
    def simulated(self) -> bool:
        return self.backend == FAKE


def _synthetic(spec: Spec, info: ModelInfo, home: PoolId) -> LayoutMemoryModel:
    table = synthetic_table(
        info.geometry,
        max_rows=spec.limits.max_active,
        max_positions=info.context_tokens,
        other_groups_bytes=512 * MIB,
    )
    return layout_model(info, table, home)


def _measured(spec: Spec, info: ModelInfo, home: PoolId) -> LayoutMemoryModel:
    if spec.calibration is None:
        raise SetupError("measure the memory of this model first")
    return layout_model(info, spec.calibration, home)


MEMORY_MODELS: Mapping[str, Callable[[Spec, ModelInfo, PoolId], LayoutMemoryModel]] = {
    FAKE: _synthetic,
    "mlx": _measured,
    "llamacpp": _measured,
}
"""Every target with a memory budget takes its prices from here, so all use the same table."""
PRICED = ("fifo", "engine")
"""Those targets."""


def create_backend(spec: Spec) -> tuple[ModelBackend, ModelRef]:
    """For targets that use a ModelBackend."""
    plugin = discovery.backends().get(spec.backend)
    if plugin is None:
        raise SetupError(f"no backend named {spec.backend!r} is installed")
    if not (available := plugin.probe()).ok:
        raise SetupError(f"backend {spec.backend!r} is not available: {available.reason}")
    path = spec.model_path or Path("fake-model")
    return plugin.create(), ModelRef(spec.alias, spec.backend, path, spec.revision)


def budgets(spec: Spec, backend: ModelBackend) -> dict[str, int]:
    devices = backend.device_pools()
    result: dict[str, int] = {}
    for pool in devices:
        size = pool.total * 80 // 100 - pool.used_by_others
        size = min(max(size, 1024 * MIB), pool.total * 95 // 100)
        result[pool.id] = size if spec.budget_bytes is None else spec.budget_bytes
    if devices:
        return result
    if spec.budget_bytes is not None:
        return {UNIFIED: spec.budget_bytes}
    if spec.simulated:
        return {UNIFIED: FAKE_BUDGET}
    ram = psutil.virtual_memory().total
    return {UNIFIED: min(max(ram // 2, 1024 * MIB), ram * 75 // 100)}


def _priced(spec: Spec, build: Callable[..., Target]) -> Target:
    memory = MEMORY_MODELS.get(spec.backend)
    if memory is None:
        raise SetupError(f"no memory model is connected for backend {spec.backend!r} yet")
    backend, model = create_backend(spec)
    return build(
        backend,
        model,
        budgets(spec, backend),
        lambda info: memory(spec, info, home_pool(backend)),
        spec.limits,
        not spec.simulated,
    )


def _mlx_lm(spec: Spec) -> Target:
    if spec.backend != "mlx" or spec.model_path is None:
        raise SetupError("mlx_lm runs a real model: use the mlx backend and give a model path")
    if importlib.util.find_spec("mlx_lm") is None:
        raise SetupError("mlx_lm is not installed on this system")
    return MlxLmTarget(spec.model_path, spec.limits)


TARGETS: Mapping[str, Callable[[Spec], Target]] = {
    "fifo": lambda spec: _priced(spec, FifoTarget),
    "mlx_lm": _mlx_lm,
    "engine": lambda spec: _priced(spec, EngineTarget),
}


def create(spec: Spec) -> Target:
    if spec.target not in TARGETS:
        raise SetupError(f"unknown target {spec.target!r}, choose from {', '.join(TARGETS)}")
    return TARGETS[spec.target](spec)
