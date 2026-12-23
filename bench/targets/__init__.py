"""Systems under test. To add one, write an adapter and add a line to TARGETS."""

import importlib.util
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

import psutil

from engine_app import discovery
from engine_app.backends.fake.memory_model import FakeMemoryModel
from engine_app.contracts.backend import ModelBackend, ModelInfo
from engine_app.contracts.memory import MIB, UNIFIED, MemoryModel
from engine_app.contracts.requests import Limits, ModelRef

from ..target import Target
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

    @property
    def simulated(self) -> bool:
        return self.backend == FAKE


MEMORY_MODELS: dict[str, Callable[[ModelInfo], MemoryModel]] = {
    # WP-07 adds the calibrated model of engine_app.memory for real backends here.
    FAKE: lambda info: FakeMemoryModel(info.geometry),
}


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


def _fifo(spec: Spec) -> Target:
    memory = MEMORY_MODELS.get(spec.backend)
    if memory is None:
        raise SetupError(f"no memory model is connected for backend {spec.backend!r} yet")
    backend, model = create_backend(spec)
    sizes = budgets(spec, backend)
    return FifoTarget(backend, model, sizes, memory, spec.limits, warm_up=not spec.simulated)


def _mlx_lm(spec: Spec) -> Target:
    if spec.backend != "mlx" or spec.model_path is None:
        raise SetupError("mlx_lm runs a real model: use the mlx backend and give a model path")
    if importlib.util.find_spec("mlx_lm") is None:
        raise SetupError("mlx_lm is not installed on this system")
    return MlxLmTarget(spec.model_path, spec.limits)


TARGETS: Mapping[str, Callable[[Spec], Target]] = {"fifo": _fifo, "mlx_lm": _mlx_lm}


def create(spec: Spec) -> Target:
    if spec.target not in TARGETS:
        raise SetupError(f"unknown target {spec.target!r}, choose from {', '.join(TARGETS)}")
    return TARGETS[spec.target](spec)
