"""A backend with cells on a separate GPU: order of creation, budgets, measuring and serving."""

from collections.abc import Callable, Sequence
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import cast

import psutil
import pytest
from worker.test_worker_setup import model_in, table_for

from engine_app import discovery
from engine_app.backends.fake.backend import FakeBackend, FakeConfig
from engine_app.contracts.backend import Availability, BackendPlugin
from engine_app.contracts.enums import ServiceClass, WorkerState
from engine_app.contracts.errors import BackendError
from engine_app.contracts.memory import HOST, MIB, UNIFIED, PoolCapacity
from engine_app.contracts.messages import Finished, Load, ToGateway
from engine_app.contracts.platform import Platform
from engine_app.contracts.requests import Limits, ModelRef
from engine_app.engine import Engine, EngineRequest
from engine_app.engine.calibration import longest_row
from engine_app.platforms.common.system_clock import SystemClock
from engine_app.platforms.fake.platform import FakePlatform
from engine_app.worker.calibration import CalibrationStore, calibration_source, device_of
from engine_app.worker.late_platform import LatePlatform
from engine_app.worker.measuring import MeasureJob, MeasuringFailed, measure
from engine_app.worker.setup import LoadRefused, prepare

GPU = FakeConfig(layout="cells", pool="gpu:0")


@pytest.fixture
def order() -> list[str]:
    return []


@pytest.fixture
def build(tmp_path: Path, order: list[str]) -> Callable[..., Engine]:
    def make(config: FakeConfig, budgets: dict[str, int] | None = None) -> Engine:
        def backend() -> FakeBackend:
            order.append("backend")
            return FakeBackend(config)

        def platform(*, separate_gpu: bool = False) -> Platform:
            order.append(f"platform beside gpu: {separate_gpu}")
            return FakePlatform(tmp_path, SystemClock(), separate_gpu=separate_gpu)

        model = model_in(tmp_path / "m")
        CalibrationStore(FakePlatform(tmp_path)).write(model, table_for(model))
        engine, _ = prepare(
            Load(model=model, budgets=budgets),
            plugins={"real": BackendPlugin("real", lambda: Availability(True), backend)},
            platform=cast(Platform, LatePlatform(platform)),
            clock=SystemClock(),
            emit=lambda message: None,
        )
        engine.load(model)
        return engine

    return make


def test_the_backend_decides_the_name_of_system_memory(
    build: Callable[..., Engine], order: list[str]
) -> None:
    engine = build(GPU)
    assert order == ["backend", "platform beside gpu: True"]
    pools = {pool.id: pool.budget for pool in engine.report().pools}
    # 80% of the GPU and a quarter of system memory, both 24 GiB. The cells need no budget.
    assert pools["gpu:0"] == 19_660 * MIB and pools[HOST] == 6144 * MIB
    assert pools["cells:gpu:0"] == GPU.cells * GPU.bytes_per_token
    engine.close()


def test_without_a_gpu_nothing_changes(build: Callable[..., Engine], order: list[str]) -> None:
    engine = build(FakeConfig())
    assert order == ["backend", "platform beside gpu: False"]
    assert {pool.id for pool in engine.report().pools} == {UNIFIED}
    engine.close()


def test_a_budget_for_a_pool_that_is_not_there_is_never_dropped(
    build: Callable[..., Engine],
) -> None:
    with pytest.raises(LoadRefused, match=r"no memory pool 'unified'.*host, gpu:0"):
        build(GPU, {UNIFIED: 4096 * MIB})


def test_a_status_request_before_the_model_does_not_fix_the_platform(tmp_path: Path) -> None:
    seen: list[bool] = []

    def create(*, separate_gpu: bool = False) -> Platform:
        seen.append(separate_gpu)
        return FakePlatform(tmp_path, separate_gpu=separate_gpu)

    late = LatePlatform(create)
    assert seen == []
    assert late.pressure_source == late.pressure_source == "native"
    real = late.settle(separate_gpu=True)
    assert seen == [False, True]
    assert late.pools() == real.pools() and real.pools()[0].id == HOST


class UnreadableGpu(FakeBackend):
    def device_pools(self) -> Sequence[PoolCapacity]:
        raise BackendError("NVML cannot read the GPU")


def _prepare(model: ModelRef, plugin: BackendPlugin, platform: FakePlatform) -> None:
    prepare(
        Load(model=model),
        plugins={plugin.name: plugin},
        platform=platform,
        clock=SystemClock(),
        emit=lambda message: None,
    )


def test_an_unreadable_gpu_is_not_blamed_on_the_model(tmp_path: Path) -> None:
    plugin = BackendPlugin("gpu", lambda: Availability(True), UnreadableGpu)
    with pytest.raises(LoadRefused, match="driver"):
        _prepare(MODEL, plugin, FakePlatform(tmp_path))


def test_memory_measured_on_another_gpu_is_refused(gpu: None, tmp_path: Path) -> None:
    platform = FakePlatform(tmp_path, separate_gpu=True)
    old, new = (Availability(True, device=f"GPU {n}, 8,192 MiB") for n in ("A", "B"))
    table = measure(MeasureJob(MODEL, {UNIFIED: 100 * MIB}, ONE, automatic=True)).table
    table = replace(table, source=calibration_source(MODEL, device_of(old)))
    CalibrationStore(platform).write(MODEL, table)
    create = partial(FakeBackend, GPU)
    with pytest.raises(LoadRefused, match="has not been measured"):
        _prepare(MODEL, BackendPlugin("gpu", lambda: new, create), platform)
    with pytest.raises(LoadRefused, match="files"):  # The table counts, so the next check runs.
        _prepare(MODEL, BackendPlugin("gpu", lambda: old, create), platform)


# Measuring


@pytest.fixture
def gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    plugin = BackendPlugin("gpu", lambda: Availability(True), lambda: FakeBackend(GPU))
    monkeypatch.setattr(discovery, "backends", lambda: {"gpu": plugin})


MODEL = ModelRef("coder", "gpu", Path("fake-model"), "0")
ONE = Limits(max_active=1)


def test_an_automatic_budget_is_replaced_by_that_of_the_gpu(gpu: None) -> None:
    job = MeasureJob(MODEL, {UNIFIED: 100 * MIB}, ONE, automatic=True)
    assert longest_row(measure(job).table, 256) == GPU.context_tokens


def test_a_chosen_budget_holds_for_the_gpu_or_is_refused(gpu: None) -> None:
    with pytest.raises(MeasuringFailed, match="does not fit"):
        measure(MeasureJob(MODEL, {"gpu:0": 1024 * MIB, HOST: 2048 * MIB}, ONE))
    with pytest.raises(MeasuringFailed, match="no memory pool 'unified'"):
        measure(MeasureJob(MODEL, {UNIFIED: 4096 * MIB}, ONE))


def test_a_tiny_gguf_model_is_measured_and_then_served(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("llama_cpp", reason="llama-cpp-python is not installed")
    # One compute thread. More are many times slower when other tests run beside this one.
    monkeypatch.setattr(psutil, "cpu_count", lambda logical=True: 1)
    from backends.llamacpp.tiny_gguf import write_gguf

    model = ModelRef("tiny", "llamacpp", write_gguf(tmp_path / "tiny.gguf"), "0")
    limits = Limits(max_active=2, reserve_prompt_tokens=256, reserve_output_tokens=64)
    platform = FakePlatform(tmp_path, SystemClock(), pressure_source="estimated")
    result = measure(MeasureJob(model, {UNIFIED: 4096 * MIB}, limits))
    assert result.complete and longest_row(result.table, 256, rows=2) == 4096
    CalibrationStore(platform).write(model, result.table)

    sent: list[ToGateway] = []
    engine, backend = prepare(
        Load(model=model, budgets={UNIFIED: 4096 * MIB}, limits=limits),
        plugins=discovery.backends(),
        platform=platform,
        clock=SystemClock(),
        emit=sent.append,
    )
    if backend.device_pools():
        pytest.skip("this test is for a computer without a GPU")
    engine.load(model)
    assert engine.state is WorkerState.READY
    engine.submit(EngineRequest("r", "client", ServiceClass.NORMAL, (5,) * 700, 8))
    for _ in range(200):
        engine.tick()
        if not engine.report().requests:
            break
    (done,) = [message for message in sent if isinstance(message, Finished)]
    assert done.usage.completion_tokens == 8
    engine.close()
