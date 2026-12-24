"""Budgets, the load check and the stored calibration."""

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest

from bench.runner import calibration_source as bench_source
from bench.targets import Spec
from engine_app import discovery
from engine_app.backends.fake.backend import FakeBackend, FakeConfig
from engine_app.contracts.backend import Availability, BackendPlugin, ModelInfo
from engine_app.contracts.enums import WorkerState
from engine_app.contracts.memory import MIB, UNIFIED, Bytes, PoolCapacity
from engine_app.contracts.messages import Load, Ready, ToGateway
from engine_app.contracts.requests import ModelRef
from engine_app.engine import Engine
from engine_app.memory import CalibrationPoint, CalibrationTable
from engine_app.memory.calibration import OPERATION_KINDS
from engine_app.platforms.common.system_clock import SystemClock
from engine_app.platforms.fake.platform import FakePlatform
from engine_app.worker.budgets import BadBudget, choose_budgets
from engine_app.worker.calibration import CalibrationStore, calibration_source
from engine_app.worker.setup import LoadRefused, prepare

RAM = PoolCapacity(UNIFIED, "unified", 16_384 * MIB)
GPU = PoolCapacity("gpu:0", "device", 12_000 * MIB, used_by_others=1_000 * MIB)
HOST = PoolCapacity("host", "host", 32_768 * MIB)


def test_mem_06_automatic_budgets_follow_the_table() -> None:
    assert choose_budgets([RAM], None) == {UNIFIED: 8_192 * MIB}
    assert choose_budgets([HOST, GPU], None) == {"host": 8_192 * MIB, "gpu:0": 8_600 * MIB}
    small = replace(RAM, total=1_600 * MIB)
    assert choose_budgets([small], None) == {UNIFIED: 1_024 * MIB}
    tiny = replace(RAM, total=1_000 * MIB)
    assert choose_budgets([tiny], None) == {UNIFIED: 750 * MIB}


def test_mem_06_overrides_are_checked_and_missing_pools_filled_in() -> None:
    chosen = choose_budgets([HOST, GPU], {"gpu:0": 2_048 * MIB})
    assert chosen == {"host": 8_192 * MIB, "gpu:0": 2_048 * MIB}
    assert choose_budgets([RAM], {UNIFIED: 1_024 * MIB}) and choose_budgets(
        [RAM], {UNIFIED: 12_288 * MIB}
    )
    for size in (1_023, 12_289):
        with pytest.raises(BadBudget, match=r"between 1,024 and 12,288 MiB"):
            choose_budgets([RAM], {UNIFIED: size * MIB})
    with pytest.raises(BadBudget, match="This machine has: unified"):
        choose_budgets([RAM], {"gpu:0": 2_048 * MIB})
    with pytest.raises(BadBudget, match="No memory was assigned"):
        choose_budgets([RAM], {})


# Calibration store


def model_in(folder: Path, weights: int = MIB, backend: str = "real") -> ModelRef:
    folder.mkdir(exist_ok=True)
    with (folder / "model.safetensors").open("wb") as file:
        file.truncate(weights)  # Sparse, so it takes no space.
    return ModelRef("coder", backend, folder, "rev-1")


def table_for(model: ModelRef, device: str = "") -> CalibrationTable:
    points = tuple(
        CalibrationPoint(kind, rows=8, chunk_tokens=256, positions=32_768, peak=300 * MIB)
        for kind in OPERATION_KINDS
    )
    return CalibrationTable(calibration_source(model, device), points)


def test_a_stored_table_is_private_and_comes_back_unchanged(tmp_path: Path) -> None:
    platform = FakePlatform(tmp_path)
    store, model = CalibrationStore(platform), model_in(tmp_path / "m")
    table = table_for(model)
    assert store.find(model, table.source) is None
    store.write(model, table)
    assert store.find(model, table.source) == table
    assert store.path(model).parent == tmp_path / "data" / "calibration"
    assert platform.is_private(store.path(model))


def test_a_table_for_other_facts_or_a_damaged_file_is_not_used(tmp_path: Path) -> None:
    store, model = CalibrationStore(FakePlatform(tmp_path)), model_in(tmp_path / "m")
    table = table_for(model)
    store.write(model, table)
    for other in (
        calibration_source(replace(model, revision="rev-2"), ""),
        calibration_source(model, "another device"),
    ):
        assert other != table.source and store.find(model, other) is None
    store.write(model, replace(table, points=()))
    assert store.find(model, table.source) is None
    store.path(model).write_bytes(b"{")
    assert store.find(model, table.source) is None


def test_models_with_similar_names_have_different_files(tmp_path: Path) -> None:
    store = CalibrationStore(FakePlatform(tmp_path))
    names = ("a/b", "a_b", "a:b", "../a", "A_b")
    paths = [store.path(ModelRef(name, "mlx", tmp_path, "0")) for name in names]
    assert len(set(paths)) == len(names)
    assert {path.parent for path in paths} == {tmp_path / "data" / "calibration"}


def test_the_source_text_equals_that_of_the_benchmark() -> None:
    """So a table measured by `engine bench` stays valid when `engine calibrate` takes over."""
    model = ModelRef("coder", "mlx", Path("x"), "rev-1")
    device = discovery.backends()["mlx"].probe().reason
    expected = bench_source(Spec("engine", "mlx", model.path, "coder", "rev-1"))
    assert calibration_source(model, device) == expected


# The load check


class Watched(FakeBackend):
    loads = 0

    def load(self, model: ModelRef, budgets: Bytes) -> ModelInfo:
        type(self).loads += 1
        return super().load(model, budgets)


type Prepare = Callable[..., Engine]


@pytest.fixture
def sent() -> list[ToGateway]:
    return []


@pytest.fixture
def build(tmp_path: Path, sent: list[ToGateway]) -> Prepare:
    Watched.loads = 0
    platform = FakePlatform(tmp_path, SystemClock(), pressure_source="estimated")

    def make(model: ModelRef, *, calibrated: bool = True, budget_mib: int = 4_096) -> Engine:
        if calibrated:
            CalibrationStore(platform).write(model, table_for(model))
        config = FakeConfig(weights=512 * MIB)
        plugin = BackendPlugin("real", lambda: Availability(True), lambda: Watched(config))
        engine, _ = prepare(
            Load(model=model, budgets={UNIFIED: budget_mib * MIB}),
            plugins={"real": plugin},
            platform=platform,
            clock=SystemClock(),
            emit=sent.append,
        )
        return engine

    return make


def test_mem_07_a_model_that_cannot_fit_is_refused_before_its_weights_are_opened(
    build: Prepare, tmp_path: Path
) -> None:
    # The margin is 384 MiB, so 640 MiB is the largest that fits.
    with pytest.raises(LoadRefused, match=r"needs about 1,025 MiB. The budget is 1,024 MiB"):
        build(model_in(tmp_path / "m", weights=641 * MIB), budget_mib=1_024)
    assert Watched.loads == 0
    build(model_in(tmp_path / "m", weights=640 * MIB), budget_mib=1_024)


def test_mem_07_the_baseline_is_measured_after_the_warm_up(
    build: Prepare, tmp_path: Path, sent: list[ToGateway]
) -> None:
    engine = build(model_in(tmp_path / "m"))
    engine.load(model_in(tmp_path / "m"))
    (pool,) = engine.report().pools
    assert pool.baseline == 512 * MIB and pool.reserved == 0
    assert any(isinstance(message, Ready) for message in sent)
    engine.close()


def test_a_real_backend_never_runs_without_a_measured_table(build: Prepare, tmp_path: Path) -> None:
    with pytest.raises(LoadRefused, match="Run: engine calibrate coder"):
        build(model_in(tmp_path / "m"), calibrated=False)
    assert Watched.loads == 0


def test_missing_files_and_unknown_backends_are_named(build: Prepare, tmp_path: Path) -> None:
    (tmp_path / "empty").mkdir()
    with pytest.raises(LoadRefused, match="files of 'coder' are missing"):
        build(ModelRef("coder", "real", tmp_path / "empty", "0"))
    with pytest.raises(LoadRefused, match="no backend named 'other'"):
        build(ModelRef("coder", "other", tmp_path / "empty", "0"))


def test_a_tiny_mlx_model_loads_through_the_worker_setup(tmp_path: Path) -> None:
    pytest.importorskip("mlx_lm", reason="MLX-LM is not installed")
    from backends.mlx.conftest import write_model

    model = write_model(tmp_path / "tiny")
    platform = FakePlatform(tmp_path, SystemClock(), pressure_source="estimated")
    plugins = discovery.backends()
    CalibrationStore(platform).write(model, table_for(model, plugins["mlx"].probe().reason))
    sent: list[ToGateway] = []
    engine, _ = prepare(
        Load(model=model),
        plugins=plugins,
        platform=platform,
        clock=SystemClock(),
        emit=sent.append,
    )
    engine.load(model)
    assert engine.state is WorkerState.READY and engine.report().pools[0].baseline > 0
    engine.close()
