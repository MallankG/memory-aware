"""Budgets, the load check and the stored calibration."""

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest

from engine_app import discovery
from engine_app.backends.fake.backend import FakeBackend, FakeConfig
from engine_app.contracts.backend import Availability, BackendPlugin, ModelInfo
from engine_app.contracts.enums import WorkerState
from engine_app.contracts.memory import MIB, UNIFIED, Bytes
from engine_app.contracts.messages import Load, Ready, ToGateway
from engine_app.contracts.requests import ModelRef
from engine_app.engine import Engine
from engine_app.memory import CalibrationPoint, CalibrationTable
from engine_app.memory.calibration import OPERATION_KINDS
from engine_app.platforms.common.system_clock import SystemClock
from engine_app.platforms.fake.platform import FakePlatform
from engine_app.worker.calibration import CalibrationStore, calibration_source
from engine_app.worker.setup import LoadRefused, prepare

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


def test_each_copy_has_one_file_whatever_the_alias(tmp_path: Path) -> None:
    store = CalibrationStore(FakePlatform(tmp_path))
    folders = ("a/b", "a_b", "a:b", "A_b")
    paths = [store.path(ModelRef("coder", "mlx", tmp_path / name, "0")) for name in folders]
    assert len(set(paths)) == len(folders)
    assert {path.parent for path in paths} == {tmp_path / "data" / "calibration"}
    assert store.path(ModelRef("coder-7b", "mlx", tmp_path / "a/b", "0")) == paths[0]


def test_the_source_names_backend_device_and_revision() -> None:
    model = ModelRef("coder", "x", Path("somewhere"), "rev-1")
    source = calibration_source(model, "a device")
    assert source.startswith("measured on ") and "somewhere" not in source
    assert source.endswith("a device; x backend; model revision rev-1")
    assert "default device" in calibration_source(model, "")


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


def test_mem_06_a_budget_that_is_not_allowed_is_refused_with_the_range(
    build: Prepare, tmp_path: Path
) -> None:
    """The rule itself is tested in tests/config/test_budget.py."""
    with pytest.raises(LoadRefused, match=r"1,024 to 18,432 MiB"):
        build(model_in(tmp_path / "m"), budget_mib=1_023)
    model = replace(model_in(tmp_path / "m"), backend="fake")
    plugin = BackendPlugin("fake", lambda: Availability(True), FakeBackend)
    with pytest.raises(LoadRefused, match="No memory was assigned"):
        prepare(
            Load(model=model, budgets={}),
            plugins={"fake": plugin},
            platform=FakePlatform(tmp_path),
            clock=SystemClock(),
            emit=lambda message: None,
        )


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
