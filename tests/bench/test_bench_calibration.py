"""Measuring temporary memory, with the fake backend in place of a model."""

from pathlib import Path

import pytest

from bench import runner
from bench.builtin import BUILTIN
from bench.calibration import sizes
from bench.report import build, dump, load, markdown
from bench.targets import SetupError, Spec, create
from bench.trace import Trace
from engine_app.backends.fake.backend import FAKE_MODEL, FakeBackend, FakeConfig
from engine_app.contracts.backend import ModelInfo, StepResult
from engine_app.contracts.errors import AllocationFailed
from engine_app.contracts.memory import (
    MIB,
    UNIFIED,
    GroupShape,
    Operation,
    OperationKind,
    RowShape,
    UncalibratedShape,
)
from engine_app.contracts.requests import Limits
from engine_app.engine.calibration import KINDS, Size, calibrate
from engine_app.memory import CalibrationTable

EMPTY = CalibrationTable("test")
ROW_KIB = 28 * 1024


def loaded(backend: FakeBackend, budget_mib: int = 8192) -> ModelInfo:
    return backend.load(FAKE_MODEL, {UNIFIED: budget_mib * MIB})


def measure(
    wanted: list[Size],
    budget_mib: int = 8192,
    backend: FakeBackend | None = None,
    table: CalibrationTable = EMPTY,
) -> CalibrationTable:
    backend = backend or FakeBackend()
    info = loaded(backend, budget_mib)
    result = calibrate(backend, info, {UNIFIED: budget_mib * MIB}, wanted, 256, table)
    memory = backend.measure()
    assert memory.active == {UNIFIED: FakeConfig().weights} and not memory.pooled[UNIFIED]
    return result


def operation(kind: OperationKind, rows: int, positions: int) -> Operation:
    shape = GroupShape((RowShape(positions - 1, 1),) * rows)
    return Operation(kind, shape, shape, 256)


def test_covers_every_size_and_kind_that_mixed_needs() -> None:
    trace, info = BUILTIN["mixed"](0, 1.0), loaded(FakeBackend())
    wanted = sizes(trace, Limits(), info, 32)
    # Questions, the interactive reserve and the review, as whole blocks.
    assert wanted == [Size(768, 8), Size(2560, 8), Size(8448, 8)]
    table = measure(wanted)
    for rows in range(1, 9):
        for positions in (576, 2560, 8448):
            for kind in KINDS:
                assert table.transient(operation(kind, rows, positions))
    assert table.transient(Operation("remove", GroupShape(), GroupShape(), 256))


def test_rows_are_limited_by_the_requests_of_the_trace() -> None:
    trace, info = BUILTIN["padding-heavy"](0, 1.0), loaded(FakeBackend())
    assert sizes(trace, Limits(), info, 32) == [Size(768, 3), Size(2560, 4), Size(8448, 5)]
    assert max(s.most_rows for s in sizes(trace, Limits(max_active=2), info, 32)) == 2
    huge = Trace("t", "", 0, tuple(r for r in BUILTIN["overload"](0, 1.0).requests))
    assert max(s.positions for s in sizes(huge, Limits(), info, 32)) <= info.context_tokens


def test_the_numbers_are_what_the_backend_reported() -> None:
    # The fake copies the whole cache when it grows. Entering the block after 768 positions
    # copies four rows of three blocks.
    table = measure([Size(768, 4)])
    (point,) = [p for p in table.points if (p.kind, p.rows) == ("decode", 4)]
    assert point.peak == 4 * 768 * ROW_KIB
    assert {p.rows for p in table.points if p.kind == "prefill"} == {1, 2, 4}


def test_a_spike_in_the_model_is_found() -> None:
    backend = FakeBackend()
    backend.faults.spike_on_step[2] = 900 * MIB
    table = measure([Size(768, 1)], backend=backend)
    assert table.transient(operation("prefill", 1, 768)) >= 900 * MIB
    assert table.transient(operation("decode", 1, 768)) < 900 * MIB


def test_sizes_that_cannot_fit_stay_uncalibrated() -> None:
    table = measure([Size(8448, 8)], budget_mib=2600)
    rows = {p.rows for p in table.points if p.kind == "prefill"}
    assert rows and max(rows) < 8
    with pytest.raises(UncalibratedShape):
        table.transient(operation("prefill", 8, 8448))


def test_a_size_that_runs_out_of_memory_stays_uncalibrated() -> None:
    class Small(FakeBackend):
        def step(self, group: int, chunk_tokens: int) -> StepResult:
            if len(self._groups[group]) > 1:
                raise AllocationFailed("full")
            return super().step(group, chunk_tokens)

    table = measure([Size(768, 2)], backend=Small())
    assert {p.rows for p in table.points if p.kind != "remove"} == {1}


def test_a_context_that_ends_with_the_longest_row_is_measured_too() -> None:
    backend = FakeBackend(FakeConfig(context_tokens=1024))
    table = measure([Size(1024, 2)], backend=backend)
    (point,) = [p for p in table.points if (p.kind, p.rows) == ("decode", 2)]
    assert point.peak == 2 * 768 * ROW_KIB, "the last block was entered"


def test_known_sizes_are_not_measured_again() -> None:
    table = measure([Size(768, 2)])
    backend = FakeBackend()
    assert measure([Size(768, 2)], backend=backend, table=table) == table
    assert backend.steps == 0
    more = measure([Size(768, 2), Size(1024, 1)], table=table)
    assert set(table.points) < set(more.points)


def test_the_file_grows_and_is_refused_for_another_model(tmp_path: Path) -> None:
    file = tmp_path / "folder" / "memory.json"
    spec = Spec("", limits=Limits(max_active=1))
    first = runner.calibrate_here(spec, BUILTIN["uniform"](0, 1.0), file)
    assert CalibrationTable.from_json(file.read_bytes()) == first
    second = runner.calibrate_here(spec, BUILTIN["mixed"](0, 1.0), file)
    assert set(first.points) < set(second.points)
    other = Spec("", limits=spec.limits, revision="1")
    with pytest.raises(SetupError, match="another machine, model or library"):
        runner.calibrate_here(other, BUILTIN["mixed"](0, 1.0), file)
    file.write_text("{}")
    with pytest.raises(SetupError, match="cannot be read"):
        runner.calibrate_here(spec, BUILTIN["mixed"](0, 1.0), file)
    assert str(tmp_path) not in first.source


def test_the_report_holds_the_table(tmp_path: Path) -> None:
    trace = BUILTIN["uniform"](0, 1.0)
    report = runner.benchmark(trace, ["fifo"], Spec(""), 1)
    assert report.calibration is None, "the fake uses made-up numbers"
    table = measure([Size(768, 1)])
    again = build(report.trace, report.model, report.runs, report.environment, table)
    (tmp_path / "r.json").write_text(dump(again))
    assert load(tmp_path / "r.json").calibration == table
    assert "Memory calibration: " in markdown(again) and "test" in markdown(again)


def test_a_real_backend_without_measurements_is_refused() -> None:
    spec = Spec("fifo", backend="mlx", model_path=Path("nowhere"))
    info = loaded(FakeBackend())
    from bench.targets import MEMORY_MODELS

    with pytest.raises(SetupError, match="measure the memory"):
        MEMORY_MODELS["mlx"](spec, info, UNIFIED)
    assert create(Spec("engine"))
