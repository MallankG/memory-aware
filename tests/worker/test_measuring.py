"""Measuring in a real child process, with the fake backend."""

import multiprocessing

import pytest

from engine_app.backends.fake.backend import FAKE_MODEL
from engine_app.contracts.memory import MIB, UNIFIED
from engine_app.contracts.requests import Limits
from engine_app.engine.calibration import longest_row
from engine_app.memory import CalibrationTable
from engine_app.worker.measuring import (
    MeasureJob,
    MeasuringFailed,
    WrongTable,
    measure,
    measure_in_child,
    table_source,
)

JOB = MeasureJob(FAKE_MODEL, {UNIFIED: 3072 * MIB}, Limits(max_active=2))


def test_a_child_measures_reports_and_saves() -> None:
    messages: list[str] = []
    saved: list[CalibrationTable] = []
    result = measure_in_child(JOB, None, messages.append, saved.append)
    assert result.complete and result.table == saved[-1]
    assert result.table.source == table_source("fake", "0")
    assert longest_row(result.table, 256) > 2560
    assert messages[0] == "loading the model" and len(messages) == len(saved) + 1


def test_a_dead_child_is_reported_and_keeps_what_was_saved() -> None:
    # Large enough that the child waits for a full pipe long before it is done.
    job = MeasureJob(FAKE_MODEL, {UNIFIED: 24 * 1024 * MIB}, Limits())
    saved: list[CalibrationTable] = []

    def kill(table: CalibrationTable) -> None:
        saved.append(table)
        for child in multiprocessing.active_children():
            child.kill()

    with pytest.raises(MeasuringFailed, match="died"):
        measure_in_child(job, None, save=kill)
    assert saved
    assert measure(job, saved[-1]).table == measure(job).table


def test_the_child_ends_when_the_caller_fails() -> None:
    def fail(message: str) -> None:
        assert multiprocessing.active_children()
        raise RuntimeError("no space left")

    with pytest.raises(RuntimeError, match="no space"):
        measure_in_child(JOB, None, progress=fail)
    assert not multiprocessing.active_children()


def test_a_table_from_elsewhere_is_refused_by_the_child() -> None:
    table = measure(JOB).table
    other = CalibrationTable("measured on another machine", table.points)
    with pytest.raises(WrongTable, match="another machine, device, model or library"):
        measure_in_child(JOB, other)


def test_no_time_means_nothing_new_is_measured() -> None:
    job = MeasureJob(JOB.model, JOB.budgets, JOB.limits, seconds=0)
    result = measure(job)
    assert not result.complete and not result.table.points


def test_a_model_that_does_not_fit_says_so() -> None:
    with pytest.raises(MeasuringFailed, match="does not fit its memory budget"):
        measure(MeasureJob(FAKE_MODEL, {UNIFIED: 100 * MIB}, Limits()))


def test_a_model_revision_changes_the_source() -> None:
    assert table_source("fake", "0") != table_source("fake", "1")
