"""How gate G4 is judged. The runs themselves are tried by tests/e2e/platforms."""

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from e2e.platforms.endurance import GAP_S, Clocks, Ended, Plan

from bench.final import g4_endurance, g4_load
from bench.final.tests import Record, TestRun
from bench.load.decisions import LIMIT_MS, Result, Times, measure, times

COMMIT = "abc123"
GOOD = Times(6000, 1.0, 4.9, 30.0)
DECISIONS = Result(64, 1000, 24, GOOD, GOOD, GOOD, GOOD)


def outcomes_of(*outcomes: str, problem: str = "") -> TestRun:
    records = [Record(f"t::test_{i}", o, 1.0, "why", "", {}) for i, o in enumerate(outcomes)]
    return TestRun(tuple(records), problem)


# Decision times


def test_g4_the_p99_is_never_below_99_of_100_values() -> None:
    assert times([n / 1000 for n in range(1, 101)]) == Times(100, 50, 99, 100)
    assert times([0.001, 0.007]).p99 == 7


def test_g4_every_measured_decision_has_a_full_load() -> None:
    result = measure(decisions=30, first_states=2, active=12, waiting=40)
    assert result.decisions.count >= 30 and result.first.count == 2
    assert result.status.count and result.budget.count
    assert 0 < result.decisions.p50 <= result.decisions.p99 <= result.decisions.max


def judged(decisions: Result = DECISIONS, **changes: Any) -> tuple[str, str]:
    given: dict[str, Any] = {
        "service": outcomes_of("passed", "skipped"),
        "crash": "",
        "commit": COMMIT,
        "reference": True,
        "quick": False,
        **changes,
    }
    result = g4_load.judge(decisions, **given)
    assert result.measurements["not_tested"]
    return result.status, result.reason


def test_g4_load_passes_only_with_fast_decisions_on_the_reference_mac() -> None:
    assert judged()[0] == "passed"
    assert judged(service=None)[0] == "passed", "a missing model is a gap, not part of the gate"
    slow = replace(DECISIONS, decisions=replace(GOOD, p99=LIMIT_MS + 0.001))
    assert judged(slow)[0] == "failed"
    assert judged(reference=False)[0] == "not_tested"
    assert judged(commit=f"{COMMIT}-dirty")[0] == "not_tested"
    assert judged(quick=True)[0] == "not_tested"


def test_g4_load_does_not_hide_what_went_wrong_beside_the_gate() -> None:
    broken = outcomes_of("passed", "failed", problem="1 tests failed.")
    status, reason = judged(service=broken)
    assert status == "failed" and "test_1: why" in reason and "4.9 ms" in reason
    assert judged(service=outcomes_of(problem="It could not run."))[0] == "failed"
    assert judged(crash="No.")[0] == "failed"
    assert judged(service=outcomes_of("skipped", problem="Every test was skipped."))[0] == "passed"


# The long run


def found(**changes: Any) -> dict[str, Any]:
    return {
        "problem": "",
        "lasted_s": g4_endurance.DAY_S + 1,
        "before": {"total": 1000},
        "after": {"total": 1020},
        "ledger_empty": True,
        **changes,
    }


def endurance(run: Any, tests: TestRun | None = None, **changes: Any) -> tuple[str, str]:
    given: dict[str, Any] = {
        "earlier": 0,
        "model": "coder-7b",
        "commit": COMMIT,
        "reference": True,
        **changes,
    }
    result = g4_endurance.judge(run, tests or outcomes_of("passed"), **given)
    return result.status, result.reason


def test_g4_endurance_needs_a_whole_day_and_the_same_memory() -> None:
    assert endurance(found())[0] == "passed"
    assert endurance(found(after={"total": 1021}))[0] == "failed"
    assert endurance(found(after={"total": 979}))[0] == "failed", "within means in both directions"
    assert endurance(found(ledger_empty=False))[0] == "failed"
    assert endurance(found(lasted_s=g4_endurance.DAY_S - 1))[0] == "not_tested"
    assert endurance(found(), model=None)[0] == "not_tested"
    assert endurance(found(), reference=False)[0] == "not_tested"
    assert endurance(found(), commit=f"{COMMIT}-dirty")[0] == "not_tested"
    assert endurance(found(), outcomes_of("failed", problem="1 tests failed."))[0] == "failed"


def test_g4_endurance_says_why_a_run_does_not_count() -> None:
    slept = found(problem="The computer slept or stood still for 900 seconds.", after={})
    assert endurance(slept) == (
        "not_tested",
        "The computer slept or stood still for 900 seconds. This run does not count. "
        "A new one starts from zero.",
    )
    assert endurance(found(problem="The service ended by itself."))[0] == "failed"
    assert endurance(None, outcomes_of("failed", problem="1 tests failed."))[0] == "failed"
    assert endurance(None, outcomes_of("skipped"))[0] == "not_tested"
    status, reason = endurance(found(), earlier=2)
    assert status == "passed" and reason.startswith("2 earlier runs were interrupted")


def test_g4_an_interrupted_run_is_never_joined(tmp_path: Path) -> None:
    assert g4_endurance.set_aside(tmp_path) == 0
    for number in (1, 2):
        (tmp_path / "progress.jsonl").write_text(json.dumps(number))
        assert g4_endurance.set_aside(tmp_path) == number
        assert not (tmp_path / "progress.jsonl").exists()
    assert (tmp_path / "interrupted-1" / "progress.jsonl").read_text() == "1"
    assert g4_endurance.set_aside(tmp_path) == 2, "a finished clean-up is not counted twice"


@pytest.mark.parametrize(
    ("steady", "wall", "problem"),
    [
        (1.0, 1.0, ""),
        (GAP_S - 1, GAP_S + 1 - 2, ""),
        (1.0, 3600.0, "slept"),  # macOS and Linux
        (3600.0, 3600.0, "slept"),  # Windows
        (1.0, 20.0, "jumped"),
        (1.0, -30.0, "jumped"),
    ],
)
def test_g4_sleep_and_clock_jumps_end_the_run(steady: float, wall: float, problem: str) -> None:
    now = [0.0, 1000.0]
    clocks = Clocks(lambda: now[0], lambda: now[1])
    clocks.check()
    now[0] += steady
    now[1] += wall
    if not problem:
        clocks.check()
        return
    with pytest.raises(Ended, match=problem):
        clocks.check()
    clocks.check()


def test_g4_the_last_worker_lasts_for_half_of_the_day() -> None:
    day = Plan.of(g4_endurance.DAY_S)
    assert day.duration == g4_endurance.DAY_S and day.progress <= 60
    assert day.kills() == [4 * 3600.0, 8 * 3600.0, 12 * 3600.0]
    trial = Plan.of(30)
    assert len(trial.kills()) == 1 and trial.warning[0] < 30 and trial.critical[0] < 30
