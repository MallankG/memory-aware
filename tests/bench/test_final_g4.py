"""How gate G4 is judged. The runs themselves are tried by tests/e2e/platforms."""

import json
import re
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from e2e.platforms.endurance import GAP_S, Clocks, Ended, Plan

from bench.final import g4_decisions, g4_endurance, g4_service, sitting, units
from bench.final.sitting import Paused, Sitting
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
    given: dict[str, Any] = {"commit": COMMIT, "reference": True, "quick": False, **changes}
    result = g4_decisions.judge(decisions, **given)
    assert result.measurements["not_tested"]
    return result.status, result.reason


def test_g4_passes_only_with_fast_decisions_on_the_reference_mac() -> None:
    assert judged()[0] == "passed"
    slow = replace(DECISIONS, decisions=replace(GOOD, p99=LIMIT_MS + 0.001))
    assert judged(slow)[0] == "failed"
    assert judged(reference=False)[0] == "not_tested"
    assert judged(commit=f"{COMMIT}-dirty")[0] == "not_tested"
    assert judged(quick=True)[0] == "not_tested"


# The service under load


def test_g4_the_service_test_runs_each_test_as_a_piece(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = Path(g4_service.FILE).read_text("utf-8")
    assert set(re.findall(r"^def (test_\w+)", source, re.MULTILINE)) == {*g4_service.TESTS.values()}

    ran: list[str] = []
    results = {"two_models": outcomes_of("skipped", problem="Every test was skipped.")}

    def run_tests(folder: Path, *_: Any) -> TestRun:
        ran.append(folder.name)
        return results.get(folder.name, outcomes_of("passed"))

    monkeypatch.setattr(units, "run_tests", run_tests)
    monkeypatch.setattr(g4_service, "installed_models", lambda: ["coder-7b"])
    result = g4_service.run(tmp_path, quick=False)
    assert result.status == "passed", "a missing second model is a gap"
    assert any("Two models" in gap for gap in result.measurements["not_tested"])  # type: ignore[attr-defined]
    assert ran == list(g4_service.TESTS)
    g4_service.run(tmp_path, quick=False)
    assert ran == list(g4_service.TESTS), "finished pieces are kept"

    results["scrapes"] = outcomes_of("passed", "failed", problem="1 tests failed.")
    broken = g4_service.run(tmp_path / "other", quick=False)
    assert broken.status == "failed" and "test_1: why" in broken.reason
    monkeypatch.setattr(g4_service, "installed_models", list)
    assert g4_service.run(tmp_path, quick=False).status == "not_tested"


def test_pieces_stop_when_the_time_is_over_and_go_on_later(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now, ran = [0.0], list[str]()

    def run_tests(folder: Path, *_: Any) -> TestRun:
        ran.append(folder.name)
        now[0] += 40
        return outcomes_of("passed")

    monkeypatch.setattr(units, "run_tests", run_tests)
    pieces = {name: [name] for name in "abc"}
    monkeypatch.setattr(sitting, "current", Sitting(60, lambda: now[0]))
    with pytest.raises(Paused, match="everything so far is saved"):
        units.run_units(tmp_path, pieces, {}, 1.0)
    assert ran == ["a"]
    monkeypatch.setattr(sitting, "current", Sitting(100, lambda: now[0]))
    assert len(units.run_units(tmp_path, pieces, {}, 1.0).records) == 3
    assert ran == ["a", "b", "c"]


# The long run


def found(**changes: Any) -> dict[str, Any]:
    return {
        "problem": "",
        "lasted_s": g4_endurance.FULL_S + 1,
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


def test_g4_endurance_needs_the_whole_time_and_the_same_memory() -> None:
    assert endurance(found())[0] == "passed"
    assert endurance(found(after={"total": 1021}))[0] == "failed"
    assert endurance(found(after={"total": 979}))[0] == "failed", "within means in both directions"
    assert endurance(found(ledger_empty=False))[0] == "failed"
    assert endurance(found(lasted_s=g4_endurance.FULL_S - 1))[0] == "not_tested"
    assert endurance(found(), model=None)[0] == "not_tested"
    assert endurance(found(), reference=False)[0] == "not_tested"
    assert endurance(found(), commit=f"{COMMIT}-dirty")[0] == "not_tested"
    assert endurance(found(), outcomes_of("failed", problem="1 tests failed."))[0] == "failed"


def test_g4_the_short_run_can_pass_but_names_the_full_one() -> None:
    short: dict[str, Any] = {"name": "g4_short_run", "needed_s": g4_endurance.SHORT_S}
    lasted = found(lasted_s=g4_endurance.SHORT_S + 1)
    status, reason = endurance(lasted, **short)
    assert status == "passed" and "2 hours" in reason and "still needs g4_endurance" in reason
    leak = found(lasted_s=g4_endurance.SHORT_S + 1, after={"total": 1030})
    assert endurance(leak, **short)[0] == "failed"
    assert endurance(found(lasted_s=60), **short)[0] == "not_tested"
    assert endurance(found(lasted_s=61), name="g4_endurance", needed_s=60.0)[0] == "not_tested"
    assert endurance(lasted)[0] == "not_tested", "two hours are not enough"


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


def test_g4_the_last_worker_lasts_for_half_of_the_run() -> None:
    full = Plan.of(g4_endurance.FULL_S)
    assert full.duration == g4_endurance.FULL_S and full.progress <= 60
    assert full.kills() == [g4_endurance.FULL_S / 3]
    trial = Plan.of(30)
    assert len(trial.kills()) == 1 and trial.warning[0] < 30 and trial.critical[0] < 30
