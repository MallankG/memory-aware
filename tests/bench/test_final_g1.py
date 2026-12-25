from dataclasses import replace
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any

import pytest

from bench import runner
from bench.builtin import BUILTIN
from bench.environment import Condition
from bench.final import sitting, speed
from bench.final.__main__ import claim
from bench.final.part import PartResult
from bench.final.settings import G1Settings, load_settings
from bench.final.sitting import Sitting
from bench.final.speed import (
    BEFORE_THE_SPLIT,
    CALIBRATION,
    CRITERIA,
    STATUS,
    TRACES,
    adopt,
    check_entry,
    judge,
    overall,
    prove,
)
from bench.gate import MIXED, Criterion, G1Options, Verdict, evaluate_g1
from bench.journal import Entry
from bench.metrics import RunResult
from bench.report import Report
from bench.target import RequestRecord
from bench.targets import Spec
from bench.trace import Trace
from engine_app.contracts.enums import ServiceClass

CONFIRMED = datetime(2000, 1, 1, tzinfo=UTC)
G1 = G1Settings(5, 0.0, 5.0, CONFIRMED, gap_s=1.0)
GOOD = Condition("normal", "mains", "no warning")
RECORD = RequestRecord("a", ServiceClass.INTERACTIVE, 8, 8, 0.0, outcome="finished")


def entry(
    target: str = "engine", run: int = 0, outcome: str = "finished", error: str = ""
) -> Entry:
    request = replace(RECORD, outcome=outcome)  # type: ignore[arg-type]
    return Entry(GOOD, GOOD, 0.0, RunResult(target, run, False, (request,), error=error))


@pytest.fixture(autouse=True)
def simulated(monkeypatch: pytest.MonkeyPatch) -> None:
    """The fake backend in place of all three systems, with short traces."""
    monkeypatch.setattr(speed, "BASELINES", ("fifo",))
    monkeypatch.setattr(speed, "TARGETS", ("fifo", "engine"))
    monkeypatch.setattr(speed, "BUILTIN", {n: partial(short, n) for n in BUILTIN})
    monkeypatch.setattr(sitting, "current", Sitting())


def short(name: str, seed: int, gap_s: float) -> Trace:
    trace = BUILTIN[name](seed, gap_s)
    if name == MIXED:  # The questions wait for the review.
        (review,) = [r for r in trace.requests if r.id == "review"]
        return replace(trace, requests=(review, trace.requests[-1]))
    return replace(trace, requests=trace.requests[-2:])


def run(
    out: Path, part: str = "g1_uniform", g1: G1Settings = G1, quick: bool = False
) -> PartResult:
    return prove(out, part, lambda: Spec(""), g1, quick=quick)


@pytest.fixture
def runs(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, int]]:
    """Every timed run, by trace and round."""
    found: list[tuple[str, int]] = []
    original = runner.run_here

    def run_here(spec: Spec, trace: Trace, run: int) -> RunResult:
        found.append((trace.name, run))
        return original(spec, trace, run)

    monkeypatch.setattr(runner, "run_here", run_here)
    return found


@pytest.mark.parametrize("part", TRACES)
def test_simulated_runs_never_pass(tmp_path: Path, part: str) -> None:
    result = run(tmp_path, part)
    assert result.name == part and result.status == "not_tested"
    assert "simulated results cannot pass or fail a gate" in result.reason
    assert len(list((tmp_path / part).glob("simulated-*.json"))) == 1


def test_a_stop_costs_one_round_and_the_next_start_continues(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, runs: list[tuple[str, int]]
) -> None:
    states = iter([GOOD] * 14 + [Condition("normal", "battery")])
    monkeypatch.setattr(runner, "condition", lambda: next(states, GOOD))
    first = run(tmp_path)
    assert first.status == "not_tested" and "Connect it to power" in first.reason
    assert first.reason.startswith("3 of 5 rounds are done.")
    assert runs == [("uniform", n // 2) for n in range(8)]

    runs.clear()
    second = run(tmp_path)
    assert runs == [("uniform", n // 2) for n in range(6, 10)], "rounds 0 to 2 are kept"
    lost = second.measurements["rounds_not_used"]
    assert isinstance(lost, list) and len(lost) == 1
    assert lost[0].startswith("round-03-try-01: 1 of 2 runs were done. The Mac ran on")

    runs.clear()
    run(tmp_path)
    assert runs == [], "a finished report is not repeated"


def test_a_start_ends_after_its_time_and_the_next_one_continues(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, runs: list[tuple[str, int]]
) -> None:
    now = [0.0]

    def tick(entry: Entry) -> str:
        now[0] += 10 * 60  # Two runs are a round of 20 minutes.
        return ""

    monkeypatch.setattr(speed, "check_entry", tick)
    for total in (3, 5):
        monkeypatch.setattr(sitting, "current", Sitting(65 * 60, lambda: now[0]))
        result = run(tmp_path)
        assert result.measurements["rounds_finished"] == f"{total} of 5"
        assert ("Paused, everything so far is saved" in result.reason) == (total < 5)
    assert len(runs) == 10


def test_a_round_longer_than_the_limit_still_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = [0.0]

    def tick(entry: Entry) -> str:
        now[0] += 3600
        return ""

    monkeypatch.setattr(speed, "check_entry", tick)
    for total in (1, 2):
        monkeypatch.setattr(sitting, "current", Sitting(60, lambda: now[0]))
        assert run(tmp_path).measurements["rounds_finished"] == f"{total} of 5"


def test_a_missing_gap_and_a_quick_run_test_nothing(tmp_path: Path) -> None:
    result = run(tmp_path, g1=replace(G1, gap_s=None))
    assert result.status == "not_tested" and "gap" in result.reason
    result = run(tmp_path, g1=replace(G1, gap_s=None), quick=True)
    assert result.status == "not_tested" and "Quick run" in result.reason


def measured(trace: str, **changes: Any) -> Report:
    """A report that looks like a real one, with the values that the gate reads."""
    report = simulate(BUILTIN[trace](0, 6.0))
    runs = tuple(replace(r, simulated=False, **changes) for r in report.runs)
    return replace(report, kind="measured", runs=runs)


def simulate(trace: Trace) -> Report:
    return runner.benchmark(trace, ("fifo", "engine"), Spec(""), 1)


@pytest.mark.parametrize("part", TRACES)
def test_each_part_has_its_own_criteria_of_the_gate(part: str) -> None:
    trace = TRACES[part]
    names = [c.name for c in judge(measured(trace), trace, G1Options())]
    assert names == [*CRITERIA[trace], "no allocation failure"]


def test_the_parts_together_have_every_criterion_of_the_gate() -> None:
    whole = {c.name for c in evaluate_g1([], G1Options()).criteria}
    assert whole == {n for names in CRITERIA.values() for n in names} | {"no allocation failure"}


def test_an_allocation_failure_fails_and_a_broken_run_decides_nothing() -> None:
    def last(**changes: Any) -> Verdict:
        return judge(measured("uniform", **changes), "uniform", G1Options())[-1].verdict

    assert last() is Verdict.PASS
    assert last(allocation_failures=1) is Verdict.FAIL
    assert last(error="process died") is Verdict.NOT_EVALUABLE


def test_one_failed_criterion_is_enough() -> None:
    passed, failed, unknown = (Criterion("a", v, "") for v in STATUS)
    assert overall([passed]) is Verdict.PASS
    assert overall([passed, unknown]) is Verdict.NOT_EVALUABLE
    assert overall([passed, unknown, failed]) is Verdict.FAIL
    assert overall([]) is Verdict.NOT_EVALUABLE


def test_measurements_from_before_the_split_are_used_again(
    tmp_path: Path, runs: list[tuple[str, int]]
) -> None:
    run(tmp_path, "g1_uniform")
    old = tmp_path / BEFORE_THE_SPLIT
    (tmp_path / "g1_uniform").rename(old)
    (old / "key.txt").write_text("commit facts")
    (old / "calibration.json").write_text("table")
    before = {file: file.read_bytes() for file in old.rglob("*") if file.is_file()}

    assert adopt(tmp_path, "commit other") == [], "another machine or other settings"
    assert not (tmp_path / "g1_uniform").exists()
    assert adopt(tmp_path, "commit facts") == ["g1_uniform"]
    assert adopt(tmp_path, "commit facts") == [], "only once"
    claim(tmp_path, CALIBRATION.parts[0], "commit facts", again=False)
    assert (tmp_path / CALIBRATION).read_text() == "table"
    runs.clear()
    assert run(tmp_path, "g1_uniform").measurements["rounds_finished"] == "5 of 5"
    assert runs == []
    assert before == {file: file.read_bytes() for file in old.rglob("*") if file.is_file()}


def test_only_outside_reasons_stop_a_round() -> None:
    battery, low = Condition("normal", "battery"), Condition("low power", "mains")
    assert check_entry(entry()) == ""
    assert "slept" in check_entry(replace(entry(), slept_s=60.0))
    assert "battery" in check_entry(replace(entry(), after=battery))
    assert "power mode" in check_entry(replace(entry(), after=low))
    for outcome, error in (("expired", ""), ("finished", "process died")):
        assert "one allowed change" in check_entry(entry("fifo", 0, outcome, error)), (
            "no engine run yet"
        )
        assert check_entry(entry("fifo", 1, outcome, error)) == ""
        assert check_entry(entry("engine", 0, outcome, error)) == "", "a bad run is a result"


def test_the_committed_settings_keep_the_rules_of_the_gate(tmp_path: Path) -> None:
    g1 = load_settings().g1
    assert g1.pairs >= 5 and g1.first_text_limit_s == 5.0
    assert g1.limit_confirmed_at == datetime(2026, 12, 23, 22, 48, tzinfo=UTC)
    assert (g1.gap_s, g1.pause_s) == (15.0, 180.0), "approved with the trace"
    text = "[g1]\npause_s = 1\nfirst_text_limit_s = 5\nlimit_confirmed_at = 2000-01-01T00:00:00Z\n"
    for wrong in ("pairs = 4\n", "pairs = 5\ngap_s = 0\n", "pairs = 5\nspeed = 1\n", ""):
        file = tmp_path / "settings.toml"
        file.write_text(text + wrong)
        with pytest.raises(ValueError, match=r"settings\.toml"):
            load_settings(file)
