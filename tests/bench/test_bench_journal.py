from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from bench import runner
from bench.builtin import BUILTIN
from bench.journal import Entry, Journal, Stopped
from bench.metrics import RunResult
from bench.report import Report, comparable
from bench.targets import Spec

TARGETS = ("fifo", "engine")


def bench(journal: Journal | None = None, runs: int = 2) -> Report:
    # `mixed` has relative arrival times, so it also needs the probe.
    trace = BUILTIN["padding-heavy" if runs == 1 else "three-class"](0, 1.0)
    return runner.benchmark(trace, TARGETS, Spec(""), runs, journal=journal)


@pytest.fixture
def count(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Names of the systems that really ran. "stop" in the list ends the test like Ctrl-C."""
    ran: list[str] = []
    original: Callable[..., RunResult] = runner.run_here

    def run_here(spec: Spec, *more: Any) -> RunResult:
        ran.append(spec.target)
        if len(ran) == 4:
            raise KeyboardInterrupt
        return original(spec, *more)

    monkeypatch.setattr(runner, "run_here", run_here)
    return ran


def test_an_interrupted_benchmark_keeps_whole_rounds(tmp_path: Path, count: list[str]) -> None:
    journal = Journal(tmp_path / "journal")
    with pytest.raises(KeyboardInterrupt):
        bench(journal)
    # The probe, round 0, and the first system of round 1, which runs in reverse order.
    assert count == ["fifo", "fifo", "engine", "engine"]
    (tmp_path / "journal" / "round-01-try-01.jsonl").write_text('{"cut')

    resumed = bench(journal)
    assert count[4:] == ["engine", "fifo"], "no probe and no round 0"
    assert resumed.run_order == ((0, "fifo"), (0, "engine"), (1, "engine"), (1, "fifo"))
    assert comparable(resumed) == comparable(bench()), "the same as without an interruption"
    (stopped,) = journal.stopped_rounds(2)
    assert stopped.startswith("round-01-try-01: 0 of 2 runs were done.")

    before = len(count)
    assert comparable(bench(journal)) == comparable(resumed)
    assert len(count) == before, "nothing left to do"


def test_a_problem_stops_the_round_and_its_runs_stay_as_evidence(tmp_path: Path) -> None:
    problems = iter(["", "Connect the power cable."])
    seen: list[Entry] = []

    def check(entry: Entry) -> str:
        seen.append(entry)
        return next(problems, "")

    journal = Journal(tmp_path, check)
    with pytest.raises(Stopped, match="power cable"):
        bench(journal, runs=1)
    assert journal.stopped_rounds(2) == [
        "round-00-try-01: 1 of 2 runs were done. Connect the power cable."
    ]
    assert len(bench(journal, runs=1).runs) == 2
    assert len(seen) == 4, "the whole round was run again"
    assert len(list(tmp_path.glob("round-00-try-*.jsonl"))) == 2
    assert all(entry.slept_s < 1 for entry in seen)
