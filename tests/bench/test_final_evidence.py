"""The parts that use existing tests as evidence."""

import sys
from pathlib import Path

import pytest

from bench.final import g2_service, memory, pressure
from bench.final.g2_service import NEEDED, judge
from bench.final.tests import Record, TestRun, run_tests
from bench.targets import Spec

TESTS = """
import os, sys, time, pytest
def test_good(record_property):
    record_property("bytes", 5)
    print("hello")
    assert os.environ["ENGINE_X"] == "1" and "ENGINE_Y" not in os.environ
@pytest.mark.skip(reason="no GPU")
def test_skipped(): pass
def test_bad(): assert 1 == 2, "wrong sum"
@pytest.fixture
def slow():
    yield
    open(os.environ["ENGINE_X_DONE"], "w").close()
def test_hangs(slow): time.sleep(60)
"""


def record(name: str, outcome: str = "passed") -> Record:
    return Record(f"tests/x.py::{name}", outcome, 1.0, "why", "", {"peak": 3})


def test_outcomes_reasons_and_values_are_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ENGINE_Y", "from the shell")
    file = tmp_path / "test_x.py"
    file.write_text(TESTS)
    tests = [f"{file}::{name}" for name in ("test_good", "test_skipped", "test_bad")]
    run = run_tests(tmp_path / "raw", tests, {"ENGINE_X": "1"})
    assert run.problem == "1 tests failed."
    good, skipped, bad = run.records
    assert (good.name, good.outcome, good.printed) == ("test_good", "passed", "hello")
    assert good.properties == {"bytes": 5}
    assert run.measurements()["not_tested"] == ["test_skipped: no GPU"]
    assert bad.reason.startswith("AssertionError: wrong sum") and skipped.reason == "no GPU"
    assert "1 failed" in (tmp_path / "raw" / "pytest.log").read_text()
    assert run_tests(tmp_path / "raw", tests[1:2]).problem == "Every test was skipped."
    assert "exit code" in run_tests(tmp_path / "raw", [str(tmp_path / "none.py")]).problem


def test_a_time_limit_still_lets_the_tests_clean_up(tmp_path: Path) -> None:
    file, done = tmp_path / "test_x.py", tmp_path / "done"
    file.write_text(TESTS)
    more = {"ENGINE_X_DONE": str(done)}
    run = run_tests(tmp_path / "raw", [f"{file}::test_hangs"], more, timeout_s=15)
    assert "took more than" in run.problem
    assert done.exists() or sys.platform == "win32", "Windows has no signal for this"


def test_g2_needs_every_named_test() -> None:
    good = tuple(record(name) for name in NEEDED)
    fine = TestRun((record("test_part"),), "")
    passed = judge(TestRun(good, ""), fine)
    assert passed.status == "passed"
    assert any("editor extension" in str(gap) for gap in passed.measurements["not_tested"])  # type: ignore[attr-defined]
    skipped = (*good[1:], record(NEEDED[0], "skipped"))
    assert judge(TestRun(skipped, ""), fine).status == "not_tested"
    assert judge(TestRun(good, "1 tests failed."), fine).status == "failed"
    assert judge(TestRun(good, ""), TestRun((), "Broken.")).status == "failed"


def test_the_named_tests_exist() -> None:
    source = "".join(p.read_text("utf-8") for p in Path("tests/e2e").glob("test_*.py"))
    assert all(f"def {name}" in source for name in NEEDED)
    assert Path(memory.TEST).exists()
    assert all(Path(path).exists() for path in g2_service.PARTS)


@pytest.mark.parametrize("problem", ["", "1 tests failed."])
def test_memory_keeps_the_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, problem: str
) -> None:
    run = TestRun((record("test_mem"),), problem)
    monkeypatch.setattr(memory, "run_tests", lambda *_: run)
    result = memory.run(tmp_path, quick=False)
    assert result.status == ("failed" if problem else "passed")
    assert result.measurements["peak"] == 3
    assert memory.run(tmp_path, quick=True).status == "not_tested"


def test_overload_on_the_simulated_model_is_judged_sound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, values = pressure.overload(tmp_path, Spec(""), gap_s=1.0)
    assert pressure.judge(result, 1.0) == []
    assert values["kind"] == "simulated" and values["peak_bytes"]
