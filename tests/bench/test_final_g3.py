"""Gate G3 decides from results that are made up here. No test suite, model or GPU is started."""

import subprocess
import sys
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from bench.final import g3_platforms, pressure_marks
from bench.final.g3_platforms import (
    DEMONSTRATION,
    NAME,
    STEPS,
    SYSTEMS,
    Check,
    combine,
    judge,
    main,
    plan,
    policy,
    run,
    suite,
)
from bench.final.part import PartResult, save
from bench.final.tests import Record, TestRun
from engine_app import discovery
from engine_app.catalog import CatalogError

ROOT = Path(__file__).parents[2]
GOOD = [Check("policy", "passed", "Fine."), Check("demonstration", "passed", "Fine.")]


def made_up(*outcomes: tuple[str, str], problem: str = "", reason: str = "why") -> TestRun:
    records = [
        Record(f"tests/x.py::{name}", outcome, 1.0, reason, "", {"gib": 2})
        for name, outcome in outcomes
    ]
    return TestRun(tuple(records), problem)


def test_a_skipped_test_is_never_a_pass() -> None:
    good, skipped = ("test_a", "passed"), ("test_b", "skipped")
    assert suite("x", made_up(good)).status == "passed"
    assert suite("x", made_up(good)).measurements["values"] == {"test_a": {"gib": 2}}
    found = suite("x", made_up(good, skipped))
    assert found.status == "not_tested" and "why" in found.reason
    assert suite("x", made_up(skipped, problem="Every test was skipped.")).status == "not_tested"
    assert suite("x", made_up(good, ("c", "failed"), problem="1 tests failed.")).status == "failed"
    assert suite("x", made_up(problem="The tests could not run")).status == "failed"
    assert suite("x", made_up(good), needed=["test_a", "test_z"]).status == "not_tested"


def test_tests_for_other_systems_are_no_gap() -> None:
    mixed = ("test_a", "passed"), ("test_b", "skipped")
    assert suite("x", made_up(*mixed, reason="needs Windows")).status == "passed"
    assert suite("x", made_up(*mixed, reason="needs administrator rights")).status == "not_tested"


def test_one_computer_never_passes_the_gate() -> None:
    result = judge("linux", "abc", GOOD, quick=False)
    assert result.status == "not_tested" and result.measurements["complete"] is True
    assert "macos and windows" in result.reason
    quick = judge("linux", "abc", GOOD, quick=True)
    assert quick.status == "not_tested" and quick.measurements["complete"] is False
    for commit in ("unknown", "abc-dirty"):
        assert judge("linux", commit, GOOD, quick=False).measurements["complete"] is False


def test_open_failed_and_crashed_checks() -> None:
    no_gpu = Check("backend_on_gpu", "not_tested", "No NVIDIA GPU.")
    result = judge("linux", "abc", [*GOOD, no_gpu], quick=False)
    assert result.status == "not_tested" and result.measurements["complete"] is False
    assert "No NVIDIA GPU" in result.reason
    extra = replace(no_gpu, gate=False)
    assert judge("linux", "abc", [*GOOD, extra], quick=False).measurements["complete"] is True
    broken = Check("pressure_marks", "failed", "1 tests failed.", gate=False)
    assert judge("linux", "abc", [*GOOD, broken], quick=False).status == "failed"
    assert judge("linux", "abc", [*GOOD, broken], quick=True).status == "not_tested"
    crashed = replace(broken, crashed=True)
    assert judge("linux", "abc", [*GOOD, crashed], quick=True).status == "failed"


def results(commit: str = "abc") -> dict[str, PartResult]:
    return {name: judge(name, commit, GOOD, quick=False) for name in SYSTEMS.values()}


def test_three_complete_systems_with_one_commit_pass() -> None:
    all_three = results()
    assert combine(list(all_three.values())).status == "passed"
    assert "windows" in combine([all_three["macos"], all_three["linux"]]).reason
    assert combine([*all_three.values(), all_three["linux"]]).status == "not_tested"
    other = [all_three["macos"], all_three["linux"], results("def")["windows"]]
    assert "different commits" in combine(other).reason
    failed = judge("windows", "abc", [Check("policy", "failed", "No.")], quick=False)
    assert combine([all_three["macos"], all_three["linux"], failed]).status == "failed"
    assert combine([]).status == "not_tested"


def test_result_files_of_three_computers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    files = [str(save(r, tmp_path / name, "key")) for name, r in results().items()]
    monkeypatch.chdir(tmp_path)
    assert main(files) == 0 and "passed" in capsys.readouterr().out
    assert main(files[:2]) == 1
    (tmp_path / "bad.json").write_text("{")
    assert main([str(tmp_path / "bad.json")]) == 2 and main([]) == 2


@pytest.mark.parametrize("system", SYSTEMS.values())
def test_everything_in_the_plan_exists(system: str, tmp_path: Path) -> None:
    names = [name for name, _, _ in plan(system, tmp_path, quick=False)]
    assert names[-1] == "pressure_marks", "it can end other work, so it comes last"
    assert ("mlx_conformance" in names) is (system != "windows")
    file = ROOT / "tests" / "platforms" / system / f"test_{system}_platform.py"
    assert "class TestNative(PlatformConformance)" in file.read_text()
    for backend in ("mlx", "llamacpp"):
        path, _, name = g3_platforms._tiny(backend).partition("::")
        assert f"class {name}(BackendConformance)" in (ROOT / path).read_text()
    demonstration = (ROOT / DEMONSTRATION / "test_real_platform.py").read_text()
    assert all(step in demonstration for step in STEPS)
    quick = [name for name, _, _ in plan(system, tmp_path, quick=True)]
    assert "pressure_marks" not in quick and "backend_on_gpu" not in quick


@pytest.fixture
def light(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Replaces everything heavy. Returns the names of the test runs that were asked for."""
    asked: list[str] = []

    def run_tests(folder: Path, paths: Any, environment: Any = None, limit: float = 0) -> TestRun:
        asked.append(folder.name)
        return made_up(*[(step, "passed") for step in STEPS])

    def not_measured(*_: object) -> Any:
        raise pressure_marks.NotMeasured("Close other programs.")

    monkeypatch.setattr(g3_platforms, "run_tests", run_tests)
    monkeypatch.setattr(g3_platforms, "llamacpp_gpu", lambda: (False, "no NVIDIA GPU"))
    monkeypatch.setattr(g3_platforms, "model_path", lambda backend: Path("model"))
    monkeypatch.setattr(pressure_marks, "measure", not_measured)
    monkeypatch.setattr(g3_platforms, "_native_platform", lambda system, folder: None)
    monkeypatch.setattr(g3_platforms, "code_version", lambda: "abc")
    return asked


def test_a_whole_run_without_a_gpu(
    tmp_path: Path, light: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    result = run(tmp_path, quick=False)
    assert result.name == NAME and result.status == "not_tested"
    assert "backend_on_gpu: No NVIDIA GPU." in result.reason
    assert "Close other programs" in str(result.measurements["not_tested"])
    assert light[-1] == "demonstration"


def test_a_check_that_crashes_fails_and_the_others_still_run(
    tmp_path: Path, light: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken() -> Check:
        raise RuntimeError("/home/someone")

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(g3_platforms, "policy", broken)
    result = run(tmp_path, quick=False)
    assert result.status == "failed" and "someone" not in result.reason
    assert (tmp_path / NAME / "policy-crash.txt").exists() and "demonstration" in light


def test_a_failed_download_is_a_gap(
    tmp_path: Path, light: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(backend: str) -> Path:
        raise CatalogError("The disk is full.")

    monkeypatch.setattr(g3_platforms, "model_path", fail)
    found = g3_platforms.demonstration(tmp_path)
    assert found.status == "not_tested" and "disk is full" in found.reason


def test_the_policy_names_no_operating_system(tmp_path: Path) -> None:
    assert policy().status == "passed"
    (tmp_path / "rule.py").write_text('import sys\nMARK = 8 if sys.platform == "win32" else 9\n')
    assert policy(tmp_path).status == "failed"
    assert policy(tmp_path / "missing").status == "failed"


def test_the_gpu_answer_is_read(monkeypatch: pytest.MonkeyPatch) -> None:
    def answer(code: int, text: str) -> Callable[..., Any]:
        return lambda *a, **k: subprocess.CompletedProcess([], code, text, "")

    monkeypatch.setattr(subprocess, "run", answer(0, 'noise\n[true, ""]\n'))
    assert g3_platforms.llamacpp_gpu() == (True, "")
    monkeypatch.setattr(subprocess, "run", answer(0, '[true, "no NVIDIA GPU"]'))
    assert g3_platforms.llamacpp_gpu() == (False, "no NVIDIA GPU")
    monkeypatch.setattr(subprocess, "run", answer(1, ""))
    assert g3_platforms.llamacpp_gpu()[0] is False


def test_every_system_has_a_platform() -> None:
    assert set(SYSTEMS.values()) <= set(discovery.platforms())
