"""The command itself, with small parts written by the test."""

import json
import sys
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pytest

import bench.final as package
from bench.environment import Condition, Machine
from bench.final import __main__ as command
from bench.final.part import PartResult, load
from bench.final.requirements import GIB, REFERENCE, State, check
from bench.final.settings import FinalSettings, load_settings

MAC = Machine("Darwin", "26", "arm64", REFERENCE[0], REFERENCE[1], 10, REFERENCE[2], "3.12", {})
READY = State(MAC, Condition("normal", "mains"), "a" * 40, 50 * GIB, 12 * GIB, "", "", True)
PART = """
from bench.final.part import PartResult
def run(out, *, quick):
    with (out / "calls").open("a") as file:
        file.write("{name} ")
    {body}
"""


@pytest.fixture
def parts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Three more gates: one passes, one crashes, one is interrupted the first time."""
    folder = tmp_path / "modules"
    folder.mkdir()
    bodies = {
        "g7_good": 'return PartResult("g7_good", "passed", "Fine.", {"not_tested": ["A gap."]})',
        "g8_crash": 'raise RuntimeError("secret")',
        "g9_long": 'if (out / "calls").read_text().count("g9") == 1: raise KeyboardInterrupt\n'
        '    return PartResult("g9_long", "failed", "Too | slow.")',
    }
    for name, body in bodies.items():
        (folder / f"{name}.py").write_text(PART.format(name=name, body=body))
    monkeypatch.setattr(package, "__path__", [*package.__path__, str(folder)])
    monkeypatch.setattr(command, "look", lambda out: READY)
    yield tmp_path / "out"
    for name in bodies:
        sys.modules.pop(f"bench.final.{name}", None)


NAMES = ["g7_good", "g8_crash", "g9_long"]


def start(out: Path, *more: str) -> int:
    return command.main(["--out", str(out), "--parts", *NAMES, *more])


def test_other_parts_still_run_and_a_restart_continues(parts: Path) -> None:
    out = parts
    out.mkdir()
    assert start(out) == 130
    assert start(out) == 1
    assert (out / "calls").read_text().split() == ["g7_good", "g8_crash", "g9_long", "g9_long"]

    report = json.loads((out / "final-report.json").read_text())
    status = {part["name"]: part["status"] for part in report["parts"]}
    assert [status[n] for n in NAMES] == ["passed", "failed", "failed"]
    assert status["g1_proof"] == "not_tested", "parts that were not chosen are in the report"
    assert "g7_good: A gap." in report["not_tested"]
    text = (out / "final-report.md").read_text()
    assert "Gate G1 has not passed" in text and "secret" not in text
    assert "| **failed** | Too \\| slow. |" in text


def test_other_settings_or_code_start_over_and_keep_the_old_data(
    parts: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = parts
    out.mkdir()
    choice = ["--out", str(out), "--parts", "g7_good"]
    assert command.main(choice) == command.main(choice) == 0
    assert (out / "calls").read_text().split() == ["g7_good"]
    monkeypatch.setattr(command, "look", lambda out: replace(READY, code="b" * 40))
    assert command.main(choice) == 0
    assert command.main([*choice, "--again", "g7_good"]) == 0
    assert (out / "calls").read_text().split() == ["g7_good"] * 3
    assert (out / "g7_good.old-1" / "result.json").exists()
    assert (out / "g7_good.old-2" / "key.txt").exists()
    assert "g7_good.old-1 holds an earlier attempt" in (out / "final-report.md").read_text()


def test_a_quick_run_never_passes(parts: Path) -> None:
    (parts / "quick").mkdir(parents=True)
    assert command.main(["--quick", "--out", str(parts), "--parts", "g7_good"]) == 1
    assert "Quick run. It proves nothing" in (parts / "quick" / "final-report.md").read_text()
    assert load(parts, "g7_good") is None


def test_a_missing_part_is_not_tested(tmp_path: Path, parts: Path) -> None:
    result = command.run_part("g6_missing", tmp_path, False)
    assert (result.status, result.measurements) == ("not_tested", {})


def test_nothing_starts_before_the_requirements_are_met(
    parts: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(command, "look", lambda out: replace(READY, code="a-dirty"))
    assert start(parts) == 2
    assert not parts.exists()
    assert "Fix this: The code is not a clean commit." in capsys.readouterr().err


def settings(gap_s: float | None = 5.0) -> FinalSettings:
    whole = load_settings()
    return replace(whole, g1=replace(whole.g1, gap_s=gap_s))


ALL = ("correctness", "g1_proof", "g4_load")


def test_a_ready_mac_has_nothing_to_fix() -> None:
    assert check(READY, settings(), ALL, quick=False) == []


@pytest.mark.parametrize(
    ("state", "text", "in_quick_too"),
    [
        (replace(READY, code="unknown"), "clean commit", False),
        (replace(READY, free_disk=GIB), "1.0 GiB of disk", False),
        (replace(READY, condition=Condition("normal", "battery")), "Connect it", False),
        (replace(READY, condition=Condition("low power", "mains")), "Low Power Mode", False),
        (replace(READY, condition=Condition("unknown", "mains")), "pmset", False),
        (replace(READY, model_problem="Run: engine pull coder-7b"), "engine pull", True),
        (replace(READY, device_problem="it uses the CPU"), "uv sync", True),
        (replace(READY, machine=replace(MAC, system="Linux")), "Apple silicon", True),
    ],
)
def test_each_problem_says_what_to_do(state: State, text: str, in_quick_too: bool) -> None:
    (finding,) = check(state, settings(), ALL, quick=False)
    assert finding.blocks and text in finding.text
    (quick,) = check(state, settings(), ALL, quick=True)
    assert quick.blocks == in_quick_too


def test_the_gap_is_only_needed_for_g1() -> None:
    (finding,) = check(READY, settings(None), ALL, quick=False)
    assert finding.blocks and "--skip g1_proof" in finding.text
    assert check(READY, settings(None), ["memory"], quick=False) == []


def test_advice_never_blocks() -> None:
    other = replace(MAC, memory_bytes=32 * GIB)
    state = replace(READY, machine=other, can_build_helper=False)
    findings = check(state, settings(), ALL, quick=False)
    assert len(findings) == 3 and not any(f.blocks for f in findings)


def test_parts_for_other_systems_do_not_need_a_mac() -> None:
    linux = replace(READY, machine=replace(MAC, system="Linux", architecture="x86_64"))
    assert check(linux, settings(None), ["g3_platforms", "g4_load"], quick=False) == []


def test_the_24_hour_run_comes_after_speed() -> None:
    names = command.part_names()
    assert names.index("g1_proof") < names.index("g4_load") < names.index("g4_endurance")
    assert names[-1] == "g4_endurance"
    assert isinstance(PartResult("a", "passed", "b").machine, Machine)
