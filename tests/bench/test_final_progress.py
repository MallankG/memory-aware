"""Bars and the log. Nothing may appear in the output if it is not a terminal."""

import time
from pathlib import Path

import pytest

from bench.final import progress, tests


@pytest.fixture(autouse=True)
def log(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(progress, "_log", [])
    progress.log_to(tmp_path)
    return tmp_path / progress.LOG


def test_without_a_terminal_there_are_only_lines(
    log: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(progress, "TICK_S", 0.01)
    monkeypatch.setattr(progress, "NOTE_S", 0.02)
    with progress.steps("all", 3, "runs") as shown, progress.clock("one", 0.01):
        shown.done(1)
        progress.say("  a line")
        time.sleep(0.2)
    found = capsys.readouterr()
    assert (found.out, found.err) == ("  a line\n", "")
    lines = log.read_text().splitlines()
    assert lines[0].endswith(" a line") and lines[0][:2] == "20"
    assert lines[1].endswith("one: 0 minutes so far")


def test_running_tests_are_counted_in_the_log(
    tmp_path: Path, log: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    file = tmp_path / "test_some.py"
    file.write_text(
        "import time\ndef test_first_one(): time.sleep(0.5)\ndef test_second(): time.sleep(0.5)\n"
    )
    monkeypatch.setattr(tests, "LOOK_S", 0.05)
    assert tests.run_tests(tmp_path / "raw", [str(file)]).problem == ""
    text = log.read_text()
    assert "test 1 of 2: first one" in text and "test 2 of 2: second" in text
