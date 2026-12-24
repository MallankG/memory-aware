"""The harness itself."""

import sys
import time
import tomllib
from pathlib import Path

import pytest
from e2e.processes import Child, HarnessError
from e2e.service import Installation, fake_only, settings_text, words

STUBBORN = """
import signal, subprocess, sys, time
for name in ("SIGTERM", "SIGINT", "SIGBREAK"):
    if hasattr(signal, name):
        signal.signal(getattr(signal, name), signal.SIG_IGN)
if len(sys.argv) > 1:
    options = {} if sys.platform == "win32" else {"start_new_session": True}
    subprocess.Popen([sys.executable, "-c", sys.argv[1]], **options)
    if sys.argv[2] == "leave":
        raise SystemExit
print("up", flush=True)
time.sleep(600)
"""


def test_orphans_in_another_group_are_found_and_killed(tmp_path: Path) -> None:
    child = Child([sys.executable, "-c", STUBBORN, STUBBORN, "leave"], tmp_path / "log")
    try:
        assert child.wait(30) == 0
        with pytest.raises(HarnessError, match="left processes behind"):
            child.wait_gone(0.2)
    finally:
        child.kill()
    assert not child.members()


def test_a_program_that_ignores_signals_runs_into_the_limit(tmp_path: Path) -> None:
    child = Child([sys.executable, "-c", STUBBORN, STUBBORN, "stay"], tmp_path / "log")
    try:
        child.wait_until(lambda: child.output().count("up") == 2, 30, "both started")
        child.terminate()
        begun = time.monotonic()
        with pytest.raises(HarnessError, match="still running"):
            child.wait(0.5)
        assert time.monotonic() - begun < 5
    finally:
        child.kill()
    assert not child.members()
    child.kill()


def test_settings_follow_the_format_of_the_prd() -> None:
    settings = {"budget": 3072, "limits": {"max_active": 2}, "queue_timeout_s": {"normal": 1.5}}
    assert tomllib.loads(settings_text(settings)) == settings


@fake_only
def test_commands_run_on_the_simulated_machine(tmp_path: Path) -> None:
    installation = Installation(tmp_path)
    _, child = installation.attempt("doctor")
    for name in ("System", "Port", "Memory", "Memory pressure", "Private files"):
        assert f"ok       {name}: " in child.printed(), child.output()
    installation.set_pressure("critical")
    _, child = installation.attempt("doctor")
    assert "Memory pressure: the system reports critical memory pressure" in child.printed()


@fake_only
def test_prompts_have_about_the_size_that_was_asked_for() -> None:
    assert 0.9 * 8192 < len(words(8192)) < 1.1 * 8192
    assert words(512, 1) != words(512, 2)
