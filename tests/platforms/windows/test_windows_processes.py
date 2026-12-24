import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import psutil
import pytest
from platforms.windows.standin import StandInWindows

from engine_app.platforms.windows.processes import can_ask, stop_process

windows_only = pytest.mark.skipif(sys.platform != "win32", reason="needs Windows")
NO_WINDOW, DETACHED = 0x08000000, 0x8


@pytest.mark.parametrize(
    ("console", "groups", "expected"),
    [
        ((1, 42), {42: 42}, True),
        ((1, 42), {42: 1}, False),
        ((1, 42), {}, False),
        ((1,), {42: 42}, False),
        ((), {42: 42}, False),
    ],
    ids=["leader", "member", "unreadable", "other-console", "no-console"],
)
def test_only_a_group_leader_on_this_console_is_asked(
    console: tuple[int, ...], groups: dict[int, int], expected: bool
) -> None:
    windows = StandInWindows()
    windows.console, windows.groups = console, groups
    assert can_ask(windows, 42) == expected


def sleeper(program: str = "import time; print(0, flush=True); time.sleep(60)") -> Any:
    child = subprocess.Popen([sys.executable, "-c", program], stdout=subprocess.PIPE)
    assert child.stdout is not None
    return child, int(child.stdout.readline())


def test_child_that_cannot_be_asked_gets_the_grace_time() -> None:
    windows = StandInWindows()
    child, _ = sleeper()
    with child:
        began = time.monotonic()
        stop_process(windows, child.pid, 0.3)
        assert 0.3 <= time.monotonic() - began < 5
        assert child.wait(5) != 0 and windows.breaks == []


def test_leader_is_asked_once() -> None:
    windows = StandInWindows()
    child, _ = sleeper()
    with child:
        windows.console, windows.groups = (child.pid,), {child.pid: child.pid}
        stop_process(windows, child.pid, 0.1)
        assert windows.breaks == [child.pid]


def test_children_of_the_child_are_ended_too() -> None:
    child, grandchild = sleeper(
        "import subprocess, sys, time;"
        "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']);"
        "print(p.pid, flush=True); time.sleep(60)"
    )
    with child:
        assert psutil.pid_exists(grandchild)
        stop_process(StandInWindows(), child.pid, 0.1)
    # Elsewhere, a process whose parent is gone may stay listed until somebody collects it.
    if psutil.pid_exists(grandchild):
        assert psutil.Process(grandchild).status() == psutil.STATUS_ZOMBIE


def test_own_process_and_its_parents_are_refused() -> None:
    windows = StandInWindows()
    for pid in (os.getpid(), os.getppid(), 0, -1):
        with pytest.raises(ValueError, match="refusing"):
            stop_process(windows, pid, 0)


def test_gone_process_is_fine() -> None:
    child = subprocess.Popen([sys.executable, "-c", ""])
    child.wait()
    windows = StandInWindows()
    stop_process(windows, child.pid, 1)
    assert windows.breaks == []


def session(flags: int, out: Path) -> dict[str, Any]:
    script = Path(__file__).with_name("console_session.py")
    with out.open("wb") as file:
        done = subprocess.run(
            [sys.executable, str(script)],
            creationflags=flags,
            stdin=subprocess.DEVNULL,
            stdout=file,
            stderr=subprocess.PIPE,
            timeout=120,
        )
    assert done.returncode == 0, done.stderr.decode(errors="replace")
    found: dict[str, Any] = json.loads(out.read_text())
    return found


@windows_only
class TestConsole:
    @pytest.fixture(scope="class")
    def seen(self, tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
        """A console without a window, shared by the caller and its children."""
        return session(NO_WINDOW, tmp_path_factory.mktemp("console") / "out")

    def test_event_ends_a_leader_at_once(self, seen: dict[str, Any]) -> None:
        polite, default = seen["polite"], seen["default"]
        assert polite["can_ask"] and polite["code"] == 7 and polite["seconds"] < 1, polite
        assert default["can_ask"] and default["seconds"] < 1, default
        assert polite["python_gone"] and default["python_gone"]

    def test_stubborn_leader_is_ended_after_the_grace(self, seen: dict[str, Any]) -> None:
        stubborn = seen["stubborn"]
        assert stubborn["can_ask"] and 1 <= stubborn["seconds"] < 5, stubborn
        assert stubborn["python_gone"]

    @pytest.mark.parametrize("case", ["same_group", "own_console", "no_window"])
    def test_unreachable_child_is_ended_after_the_grace(
        self, seen: dict[str, Any], case: str
    ) -> None:
        found = seen[case]
        assert not found["can_ask"] and 1 <= found["seconds"] < 5, found
        assert found["leads_group"] == (case != "same_group"), found
        assert found["code"] != 7 and found["python_gone"], found

    def test_nobody_else_is_stopped(self, seen: dict[str, Any]) -> None:
        assert seen["console"] and seen["others_alive"]

    def test_caller_without_a_console(self, tmp_path: Path) -> None:
        seen = session(DETACHED, tmp_path / "out")
        assert seen["console"] == 0 and seen["others_alive"]
        for case in ("polite", "stubborn", "same_group"):
            assert not seen[case]["can_ask"] and seen[case]["python_gone"], seen
