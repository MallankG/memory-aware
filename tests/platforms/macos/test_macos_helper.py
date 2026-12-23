"""The event stream, with a stand-in helper on any POSIX system and the real one on a Mac."""

import asyncio
import os
import subprocess
import sys
import time
from collections.abc import AsyncGenerator, Callable, Iterator
from contextlib import aclosing
from itertools import pairwise
from pathlib import Path

import psutil
import pytest

from engine_app.contracts.enums import PressureLevel
from engine_app.contracts.platform import PressureEvent
from engine_app.platforms.common.system_clock import SystemClock
from engine_app.platforms.macos.helper import (
    HELPER_NAME,
    OVERRIDE,
    find_helper,
    helper_events,
    parse_line,
)

posix = pytest.mark.skipif(sys.platform == "win32", reason="POSIX only")

HEALTHY = """
import os, sys, threading, time
def beat():
    while True:
        os.write(1, b"normal\\n")
        time.sleep(0.2)
threading.Thread(target=beat, daemon=True).start()
sys.stdin.buffer.read()
os._exit(0)
"""

PARENT = """
import asyncio, sys
from pathlib import Path
import psutil
from engine_app.platforms.common.system_clock import SystemClock
from engine_app.platforms.macos.helper import helper_events
async def main():
    async for _ in helper_events(Path(sys.argv[1]), SystemClock()):
        print(psutil.Process().children()[0].pid, flush=True)
asyncio.run(main())
"""


@pytest.fixture
def fake(tmp_path: Path) -> Callable[[str], Path]:
    def write(program: str) -> Path:
        path = tmp_path / HELPER_NAME
        path.write_text(f"#!{sys.executable} -I\n{program}")
        path.chmod(0o755)
        return path

    return write


def events_of(helper: Path) -> AsyncGenerator[PressureEvent]:
    return helper_events(helper, SystemClock())


@pytest.fixture(autouse=True)
def others() -> Iterator[None]:
    """Other tests can leave a child behind, such as Python's multiprocessing tracker."""
    _others.update(psutil.Process().children())
    yield
    _others.clear()


_others: set[psutil.Process] = set()


def children() -> list[psutil.Process]:
    """Children that the current test started."""
    return [child for child in psutil.Process().children() if child not in _others]


def only_child() -> psutil.Process:
    (child,) = children()
    return child


async def seconds_to_end(events: AsyncGenerator[PressureEvent]) -> float:
    began = time.monotonic()
    async with asyncio.timeout(10):
        async for _ in events:
            pass
    return time.monotonic() - began


@pytest.mark.parametrize(
    ("line", "level"),
    [
        (b"normal\n", PressureLevel.NORMAL),
        (b"warning\n", PressureLevel.CONSTRAINED),
        (b"critical\n", PressureLevel.CRITICAL),
        *[(bad, None) for bad in (b"", b"\n", b"normal", b" normal\n", b"NORMAL\n", b"4\n")],
        *[(bad, None) for bad in (b"normal\r\n", b"normal warning\n", b"\xff\n")],
    ],
)
def test_only_exact_lines_are_understood(line: bytes, level: PressureLevel | None) -> None:
    assert parse_line(line) is level


class StreamChecks:
    @pytest.fixture
    def helper(self) -> Path:
        raise NotImplementedError

    async def test_beats_at_least_every_second(self, helper: Path) -> None:
        async with aclosing(events_of(helper)) as events:
            times = [(await anext(events)).at for _ in range(4)]
        gaps = [b - a for a, b in pairwise(times)]
        assert all(0 <= gap < 1 for gap in gaps)

    @pytest.mark.parametrize("how", ["kill", "suspend"])
    async def test_prs_05_stopped_helper_is_reported_within_2_seconds(
        self, helper: Path, how: str
    ) -> None:
        async with aclosing(events_of(helper)) as events:
            await anext(events)
            child = only_child()
            child.kill() if how == "kill" else child.suspend()
            assert await seconds_to_end(events) < 2
        assert not children()

    async def test_closing_the_events_ends_the_helper(self, helper: Path) -> None:
        events = events_of(helper)
        await anext(events)
        assert children()
        await events.aclose()
        assert not children()

    async def test_canceling_the_reader_ends_the_helper(self, helper: Path) -> None:
        started = asyncio.Event()

        async def read() -> None:
            async for _ in events_of(helper):
                started.set()

        task = asyncio.create_task(read())
        async with asyncio.timeout(10):
            await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert not children()

    def test_helper_ends_when_its_input_closes(self, helper: Path) -> None:
        with subprocess.Popen([helper], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as child:
            assert child.stdin is not None and child.stdout is not None
            child.stdout.readline()
            child.stdin.close()
            assert child.wait(2) == 0

    def test_helper_never_outlives_its_parent(self, helper: Path) -> None:
        with subprocess.Popen(
            [sys.executable, "-c", PARENT, str(helper)], stdout=subprocess.PIPE
        ) as parent:
            assert parent.stdout is not None
            orphan = psutil.Process(int(parent.stdout.readline()))
            parent.kill()
        assert has_ended(orphan, within=2)


def has_ended(process: psutil.Process, within: float) -> bool:
    deadline = time.monotonic() + within
    while time.monotonic() < deadline:
        try:
            if not process.is_running() or process.status() == psutil.STATUS_ZOMBIE:
                return True
        except psutil.NoSuchProcess:
            return True
        time.sleep(0.02)
    return False


@posix
class TestStandInHelper(StreamChecks):
    @pytest.fixture
    def helper(self, fake: Callable[[str], Path]) -> Path:
        return fake(HEALTHY)


@pytest.mark.skipif(sys.platform != "darwin", reason="needs macOS")
class TestNativeHelper(StreamChecks):
    @pytest.fixture
    def helper(self, native_helper: Path) -> Path:
        return native_helper

    async def test_first_level_agrees_with_the_kernel(self, helper: Path) -> None:
        name = "kern.memorystatus_vm_pressure_level"
        levels = {
            "1": PressureLevel.NORMAL,
            "2": PressureLevel.CONSTRAINED,
            "4": PressureLevel.CRITICAL,
        }
        for _ in range(3):  # The level may change between the two readings.
            async with aclosing(events_of(helper)) as events:
                level = (await anext(events)).level
            process = await asyncio.create_subprocess_exec(
                "/usr/sbin/sysctl", "-n", name, stdout=asyncio.subprocess.PIPE
            )
            value = (await process.communicate())[0].decode().strip()
            if levels[value] is level:
                return
        pytest.fail(f"the helper says {level}, the kernel says {value}")

    def test_helper_ends_with_its_parent_even_if_its_input_stays_open(self, helper: Path) -> None:
        """Another process may have inherited the other end of the pipe."""
        read_end, write_end = os.pipe()
        try:
            launch = "import subprocess, sys; print(subprocess.Popen([sys.argv[1]]).pid)"
            # The launcher's output is the helper's too, so read one line only.
            with subprocess.Popen(
                [sys.executable, "-c", launch + "; sys.stdout.flush()", str(helper)],
                stdin=read_end,
                stdout=subprocess.PIPE,
                text=True,
            ) as launcher:
                assert launcher.stdout is not None
                pid = next(int(line) for line in launcher.stdout if line.strip().isdigit())
                launcher.wait(10)
                try:
                    orphan = psutil.Process(pid)
                except psutil.NoSuchProcess:
                    return
                assert has_ended(orphan, within=2)
        finally:
            os.close(read_end)
            os.close(write_end)


@posix
class TestMisbehavingHelper:
    @pytest.mark.parametrize(
        "tail",
        ["b'nonsense\\n'", "b'normal'", "b'x' * 200_000", "b''"],
        ids=["unknown", "unfinished", "endless", "exits"],
    )
    async def test_bad_output_ends_the_events(self, fake: Callable[[str], Path], tail: str) -> None:
        helper = fake(
            "import sys\nsys.stdout.buffer.write(b'warning\\ncritical\\n' + " + tail + ")\n"
        )
        levels = [event.level async for event in events_of(helper)]
        assert levels == [PressureLevel.CONSTRAINED, PressureLevel.CRITICAL]
        assert not children()

    async def test_slow_reader_can_still_close(self, fake: Callable[[str], Path]) -> None:
        """Output piles up until the pipe is full. Closing must not wait forever."""
        helper = fake("import os\nwhile True: os.write(1, b'normal\\n' * 1000)\n")
        events = events_of(helper)
        await anext(events)
        await asyncio.sleep(0.3)
        async with asyncio.timeout(5):
            await events.aclose()
        assert not children()

    async def test_helper_that_cannot_start(self, tmp_path: Path) -> None:
        assert [event async for event in events_of(tmp_path / "missing")] == []


@posix
def test_override_selects_the_helper(fake: Callable[[str], Path], tmp_path: Path) -> None:
    helper = fake(HEALTHY)
    assert find_helper({OVERRIDE: str(helper)}) == helper
    helper.chmod(0o644)
    assert find_helper({OVERRIDE: str(helper)}) is None, "not executable"
    assert find_helper({OVERRIDE: str(tmp_path / "missing")}) is None
