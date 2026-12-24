"""Real child processes with a time limit on everything and no survivors."""

import os
import signal
import subprocess
import sys
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from pathlib import Path

import psutil

MARK = "ENGINE_E2E_RUN"
"""Every process started here inherits this variable, so none can hide from `members`."""
KILL_S = 10.0


class HarnessError(AssertionError):
    """The process did not do what the test needs. The message ends with its output."""


class Child:
    """One program and everything it starts. Output goes to files, so no pipe can fill up."""

    def __init__(
        self, command: Sequence[str | Path], log: Path, env: Mapping[str, str] | None = None
    ) -> None:
        self._logs = log.with_suffix(".out"), log.with_suffix(".err")
        self._mark = uuid.uuid4().hex
        # A group of its own, so that a stop signal never reaches the test run.
        group = (
            subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0  # type: ignore[attr-defined, unused-ignore]
        )
        with self._logs[0].open("wb") as out, self._logs[1].open("wb") as err:
            self._process = subprocess.Popen(
                [str(part) for part in command],
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=err,
                env={**(os.environ if env is None else env), MARK: self._mark},
                start_new_session=True,
                creationflags=group,
            )

    @property
    def exit_code(self) -> int | None:
        return self._process.poll()

    def printed(self) -> str:
        """Standard output only."""
        return self._logs[0].read_text(encoding="utf-8", errors="replace")

    def output(self) -> str:
        """Everything the program and its children wrote."""
        return self.printed() + self._logs[1].read_text(encoding="utf-8", errors="replace")

    def output_bytes(self) -> int:
        """Size of everything written so far, without reading it."""
        return sum(log.stat().st_size for log in self._logs)

    def warnings(self) -> str:
        """What the program and its children wrote to standard error."""
        return self._logs[1].read_text(encoding="utf-8", errors="replace")

    def members(self) -> list[psutil.Process]:
        """Every running process that belongs to this child, also orphans in other groups."""
        found = []
        for process in psutil.process_iter():
            # Processes of other users, and those that end meanwhile, cannot be read.
            with suppress(psutil.Error, OSError):
                if (
                    process.environ().get(MARK) == self._mark
                    and process.status() != psutil.STATUS_ZOMBIE
                ):
                    found.append(process)
        return found

    def wait_until(self, ready: Callable[[], bool], timeout_s: float, what: str) -> None:
        """Fail at once if the program ends, and after `timeout_s` if it never gets ready."""
        deadline = time.monotonic() + timeout_s
        while not ready():
            if self.exit_code is not None:
                raise self.error(f"ended with {self.exit_code} before: {what}")
            if time.monotonic() > deadline:
                raise self.error(f"took more than {timeout_s:g} s: {what}")
            time.sleep(0.05)

    def wait(self, timeout_s: float) -> int:
        """The exit code of a program that ends by itself."""
        try:
            return self._process.wait(timeout_s)
        except subprocess.TimeoutExpired:
            raise self.error(f"still running after {timeout_s:g} s") from None

    def interrupt(self) -> None:
        """What a terminal does on Ctrl-C: every process of the group gets the signal."""
        if sys.platform == "win32":
            self._process.send_signal(signal.CTRL_BREAK_EVENT)
        else:
            os.killpg(self._process.pid, signal.SIGINT)

    def terminate(self) -> None:
        """What a service manager does: only the main process is told."""
        if sys.platform == "win32":
            self._process.send_signal(signal.CTRL_BREAK_EVENT)
        else:
            self._process.terminate()

    def wait_gone(self, timeout_s: float) -> None:
        """Fail if any process of this child is left after `timeout_s`."""
        deadline = time.monotonic() + timeout_s
        while left := self.members():
            if time.monotonic() > deadline:
                names = [_describe(p) for p in left]
                raise self.error(f"left processes behind: {', '.join(names)}")
            time.sleep(0.05)

    def kill(self) -> None:
        """End everything now. Safe to call twice and after any failure."""
        deadline = time.monotonic() + KILL_S
        while members := self.members():
            for process in members:
                with suppress(psutil.Error):
                    process.kill()
            if time.monotonic() > deadline:
                raise self.error("could not be killed")
            time.sleep(0.02)
        self._process.wait(KILL_S)

    def error(self, message: str) -> HarnessError:
        return HarnessError(f"{message}\n--- output ---\n{self.output()[-4000:]}")


def _describe(process: psutil.Process) -> str:
    with suppress(psutil.Error):
        return f"{process.pid} {' '.join(process.cmdline())[:200]}"
    return str(process.pid)
