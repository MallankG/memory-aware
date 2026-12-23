"""Stopping child processes."""

import time
from collections.abc import Callable

import psutil

_POLL_S = 0.02
_KILL_WAIT_S = 5.0


def stop_process(
    pid: int,
    grace_s: float,
    ask: Callable[[psutil.Process], None] = psutil.Process.terminate,
) -> None:
    """Ask a process to stop, then kill it after `grace_s`. Blocks until it has ended.

    `ask` sends the polite request, for systems where that is not SIGTERM. Raises
    PermissionError for another user's process, and TimeoutError if it survives the kill.
    """
    try:
        process = psutil.Process(pid)
        if _ended(process):
            return
        ask(process)
        if _wait(process, grace_s):
            return
        process.kill()
        if not _wait(process, _KILL_WAIT_S):
            raise TimeoutError(f"process {pid} is still running after it was killed")
    except psutil.NoSuchProcess:
        return
    except psutil.AccessDenied as error:
        raise PermissionError(f"not allowed to stop process {pid}") from error


def _wait(process: psutil.Process, seconds: float) -> bool:
    deadline = time.monotonic() + seconds
    while not _ended(process):
        if time.monotonic() >= deadline:
            return False
        time.sleep(_POLL_S)
    return True


def _ended(process: psutil.Process) -> bool:
    # psutil's own wait() would collect the exit status, which belongs to whoever started
    # the child. An ended child that is not collected yet shows up as a zombie.
    try:
        return not process.is_running() or process.status() == psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return True
