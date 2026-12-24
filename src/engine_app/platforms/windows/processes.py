"""Stopping a child: Ctrl+Break first, then termination."""

import os
from contextlib import suppress

import psutil

from engine_app.platforms.common import processes

from .system import WindowsSystem

_TREE_WAIT_S = 5.0


def stop_process(system: WindowsSystem, pid: int, grace_s: float) -> None:
    """Ask a process to stop, then end it and its children after `grace_s`. Blocks until then.

    A child without its own process group on this console cannot be asked. It still gets the
    grace time, because it may have been told to stop in another way.

    Raises ValueError for the calling process and the ones that started it, PermissionError for
    another user's process, and TimeoutError if something survives.
    """
    if pid <= 0 or pid in _own_line():
        raise ValueError(f"refusing to stop process {pid}, which runs this program")
    children: list[psutil.Process] = []

    def ask(process: psutil.Process) -> None:
        # In a virtual environment, python.exe only starts the real Python and waits for it.
        # Windows does not end children with their parent, so remember them.
        children.extend(process.children(recursive=True))
        if can_ask(system, pid):
            system.send_break(pid)

    processes.stop_process(pid, grace_s, ask)
    _end(children)


def can_ask(system: WindowsSystem, pid: int) -> bool:
    """True if Ctrl+Break can reach this process and its group, and nothing else.

    For a process that leads no group, Windows sends the event to the whole console, which
    includes the caller. When in doubt, the answer is no.
    """
    return pid in system.console_processes() and system.process_group(pid) == pid


def _own_line() -> set[int]:
    line = {os.getpid()}
    with suppress(psutil.Error):
        line.update(process.pid for process in psutil.Process().parents())
    return line


def _end(children: list[psutil.Process]) -> None:
    for child in children:
        with suppress(psutil.NoSuchProcess):
            try:
                child.kill()  # Checks first that the number was not given to another process.
            except psutil.AccessDenied as error:
                raise PermissionError(f"not allowed to stop process {child.pid}") from error
    _, alive = psutil.wait_procs(children, timeout=_TREE_WAIT_S)
    if alive:
        raise TimeoutError(f"process {alive[0].pid} is still running after it was killed")
