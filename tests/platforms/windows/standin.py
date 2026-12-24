"""Windows for the other systems: the methods of WindowsSystem without Windows."""

import os
from pathlib import Path
from typing import Literal

from engine_app.contracts.memory import MIB
from engine_app.platforms.windows.system import (
    AccessEntry,
    MemoryStatus,
    Security,
    WindowsSystem,
)

USER = "S-1-5-21-1-2-3-1001"
GIB = 1024 * MIB


class StandInWindows(WindowsSystem):
    """Files are real. Their access lists are only remembered, by inode, so a rename keeps them."""

    def __init__(self) -> None:
        self.status: MemoryStatus | None = MemoryStatus(16 * GIB, 6 * GIB, 20 * GIB, 9 * GIB)
        self.private: int | None = 300 * MIB
        self.low: bool | None = False
        self.high: bool | None = True
        self.can_notify = True
        self.keeps_lists = True
        self.lists: dict[int, Security] = {}
        self._kept: list[int] = []
        self.sizes_when_checked: list[int] = []
        self.open_handles: list[int] = []
        self.console: tuple[int, ...] = ()
        self.groups: dict[int, int] = {}
        self.breaks: list[int] = []

    def __del__(self) -> None:
        for handle in self._kept:
            os.close(handle)

    def memory_status(self) -> MemoryStatus | None:
        return self.status

    def private_bytes(self) -> int | None:
        return self.private

    def open_memory_notification(self, kind: Literal["low", "high"]) -> int | None:
        if not self.can_notify:
            return None
        handle = -1 if kind == "low" else -2
        self.open_handles.append(handle)
        return handle

    def is_signaled(self, notification: int) -> bool | None:
        assert notification in self.open_handles
        return self.low if notification == -1 else self.high

    def close(self, handle: int) -> None:
        self.open_handles.remove(handle)
        if handle >= 0:
            os.close(handle)

    def user_sid(self) -> str:
        return USER

    def security(self, path: Path) -> Security:
        return self.lists.get(path.stat().st_ino, Security(USER, None))

    def handle_security(self, handle: int) -> Security:
        info = os.fstat(handle)
        self.sizes_when_checked.append(info.st_size)
        return self.lists.get(info.st_ino, Security(USER, None))

    def create_folder(self, path: Path, sddl: str) -> None:
        assert sddl == f"O:{USER}D:P(A;OICI;FA;;;{USER})"
        path.mkdir()
        handle = os.open(path, os.O_RDONLY)
        self._remember(handle)
        os.close(handle)

    def create_file(self, path: Path, sddl: str) -> int:
        assert sddl == f"O:{USER}D:P(A;;FA;;;{USER})"
        handle = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
        self.open_handles.append(handle)
        self._remember(handle)
        return handle

    def hold_folder(self, path: Path) -> int:
        handle = os.open(path, os.O_RDONLY)
        self.open_handles.append(handle)
        return handle

    def write(self, handle: int, data: bytes) -> None:
        os.write(handle, data)

    def _remember(self, handle: int) -> None:
        # Kept open, or the number of a replaced file would be given to the next new one.
        self._kept.append(os.dup(handle))
        if self.keeps_lists:
            self.lists[os.fstat(handle).st_ino] = Security(USER, (AccessEntry("allow", USER),))

    def console_processes(self) -> tuple[int, ...]:
        return self.console

    def process_group(self, pid: int) -> int | None:
        return self.groups.get(pid)

    def send_break(self, group: int) -> bool:
        self.breaks.append(group)
        return True
