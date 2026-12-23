"""A platform whose memory and pressure are set by the test."""

import asyncio
import os
import signal
import tempfile
import time
from collections.abc import AsyncIterator, Sequence
from pathlib import Path
from typing import Literal

from engine_app.contracts.enums import PressureLevel
from engine_app.contracts.memory import MIB, UNIFIED, PoolCapacity
from engine_app.contracts.platform import (
    AppPaths,
    Clock,
    MemoryReading,
    PressureEvent,
    PressureMarks,
)

from .clock import FakeClock


class FakePlatform:
    """Files go under `root`. "Private" is recorded, not enforced."""

    def __init__(
        self,
        root: Path | None = None,
        clock: Clock | None = None,
        total: int = 24 * 1024 * MIB,
        pressure_source: Literal["native", "estimated"] = "native",
    ) -> None:
        self.root = root or Path(tempfile.mkdtemp(prefix="engine-fake-"))
        self.clock: Clock = clock or FakeClock()
        self.total = total
        self.available: int | None = total // 2
        """Set to None to imitate a failed reading."""
        self.process_bytes: int | None = 100 * MIB
        self._source = pressure_source
        self._private: set[Path] = set()
        self._events: asyncio.Queue[PressureEvent | None] = asyncio.Queue()
        if pressure_source == "native":
            self.send_pressure(PressureLevel.NORMAL)

    # Test controls

    def send_pressure(self, level: PressureLevel) -> None:
        self._events.put_nowait(PressureEvent(self.clock.monotonic(), level))

    def stop_sensor(self) -> None:
        self._events.put_nowait(None)

    # Platform

    @property
    def pressure_source(self) -> Literal["native", "estimated"]:
        return self._source

    def pools(self) -> Sequence[PoolCapacity]:
        return (PoolCapacity(UNIFIED, "unified", self.total),)

    def pressure_marks(self) -> PressureMarks:
        return PressureMarks()

    def read_memory(self) -> MemoryReading:
        available = {} if self.available is None else {UNIFIED: self.available}
        return MemoryReading(self.clock.monotonic(), self.process_bytes, available)

    async def pressure_events(self) -> AsyncIterator[PressureEvent]:
        if self._source == "estimated":
            return
        while (event := await self._events.get()) is not None:
            yield event

    def paths(self) -> AppPaths:
        r = self.root
        return AppPaths(r / "config", r / "data", r / "models", r / "logs")

    def write_private(self, path: Path, data: bytes) -> None:
        if path.is_symlink():
            raise PermissionError("refusing to write through a link")
        path.parent.mkdir(parents=True, exist_ok=True)
        handle, temporary = tempfile.mkstemp(dir=path.parent)
        with os.fdopen(handle, "wb") as file:
            file.write(data)
        os.replace(temporary, path)
        self._private.add(path)

    def is_private(self, path: Path) -> bool:
        return path in self._private

    def stop_process(self, pid: int, grace_s: float) -> None:
        # On Windows os.kill always terminates at once, which is enough for a fake.
        try:
            os.kill(pid, signal.SIGTERM)
            deadline = time.monotonic() + grace_s
            while os.name == "posix" and time.monotonic() < deadline:
                if os.waitpid(pid, os.WNOHANG)[0] == pid:
                    return
                time.sleep(0.01)
            if os.name == "posix":
                os.kill(pid, signal.SIGKILL)
        except (ProcessLookupError, ChildProcessError, PermissionError):
            return
