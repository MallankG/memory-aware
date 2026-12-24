from collections.abc import AsyncIterator, Sequence
from pathlib import Path
from typing import Literal

from engine_app.contracts.memory import HOST, UNIFIED, PoolCapacity
from engine_app.contracts.platform import (
    AppPaths,
    Clock,
    MemoryReading,
    PressureEvent,
    PressureMarks,
)
from engine_app.platforms.common import posix_files, processes
from engine_app.platforms.common.directories import standard_paths
from engine_app.platforms.common.system_clock import SystemClock

from .files import KernelFiles
from .pressure import find_source, stall_events
from .system import LinuxMemory, ProcessMemory


class LinuxPlatform:
    """`separate_gpu` says that the backend brings a GPU pool of its own.

    Only the backend knows whether it uses a GPU. One that is installed may still be unused.
    """

    def __init__(
        self,
        *,
        separate_gpu: bool = False,
        files: KernelFiles | None = None,
        clock: Clock | None = None,
    ) -> None:
        self._files = files or KernelFiles()
        self._clock: Clock = clock or SystemClock()
        self._memory = LinuxMemory(self._files)
        self._process = ProcessMemory(self._files, self._clock)
        self._pressure = find_source(self._files)
        self._pool = (
            PoolCapacity(HOST, "host", self._memory.total)
            if separate_gpu
            else PoolCapacity(UNIFIED, "unified", self._memory.total)
        )

    @property
    def pressure_source(self) -> Literal["native", "estimated"]:
        return "native" if self._pressure else "estimated"

    def pools(self) -> Sequence[PoolCapacity]:
        return (self._pool,)

    def pressure_marks(self) -> PressureMarks:
        return PressureMarks(low=15, critical=8, recover=20)

    def read_memory(self) -> MemoryReading:
        available = self._memory.available()
        return MemoryReading(
            at=self._clock.monotonic(),
            process_bytes=self._process.read(),
            available={} if available is None else {self._pool.id: available},
        )

    def pressure_events(self) -> AsyncIterator[PressureEvent]:
        return stall_events(self._files, self._pressure, self._clock)

    def paths(self) -> AppPaths:
        return standard_paths()

    def write_private(self, path: Path, data: bytes) -> None:
        posix_files.write_private(path, data)

    def is_private(self, path: Path) -> bool:
        return posix_files.is_private(path)

    def stop_process(self, pid: int, grace_s: float) -> None:
        processes.stop_process(pid, grace_s)
