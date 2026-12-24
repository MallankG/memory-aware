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
from engine_app.platforms.common.directories import standard_paths
from engine_app.platforms.common.system_clock import SystemClock

from . import files, processes
from .pressure import has_notifications, memory_events
from .system import WindowsSystem


class WindowsPlatform:
    """With `separate_gpu`, system memory is the host pool beside the pool of the GPU.

    It must match the backend: true exactly when `ModelBackend.device_pools()` is not empty.
    """

    def __init__(
        self,
        separate_gpu: bool = False,
        system: WindowsSystem | None = None,
        clock: Clock | None = None,
    ) -> None:
        self._system = system or WindowsSystem()
        self._clock: Clock = clock or SystemClock()
        self._pool = HOST if separate_gpu else UNIFIED
        status = self._system.memory_status()
        if status is None:
            raise OSError("cannot read the size of physical memory")
        # A job object, as used by containers, can allow this process less than the machine has.
        self._total = min(status.total_physical, status.commit_limit)
        self._watched = has_notifications(self._system)

    @property
    def pressure_source(self) -> Literal["native", "estimated"]:
        return "native" if self._watched else "estimated"

    def pools(self) -> Sequence[PoolCapacity]:
        kind: Literal["host", "unified"] = "host" if self._pool == HOST else "unified"
        return (PoolCapacity(self._pool, kind, self._total),)

    def pressure_marks(self) -> PressureMarks:
        # Starting values from the PRD, not measured. WP-19 calibrates them.
        return PressureMarks(low=15, critical=8, recover=20)

    def read_memory(self) -> MemoryReading:
        at, status = self._clock.monotonic(), self._system.memory_status()
        available = {}
        if status is not None:
            # Windows never promises more memory than it can back with RAM or page file, so an
            # allocation fails without free commit even while RAM is free.
            free = min(status.available_physical, status.available_commit, self._total)
            available[self._pool] = free
        return MemoryReading(at, self._system.private_bytes(), available)

    def pressure_events(self) -> AsyncIterator[PressureEvent]:
        return memory_events(self._system, self._clock)

    def paths(self) -> AppPaths:
        return standard_paths()

    def write_private(self, path: Path, data: bytes) -> None:
        files.write_private(self._system, path, data)

    def is_private(self, path: Path) -> bool:
        return files.is_private(self._system, path)

    def stop_process(self, pid: int, grace_s: float) -> None:
        processes.stop_process(self._system, pid, grace_s)
