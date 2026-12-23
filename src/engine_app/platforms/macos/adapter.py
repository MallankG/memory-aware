from collections.abc import AsyncIterator, Sequence
from pathlib import Path
from typing import Literal

from engine_app.contracts.memory import UNIFIED, PoolCapacity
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

from .helper import helper_events
from .system import MacSystem


class MacPlatform:
    """Without a `helper`, pressure is estimated from available memory alone."""

    def __init__(
        self,
        helper: Path | None = None,
        system: MacSystem | None = None,
        clock: Clock | None = None,
    ) -> None:
        self._helper = helper
        self._system = system or MacSystem()
        self._clock: Clock = clock or SystemClock()
        total = self._system.total()
        if total is None:
            raise OSError("cannot read the size of physical memory")
        self._total = total

    @property
    def pressure_source(self) -> Literal["native", "estimated"]:
        return "native" if self._helper else "estimated"

    def pools(self) -> Sequence[PoolCapacity]:
        return (PoolCapacity(UNIFIED, "unified", self._total),)

    def pressure_marks(self) -> PressureMarks:
        return PressureMarks(low=15, critical=8, recover=20)

    def read_memory(self) -> MemoryReading:
        available = self._system.available()
        return MemoryReading(
            at=self._clock.monotonic(),
            process_bytes=self._system.footprint(),
            available={} if available is None else {UNIFIED: min(available, self._total)},
        )

    def pressure_events(self) -> AsyncIterator[PressureEvent]:
        return helper_events(self._helper, self._clock)

    def paths(self) -> AppPaths:
        return standard_paths()

    def write_private(self, path: Path, data: bytes) -> None:
        posix_files.write_private(path, data)

    def is_private(self, path: Path) -> bool:
        return posix_files.is_private(path)

    def stop_process(self, pid: int, grace_s: float) -> None:
        processes.stop_process(pid, grace_s)
