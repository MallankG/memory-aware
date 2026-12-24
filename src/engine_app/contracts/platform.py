"""Interface to an operating system."""

from collections.abc import AsyncIterator, Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

from .backend import Availability
from .enums import PressureLevel
from .memory import Bytes, PoolCapacity


class Clock(Protocol):
    def monotonic(self) -> float: ...

    async def sleep(self, seconds: float) -> None: ...


@dataclass(frozen=True, slots=True)
class MemoryReading:
    at: float
    """Monotonic seconds."""
    process_bytes: int | None
    """Memory charged to this process. None if it cannot be read."""
    available: Bytes
    """Free and reclaimable memory. A pool that cannot be read is absent, never zero."""


@dataclass(frozen=True, slots=True)
class PressureEvent:
    """A native signal, or a heartbeat that repeats the current level."""

    at: float
    level: PressureLevel


@dataclass(frozen=True, slots=True)
class PressureMarks:
    """Available memory as whole percentages of a pool."""

    low: int = 15
    critical: int = 8
    recover: int = 20


@dataclass(frozen=True, slots=True)
class AppPaths:
    config: Path
    data: Path
    models: Path
    logs: Path


class Platform(Protocol):
    @property
    def pressure_source(self) -> Literal["native", "estimated"]: ...

    def pools(self) -> Sequence[PoolCapacity]:
        """System memory pools. On Linux, total respects the container limit."""
        ...

    def pressure_marks(self) -> PressureMarks: ...

    def read_memory(self) -> MemoryReading: ...

    def pressure_events(self) -> AsyncIterator[PressureEvent]:
        """Yield events at least every second while healthy.

        Ends when the source stops. An estimated platform yields nothing.
        """
        ...

    def paths(self) -> AppPaths: ...

    def write_private(self, path: Path, data: bytes) -> None:
        """Atomically write a file only the current user can read.

        Creates private parent folders. Raises PermissionError if `path` is a symlink.
        """
        ...

    def is_private(self, path: Path) -> bool: ...

    def stop_process(self, pid: int, grace_s: float) -> None:
        """Ask a child to stop, then force it after grace_s. A gone process is fine."""
        ...


class PlatformFactory(Protocol):
    def __call__(self, *, separate_gpu: bool = False) -> Platform:
        """With `separate_gpu`, system memory is the pool "host" instead of "unified".

        Only the backend knows this, so the worker passes `bool(backend.device_pools())`.
        An installed GPU does not prove that the model runs on it.
        """
        ...


@dataclass(frozen=True, slots=True)
class PlatformPlugin:
    """Defined as PLUGIN in platforms/<name>/plugin.py, which must import on every system."""

    name: str
    probe: Callable[[], Availability]
    create: PlatformFactory
