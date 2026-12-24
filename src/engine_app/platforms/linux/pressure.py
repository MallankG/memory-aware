"""Memory pressure from the kernel's pressure stall information (PSI).

PSI counts the time that tasks waited for memory. `some` means at least one task waited and
`full` means that all of them did, so no work was done. The counters are cumulative and exact
at every read. The averages next to them change only every two seconds, so they are not used.
"""

import re
from collections.abc import AsyncGenerator
from dataclasses import dataclass

from engine_app.contracts.enums import PressureLevel
from engine_app.contracts.platform import Clock, PressureEvent

from .cgroups import pressure_folder
from .files import KernelFiles

SYSTEM_FILE = "/proc/pressure/memory"
INTERVAL_S = 0.5

# Starting values, not calibrated on real workloads. WP-19 replaces them with measured ones.
CONSTRAINED_SOME = 0.10
"""Share of the interval in which some task waited."""
CRITICAL_FULL = 0.30
"""Share in which every task waited, in two intervals in a row. This cancels requests."""

_LINE = re.compile(r"^(some|full) .*\btotal=(\d+)$", re.MULTILINE | re.ASCII)


@dataclass(frozen=True, slots=True)
class Stalls:
    """Microseconds since the group or the system started."""

    some: int
    full: int


def parse_stalls(text: str | None) -> Stalls | None:
    found = {name: int(total) for name, total in _LINE.findall(text or "")}
    if "some" not in found or "full" not in found:
        return None
    return Stalls(found["some"], found["full"])


def find_source(files: KernelFiles) -> str | None:
    """The pressure of this process's own group, or of the whole system.

    A file can exist and still refuse to be read, if pressure tracking is switched off.
    """
    folder = pressure_folder(files)
    candidates = [f"{folder}/memory.pressure"] if folder else []
    for path in (*candidates, SYSTEM_FILE):
        if parse_stalls(files.text(path)) is not None:
            return path
    return None


def level_of(some: float, full: float, full_before: float) -> PressureLevel:
    if min(full, full_before) >= CRITICAL_FULL:
        return PressureLevel.CRITICAL
    # A single bad interval only constrains.
    if some >= CONSTRAINED_SOME or full >= CRITICAL_FULL:
        return PressureLevel.CONSTRAINED
    return PressureLevel.NORMAL


async def stall_events(
    files: KernelFiles, source: str | None, clock: Clock
) -> AsyncGenerator[PressureEvent]:
    """One event per interval. Ends when the source cannot be read any more.

    An event carries the time its interval began. The engine acts again on a critical signal
    only if it is newer than the last cancellation, and stalls from before that must not count.
    """
    if source is None:
        return
    before, since = parse_stalls(files.text(source)), clock.monotonic()
    full_before = 0.0
    while before is not None:
        await clock.sleep(INTERVAL_S)
        stalls, now = parse_stalls(files.text(source)), clock.monotonic()
        if stalls is None:
            return
        length = max(now - since, INTERVAL_S) * 1_000_000
        some, full = (stalls.some - before.some) / length, (stalls.full - before.full) / length
        yield PressureEvent(since, level_of(some, full, full_before))
        before, since, full_before = stalls, now, full
