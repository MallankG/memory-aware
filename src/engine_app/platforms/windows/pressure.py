"""Pressure from the memory resource notifications of Windows.

Windows keeps two states for the whole system, and there is a range where neither is set:

| Low is set | High is set | Level | Reason |
| --- | --- | --- | --- |
| yes | any | critical | Set only when very little RAM is left, far below the critical mark |
| no | no | constrained | Microsoft asks applications to keep their memory use constant here |
| no | yes | normal | Applications may allocate more |

The mapping is reasoned from the documentation. It is not calibrated until WP-19 measures it.
Both states concern RAM only. A shortage of commit shows in the available memory instead.
"""

from collections.abc import AsyncGenerator, Iterator
from contextlib import contextmanager

from engine_app.contracts.enums import PressureLevel
from engine_app.contracts.platform import Clock, PressureEvent

from .system import WindowsSystem

POLL_S = 0.25
HEARTBEAT_S = 0.5
"""The contract asks for one event a second. This leaves room for a late timer."""


def has_notifications(system: WindowsSystem) -> bool:
    with _notifications(system) as handles:
        return _level(system, handles) is not None


async def memory_events(system: WindowsSystem, clock: Clock) -> AsyncGenerator[PressureEvent]:
    """Ends when Windows no longer answers."""
    with _notifications(system) as handles:
        last: PressureEvent | None = None
        while (level := _level(system, handles)) is not None:
            now = clock.monotonic()
            if last is None or level is not last.level or now - last.at >= HEARTBEAT_S:
                last = PressureEvent(now, level)
                yield last
            await clock.sleep(POLL_S)


@contextmanager
def _notifications(system: WindowsSystem) -> Iterator[tuple[int | None, int | None]]:
    low = system.open_memory_notification("low")
    high = system.open_memory_notification("high")
    try:
        yield low, high
    finally:
        for handle in (low, high):
            if handle is not None:
                system.close(handle)


def _level(system: WindowsSystem, handles: tuple[int | None, int | None]) -> PressureLevel | None:
    low, high = (None if handle is None else system.is_signaled(handle) for handle in handles)
    if low is None or high is None:
        return None
    if low:
        return PressureLevel.CRITICAL
    return PressureLevel.NORMAL if high else PressureLevel.CONSTRAINED
