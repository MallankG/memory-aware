"""Pressure events from recorded files and a clock the test moves. Runs on every system."""

import asyncio
from contextlib import aclosing

import pytest
from platforms.linux.recorded import MOUNT_V1, MOUNT_V2, STALLS, Machine

from engine_app.contracts.enums import PressureLevel
from engine_app.contracts.platform import PressureEvent
from engine_app.platforms.fake.clock import FakeClock
from engine_app.platforms.linux.adapter import LinuxPlatform
from engine_app.platforms.linux.pressure import (
    INTERVAL_S,
    SYSTEM_FILE,
    Stalls,
    find_source,
    level_of,
    parse_stalls,
    stall_events,
)

NORMAL, CONSTRAINED, CRITICAL = (
    PressureLevel.NORMAL,
    PressureLevel.CONSTRAINED,
    PressureLevel.CRITICAL,
)
OWN_FILE = "/sys/fs/cgroup/app/memory.pressure"


def stalls(some: float, full: float) -> str:
    """Counters after this many seconds of waiting."""
    return (
        f"some avg10=0.00 avg60=0.00 avg300=0.00 total={round(some * 1e6)}\n"
        f"full avg10=0.00 avg60=0.00 avg300=0.00 total={round(full * 1e6)}\n"
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (STALLS, Stalls(73468, 72428)),
        (stalls(0, 0), Stalls(0, 0)),
        (None, None),
        ("", None),
        (STALLS.splitlines()[0], None),
        (STALLS.replace("total=", "sum="), None),
        (STALLS.replace("72428", "-1"), None),
    ],
)
def test_parsing(text: str | None, expected: Stalls | None) -> None:
    assert parse_stalls(text) == expected


@pytest.mark.parametrize(
    ("some", "full", "full_before", "level"),
    [
        (0, 0, 0, NORMAL),
        (0.09, 0.09, 1, NORMAL),
        (0.10, 0, 0, CONSTRAINED),
        (0.9, 0.29, 1, CONSTRAINED),
        (0.9, 0.9, 0.29, CONSTRAINED),
        (0.30, 0.30, 0.30, CRITICAL),
        (1, 1, 1, CRITICAL),
    ],
)
def test_levels(some: float, full: float, full_before: float, level: PressureLevel) -> None:
    assert level_of(some, full, full_before) is level


class TestSource:
    def test_own_group_comes_first(self, machine: Machine) -> None:
        machine.join("0::/app\n", MOUNT_V2)
        machine.write(OWN_FILE, STALLS)
        machine.write(SYSTEM_FILE, STALLS)
        assert find_source(machine.files) == OWN_FILE

    def test_version_1_memory_groups_with_version_2_pressure(self, machine: Machine) -> None:
        machine.join("4:memory:/app\n0::/app\n", MOUNT_V1)
        own = "/sys/fs/cgroup/unified/app/memory.pressure"
        machine.write(own, STALLS)
        assert find_source(machine.files) == own

    @pytest.mark.parametrize("own", [None, ""], ids=["missing", "switched off"])
    def test_system_is_the_fallback(self, machine: Machine, own: str | None) -> None:
        machine.join("0::/app\n", MOUNT_V2)
        if own is not None:
            machine.write(OWN_FILE, own)
        machine.write(SYSTEM_FILE, STALLS)
        assert find_source(machine.files) == SYSTEM_FILE

    async def test_without_any_source_the_platform_is_estimated(self, machine: Machine) -> None:
        platform = LinuxPlatform(files=machine.files, clock=FakeClock())
        assert platform.pressure_source == "estimated"
        assert [event async for event in platform.pressure_events()] == []


class TestEvents:
    async def replay(
        self, machine: Machine, *steps: str | None, interval: float = INTERVAL_S
    ) -> list[PressureEvent]:
        """Events while the file changes once per interval. None removes the file."""
        machine.write(SYSTEM_FILE, stalls(5, 5))
        clock, found = FakeClock(start=0), []

        async def read() -> None:
            async with aclosing(stall_events(machine.files, SYSTEM_FILE, clock)) as events:
                async for event in events:
                    found.append(event)

        task = asyncio.create_task(read())
        await asyncio.sleep(0)  # It reads the starting counters.
        for step in steps:
            if step is None:
                machine.remove(SYSTEM_FILE)
            else:
                machine.write(SYSTEM_FILE, step)
            await clock.advance(interval)
        if None in steps:
            async with asyncio.timeout(5):
                await task
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        return found

    async def test_healthy_source_beats_every_interval(self, machine: Machine) -> None:
        events = await self.replay(machine, *[stalls(5, 5)] * 4)
        assert events == [PressureEvent(at, NORMAL) for at in (0, 0.5, 1.0, 1.5)]
        assert INTERVAL_S <= 1

    async def test_levels_follow_the_stalls_and_clear_in_one_interval(
        self, machine: Machine
    ) -> None:
        events = await self.replay(
            machine,
            stalls(5.1, 5),
            stalls(5.5, 5.4),
            stalls(5.9, 5.8),
            stalls(5.9, 5.8),
        )
        levels = [event.level for event in events]
        assert levels == [CONSTRAINED, CONSTRAINED, CRITICAL, NORMAL]

    async def test_critical_event_is_dated_before_its_evidence(self, machine: Machine) -> None:
        """So stalls from before a cancellation never justify the next one."""
        events = await self.replay(machine, stalls(5.5, 5.5), stalls(6, 6))
        assert events[-1] == PressureEvent(0.5, CRITICAL)

    async def test_late_reading_is_spread_over_the_real_time(self, machine: Machine) -> None:
        machine.write(SYSTEM_FILE, stalls(5, 5))

        class LateClock(FakeClock):
            async def sleep(self, seconds: float) -> None:
                self._now += 10
                machine.write(SYSTEM_FILE, stalls(5.6, 5.6))

        events = stall_events(machine.files, SYSTEM_FILE, LateClock())
        assert (await anext(events)).level is NORMAL
        await events.aclose()

    async def test_prs_05_events_end_when_the_source_stops(self, machine: Machine) -> None:
        events = await self.replay(machine, stalls(5, 5), None)
        assert [event.level for event in events] == [NORMAL]

    async def test_source_that_is_gone_at_the_start(self, machine: Machine) -> None:
        events = stall_events(machine.files, SYSTEM_FILE, FakeClock())
        assert [event async for event in events] == []
