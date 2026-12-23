from pathlib import Path

import pytest
from conformance.platform import PlatformConformance

from engine_app.contracts.enums import PressureLevel
from engine_app.contracts.platform import Platform
from engine_app.platforms.fake.clock import FakeClock
from engine_app.platforms.fake.platform import FakePlatform


class TestNative(PlatformConformance):
    @pytest.fixture
    def platform(self, tmp_path: Path) -> Platform:
        return FakePlatform(tmp_path / "root")


class TestEstimated(PlatformConformance):
    @pytest.fixture
    def platform(self, tmp_path: Path) -> Platform:
        return FakePlatform(tmp_path / "root", pressure_source="estimated")


async def test_sensor_loss_ends_the_events(tmp_path: Path) -> None:
    platform = FakePlatform(tmp_path)
    platform.send_pressure(PressureLevel.CRITICAL)
    platform.stop_sensor()
    levels = [event.level async for event in platform.pressure_events()]
    assert levels == [PressureLevel.NORMAL, PressureLevel.CRITICAL]


async def test_clock_wakes_sleepers_in_order() -> None:
    import asyncio

    clock, log = FakeClock(0), list[tuple[str, float]]()

    async def sleeper(name: str, *delays: float) -> None:
        for delay in delays:
            await clock.sleep(delay)
            log.append((name, clock.monotonic()))

    tasks = [asyncio.create_task(sleeper("a", 1, 1)), asyncio.create_task(sleeper("b", 1.5))]
    await clock.advance(1.75)
    assert log == [("a", 1), ("b", 1.5)]
    await clock.advance(1)
    assert log[-1] == ("a", 2) and clock.monotonic() == 2.75
    for task in tasks:
        await task
