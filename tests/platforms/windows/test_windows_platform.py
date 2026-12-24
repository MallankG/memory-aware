import asyncio
import ctypes
import itertools
import mmap
import sys
from pathlib import Path

import psutil
import pytest
from conformance.platform import PlatformConformance
from platforms.windows.standin import GIB, StandInWindows

from engine_app.contracts.enums import PressureLevel
from engine_app.contracts.memory import HOST, MIB, UNIFIED, PoolCapacity
from engine_app.contracts.platform import Platform
from engine_app.platforms.fake.clock import FakeClock
from engine_app.platforms.windows import system as layouts
from engine_app.platforms.windows.adapter import WindowsPlatform
from engine_app.platforms.windows.plugin import PLUGIN, check_support
from engine_app.platforms.windows.pressure import memory_events
from engine_app.platforms.windows.system import MemoryStatus, WindowsSystem

windows_only = pytest.mark.skipif(sys.platform != "win32", reason="needs Windows")


@pytest.fixture
def windows() -> StandInWindows:
    return StandInWindows()


# Memory


@pytest.mark.parametrize(
    ("physical", "commit", "expected"),
    [(6, 9, 6), (6, 2, 2), (99, 99, 16)],
    ids=["physical-is-lower", "commit-is-lower", "never-above-the-total"],
)
def test_available_is_the_lower_figure(
    windows: StandInWindows, physical: int, commit: int, expected: int
) -> None:
    windows.status = MemoryStatus(16 * GIB, physical * GIB, 20 * GIB, commit * GIB)
    reading = WindowsPlatform(system=windows).read_memory()
    assert reading.available == {UNIFIED: expected * GIB}
    assert reading.process_bytes == 300 * MIB


def test_no_free_commit_is_zero_and_not_missing(windows: StandInWindows) -> None:
    windows.status = MemoryStatus(16 * GIB, 6 * GIB, 20 * GIB, 0)
    assert WindowsPlatform(system=windows).read_memory().available == {UNIFIED: 0}


def test_total_respects_a_lower_commit_limit(windows: StandInWindows) -> None:
    windows.status = MemoryStatus(16 * GIB, 6 * GIB, 4 * GIB, 3 * GIB)
    assert WindowsPlatform(system=windows).pools()[0].total == 4 * GIB


def test_failed_readings_are_absent_not_zero(windows: StandInWindows) -> None:
    platform = WindowsPlatform(system=windows)
    windows.status = windows.private = None
    reading = platform.read_memory()
    assert reading.process_bytes is None and reading.available == {}


def test_unknown_memory_size_is_an_error(windows: StandInWindows) -> None:
    windows.status = None
    with pytest.raises(OSError, match="physical memory"):
        WindowsPlatform(system=windows)


def test_pool_beside_a_separate_gpu(windows: StandInWindows) -> None:
    alone = WindowsPlatform(separate_gpu=False, system=windows)
    beside = WindowsPlatform(separate_gpu=True, system=windows)
    assert alone.pools() == (PoolCapacity(UNIFIED, "unified", 16 * GIB),)
    assert beside.pools() == (PoolCapacity(HOST, "host", 16 * GIB),)
    assert set(beside.read_memory().available) == {HOST}


# Pressure


async def test_levels_and_heartbeat(windows: StandInWindows) -> None:
    clock, seen = FakeClock(start=0), list[tuple[float, PressureLevel]]()

    async def read() -> None:
        async for event in memory_events(windows, clock):
            seen.append((event.at, event.level))

    reader = asyncio.create_task(read())
    await clock.advance(1.0)
    windows.high = False
    await clock.advance(0.25)
    windows.low = True
    await clock.advance(0.25)
    windows.high = True  # Contradictory, so the worse one counts.
    await clock.advance(0.5)
    windows.low = False
    await clock.advance(0.25)
    normal, constrained, critical = (
        PressureLevel.NORMAL,
        PressureLevel.CONSTRAINED,
        PressureLevel.CRITICAL,
    )
    assert seen == [
        (0.0, normal),
        (0.5, normal),
        (1.0, normal),
        (1.25, constrained),
        (1.5, critical),
        (2.0, critical),
        (2.25, normal),
    ]
    windows.low = None  # The source fails.
    await clock.advance(0.25)
    await asyncio.wait_for(reader, 5)
    assert not windows.open_handles


async def test_canceled_reader_closes_the_handles(windows: StandInWindows) -> None:
    async def read() -> None:
        async for _ in memory_events(windows, FakeClock()):
            pass

    reader = asyncio.create_task(read())
    await asyncio.sleep(0.01)
    assert windows.open_handles
    reader.cancel()
    with pytest.raises(asyncio.CancelledError):
        await reader
    assert not windows.open_handles


@pytest.mark.parametrize("missing", ["object", "low", "high"])
async def test_missing_signal_means_estimated(windows: StandInWindows, missing: str) -> None:
    if missing == "object":
        windows.can_notify = False
    else:
        setattr(windows, missing, None)
    platform = WindowsPlatform(system=windows)
    assert platform.pressure_source == "estimated"
    assert [event async for event in platform.pressure_events()] == []
    assert not windows.open_handles


# Plugin


@pytest.mark.parametrize(
    ("system", "machine", "version", "bits", "reason"),
    [
        ("win32", "AMD64", "10.0.22000", 64, ""),
        ("win32", "AMD64", "10.0.26100", 64, ""),
        ("win32", "AMD64", "10.0.19045", 64, "Windows 11"),
        ("win32", "AMD64", "", 64, "unknown"),
        ("win32", "ARM64", "10.0.26100", 64, "processor"),
        ("win32", "AMD64", "10.0.26100", 32, "64-bit Python"),
        ("linux", "x86_64", "", 64, "needs Windows"),
        ("darwin", "arm64", "", 64, "needs Windows"),
    ],
)
def test_support(system: str, machine: str, version: str, bits: int, reason: str) -> None:
    found = check_support(system, machine, version, bits)
    assert found.ok == (reason == "")
    assert reason in found.reason


@pytest.mark.skipif(sys.platform == "win32", reason="for the other systems")
def test_elsewhere_it_explains_itself() -> None:
    assert not PLUGIN.probe().ok and PLUGIN.probe().reason == "needs Windows"
    with pytest.raises(OSError, match="needs Windows"):
        PLUGIN.create()


def test_layouts_match_the_headers() -> None:
    assert ctypes.sizeof(layouts.MemoryStatusEx) == 64
    assert ctypes.sizeof(layouts.ProcessMemoryCountersEx) == 80
    assert layouts.ProcessMemoryCountersEx.private_usage.offset == 72
    assert ctypes.sizeof(layouts.SecurityAttributes) == 24
    assert ctypes.sizeof(layouts.AccessList) == ctypes.sizeof(layouts.AccessEntryHead) == 8
    assert ctypes.sizeof(layouts.ProcessBasicInformation) == 48


# Shared suite


@pytest.mark.skipif(sys.platform == "win32", reason="the real system is tested there")
class TestSimulated(PlatformConformance):
    """The adapter with a stand-in for Windows, so its logic is checked on every system."""

    @pytest.fixture(params=["native", "estimated"])
    def platform(self, request: pytest.FixtureRequest, tmp_path: Path) -> Platform:
        windows = StandInWindows()
        windows.can_notify = request.param == "native"
        return WindowsPlatform(system=windows)


@windows_only
class TestNative(PlatformConformance):
    @pytest.fixture
    def platform(self) -> Platform:
        platform = WindowsPlatform()
        assert platform.pressure_source == "native"
        return platform


@windows_only
class TestBesideGpu(PlatformConformance):
    @pytest.fixture
    def platform(self) -> Platform:
        return WindowsPlatform(separate_gpu=True)


@windows_only
class TestReadings:
    def test_plugin_works_here(self) -> None:
        found = PLUGIN.probe()
        assert found.ok, found.reason
        platform = PLUGIN.create()
        assert platform.read_memory().process_bytes
        gpus = WindowsSystem().nvidia_gpu_count()
        assert platform.pools()[0].id == (HOST if gpus else UNIFIED)

    def test_figures_agree_with_psutil(self) -> None:
        """A wrong layout would give numbers that are far off."""
        system, other = WindowsSystem(), psutil.virtual_memory()
        status = system.memory_status()
        assert status is not None
        assert status.total_physical == other.total
        assert status.available_physical == pytest.approx(other.available, abs=512 * MIB)
        assert 0 < status.available_commit < status.commit_limit
        if sys.platform == "win32":  # Only there does the type have this field.
            private = psutil.Process().memory_info().private
            assert system.private_bytes() == pytest.approx(private, rel=0.2)

    def test_untouched_memory_counts_against_commit(self) -> None:
        """Windows promises it at once, so it is gone for others before anyone uses it."""
        system, size = WindowsSystem(), 1024 * MIB
        before = system.memory_status()
        with mmap.mmap(-1, size):
            during = system.memory_status()
        assert before is not None and during is not None
        assert before.available_commit - during.available_commit > size // 2

    def test_private_bytes_grow_with_memory(self) -> None:
        platform = WindowsPlatform()
        before = platform.read_memory().process_bytes
        block = bytearray(b"\x01") * (100 * MIB)
        after = platform.read_memory().process_bytes
        assert before is not None and after is not None
        assert 90 * MIB <= after - before <= 130 * MIB
        assert len(block) == 100 * MIB

    async def test_events_keep_coming(self) -> None:
        platform, times = WindowsPlatform(), list[float]()
        async with asyncio.timeout(10):
            async for event in platform.pressure_events():
                assert event.level in PressureLevel
                times.append(event.at)
                if len(times) == 5:
                    break
        assert all(b - a <= 1 for a, b in itertools.pairwise(times))
