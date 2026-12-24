import mmap
import sys
import time
from contextlib import aclosing
from itertools import pairwise

import psutil
import pytest
from conformance.platform import PlatformConformance
from platforms.linux.recorded import GIB, MOUNT_V2, STALLS, Machine

from engine_app.contracts.memory import HOST, MIB, UNIFIED
from engine_app.contracts.platform import Platform
from engine_app.platforms.common.system_clock import SystemClock
from engine_app.platforms.linux.adapter import LinuxPlatform
from engine_app.platforms.linux.files import KernelFiles
from engine_app.platforms.linux.plugin import PLUGIN, check_support, create
from engine_app.platforms.linux.pressure import find_source, stall_events

linux_only = pytest.mark.skipif(sys.platform != "linux", reason="needs Linux")


def test_support() -> None:
    assert check_support("linux").ok
    for other in ("darwin", "win32"):
        assert check_support(other).reason == "needs Linux"


@pytest.mark.skipif(sys.platform == "linux", reason="for the other systems")
def test_probe_elsewhere_explains_itself() -> None:
    assert not PLUGIN.probe().ok and PLUGIN.probe().reason == "needs Linux"


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX only")
class TestRecorded(PlatformConformance):
    """The adapter on recorded files, so most of it is checked without Linux."""

    @pytest.fixture(params=["native", "estimated"])
    def platform(self, request: pytest.FixtureRequest, machine: Machine) -> Platform:
        machine.join("0::/\n", MOUNT_V2)
        machine.group_v2("/sys/fs/cgroup", 4 * GIB, used=1 * GIB)
        if request.param == "native":
            machine.write("/sys/fs/cgroup/memory.pressure", STALLS)
        return LinuxPlatform(files=machine.files)


@linux_only
class TestNative(PlatformConformance):
    @pytest.fixture(params=[False, True], ids=["unified", "host"])
    def platform(self, request: pytest.FixtureRequest) -> Platform:
        return LinuxPlatform(separate_gpu=request.param)


@linux_only
class TestReadings:
    def test_plugin_works_here(self) -> None:
        assert PLUGIN.probe().ok
        platform = PLUGIN.create()
        assert platform.pools()[0].id == UNIFIED
        assert platform.read_memory().process_bytes and platform.read_memory().available
        assert create(separate_gpu=True).pools()[0].id == HOST

    def test_figures_agree_with_psutil(self) -> None:
        platform, machine = LinuxPlatform(), psutil.virtual_memory()
        assert platform.pools()[0].total <= machine.total
        process = platform.read_memory().process_bytes
        assert process is not None
        # Shared libraries count in part, so it is a little below the resident set.
        resident = psutil.Process().memory_info().rss
        assert 0.5 * resident < process <= 1.1 * resident

    def test_footprint_grows_with_touched_memory(self) -> None:
        platform = LinuxPlatform()
        before = platform.read_memory().process_bytes
        block = bytearray(b"\x01") * (100 * MIB)
        after = platform.read_memory().process_bytes
        assert before is not None and after is not None
        assert 90 * MIB <= after - before <= 130 * MIB
        assert len(block) == 100 * MIB

    def test_usual_reading_is_cheap_with_much_memory(self) -> None:
        """The slow file takes about 6 ms per GiB. The others do not depend on the size."""
        platform = LinuxPlatform()
        with mmap.mmap(-1, 512 * MIB) as block:
            for offset in range(0, len(block), mmap.PAGESIZE):
                block[offset] = 1
            platform.read_memory()
            times = []
            for _ in range(20):
                began = time.perf_counter()
                platform.read_memory()
                times.append(time.perf_counter() - began)
        assert sorted(times)[10] < 0.002

    async def test_beats_at_least_every_second(self) -> None:
        files = KernelFiles()
        source = find_source(files)
        if source is None:
            pytest.skip("this kernel does not report pressure stalls")
        async with aclosing(stall_events(files, source, SystemClock())) as events:
            seen = []
            for _ in range(4):
                event = await anext(events)
                seen.append(time.monotonic())
                assert 0 <= seen[-1] - event.at < 1
        assert all(b - a < 1 for a, b in pairwise(seen))
