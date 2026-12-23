import ctypes
import mmap
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import psutil
import pytest
from conformance.platform import PlatformConformance

from engine_app.contracts.memory import MIB, UNIFIED
from engine_app.contracts.platform import Platform
from engine_app.platforms.macos.adapter import MacPlatform
from engine_app.platforms.macos.plugin import PLUGIN, check_support
from engine_app.platforms.macos.system import (
    VM_INFO64_COUNT,
    MacSystem,
    RusageInfoV0,
    VmStatistics64,
)

mac_only = pytest.mark.skipif(sys.platform != "darwin", reason="needs macOS")


class Function:
    """Accepts argtypes and restype like a real ctypes function."""

    def __init__(self, call: Callable[..., int]) -> None:
        self.call = call

    def __call__(self, *args: Any) -> int:
        return self.call(*args)


class FakeLibrary:
    def __init__(self) -> None:
        self.result = 0
        self.count = VM_INFO64_COUNT
        self.footprint = 300 * MIB
        self.pages = {
            "free_count": 1000,
            "speculative_count": 100,
            "external_page_count": 500,
            "purgeable_count": 50,
            "internal_page_count": 9999,
        }
        self.sysctls = {b"hw.memsize": 16 * 1024 * MIB}
        self.proc_pid_rusage = Function(self._rusage)
        self.mach_host_self = Function(lambda: 7)
        self.host_statistics64 = Function(self._statistics)
        self.sysctlbyname = Function(self._sysctl)

    def _rusage(self, pid: int, flavor: int, info: Any) -> int:
        info._obj.phys_footprint = self.footprint
        return self.result

    def _statistics(self, host: int, flavor: int, stats: Any, count: Any) -> int:
        assert (host, flavor, count._obj.value) == (7, 4, 38)
        for name, value in self.pages.items():
            setattr(stats._obj, name, value)
        count._obj.value = self.count
        return self.result

    def _sysctl(self, name: bytes, value: Any, size: Any, new: None, new_size: int) -> int:
        if name not in self.sysctls:
            return -1
        value._obj.value = self.sysctls[name]
        return 0


@pytest.fixture
def library() -> FakeLibrary:
    return FakeLibrary()


def test_layouts_match_the_headers() -> None:
    assert ctypes.sizeof(RusageInfoV0) == 96
    assert RusageInfoV0.phys_footprint.offset == 72
    assert VM_INFO64_COUNT == 38  # HOST_VM_INFO64_REV1_COUNT
    assert VmStatistics64.purgeable_count.offset == 88
    assert VmStatistics64.external_page_count.offset == 136


def test_reading(library: FakeLibrary) -> None:
    reading = MacPlatform(system=MacSystem(library)).read_memory()
    assert reading.process_bytes == 300 * MIB
    assert reading.available == {UNIFIED: 1450 * mmap.PAGESIZE}


def test_available_never_exceeds_the_pool(library: FakeLibrary) -> None:
    library.pages["free_count"] = 2**32 - 1
    platform = MacPlatform(system=MacSystem(library))
    assert platform.read_memory().available == {UNIFIED: platform.pools()[0].total}


def test_failed_readings_are_absent_not_zero(library: FakeLibrary) -> None:
    platform = MacPlatform(system=MacSystem(library))
    library.result = 5
    reading = platform.read_memory()
    assert reading.process_bytes is None and reading.available == {}
    library.result, library.count, library.footprint = 0, 24, 0
    reading = platform.read_memory()
    assert reading.process_bytes is None and reading.available == {}


def test_unknown_memory_size_is_an_error(library: FakeLibrary) -> None:
    library.sysctls.clear()
    with pytest.raises(OSError, match="physical memory"):
        MacPlatform(system=MacSystem(library))


def test_rosetta_flag(library: FakeLibrary) -> None:
    assert not MacSystem(library).is_translated(), "the name is missing"
    for value in (0, 1):
        library.sysctls[b"sysctl.proc_translated"] = value
        assert MacSystem(library).is_translated() == bool(value)


@pytest.mark.parametrize(
    ("system", "machine", "version", "translated", "reason"),
    [
        ("darwin", "arm64", "15.0", False, ""),
        ("darwin", "arm64", "26.1.2", False, ""),
        ("darwin", "arm64", "14.7", False, "macOS 15"),
        ("darwin", "arm64", "", False, "unknown"),
        ("darwin", "x86_64", "15.0", False, "Apple silicon"),
        ("darwin", "x86_64", "15.0", True, "Rosetta"),
        ("linux", "arm64", "", False, "needs macOS"),
        ("win32", "AMD64", "", False, "needs macOS"),
    ],
)
def test_support(system: str, machine: str, version: str, translated: bool, reason: str) -> None:
    found = check_support(system, machine, version, translated)
    assert found.ok == (reason == "")
    assert reason in found.reason


@pytest.mark.skipif(sys.platform == "darwin", reason="for the other systems")
def test_probe_elsewhere_explains_itself() -> None:
    assert not PLUGIN.probe().ok and PLUGIN.probe().reason == "needs macOS"


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX only")
class TestSimulated(PlatformConformance):
    """The adapter with a stand-in system library, so most of it is checked without a Mac."""

    @pytest.fixture(params=["native", "estimated"])
    def platform(self, request: pytest.FixtureRequest, tmp_path: Path) -> Platform:
        helper = None
        if request.param == "native":
            helper = tmp_path / "helper"
            helper.write_text("#!/bin/sh\necho normal\nexec cat\n")
            helper.chmod(0o755)
        return MacPlatform(helper, MacSystem(FakeLibrary()))


@mac_only
class TestNative(PlatformConformance):
    @pytest.fixture
    def platform(self, native_helper: Path) -> Platform:
        return MacPlatform(native_helper)


@mac_only
class TestEstimated(PlatformConformance):
    @pytest.fixture
    def platform(self) -> Platform:
        return MacPlatform()


@mac_only
class TestReadings:
    def test_plugin_works_here(self) -> None:
        found = PLUGIN.probe()
        assert found.ok, found.reason
        assert PLUGIN.create().read_memory().process_bytes

    def test_footprint_grows_with_touched_memory(self) -> None:
        platform = MacPlatform()
        before = platform.read_memory().process_bytes
        block = bytearray(b"\x01") * (100 * MIB)
        after = platform.read_memory().process_bytes
        assert before is not None and after is not None
        assert 90 * MIB <= after - before <= 130 * MIB
        assert len(block) == 100 * MIB

    def test_figures_agree_with_psutil(self) -> None:
        """A wrong layout would give numbers that are far off."""
        system, other = MacSystem(), psutil.virtual_memory()
        assert system.total() == other.total
        usage, stats = system.usage(), system.vm_statistics()
        assert usage is not None and stats is not None
        assert usage.resident_size == pytest.approx(psutil.Process().memory_info().rss, rel=0.2)
        if sys.platform == "darwin":  # Only there does the type have this field.
            assert other.wired / stats.wire_count == pytest.approx(mmap.PAGESIZE, rel=0.2)
        available = system.available()
        assert available is not None and 0 < available < other.total
