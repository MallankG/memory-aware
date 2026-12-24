"""Runs inside a memory-limited container. Started by test_linux_container.py.

The name keeps pytest from collecting it on a host, where these checks would mean nothing.
"""

import os
from pathlib import Path

import pytest
from conformance.platform import PlatformConformance

from engine_app.contracts.memory import MIB, UNIFIED
from engine_app.contracts.platform import Platform
from engine_app.platforms.linux.adapter import LinuxPlatform
from engine_app.platforms.linux.cgroups import memory_groups
from engine_app.platforms.linux.files import KernelFiles
from engine_app.platforms.linux.plugin import PLUGIN

LIMIT = int(os.environ["ENGINE_TEST_LIMIT"])
CACHED = 512 * MIB


class TestInContainer(PlatformConformance):
    @pytest.fixture
    def platform(self) -> Platform:
        return PLUGIN.create()


def test_plt_03_the_pool_is_the_container() -> None:
    physical = KernelFiles().table("/proc/meminfo")["MemTotal"]
    assert physical > LIMIT, "this machine is too small to show the difference"
    (pool,) = PLUGIN.create().pools()
    assert pool.total == LIMIT
    assert pool.total * 50 // 100 == LIMIT // 2, "the automatic budget in PRD section 7"


def used_in_group() -> int:
    files = KernelFiles()
    groups = memory_groups(files)
    assert groups is not None
    name = "memory.usage_in_bytes" if groups.version == 1 else "memory.current"
    # The innermost group is the container's. With the host's namespace, the outermost visible
    # one is the root of the machine, which reports no usage.
    used = files.number(f"{groups.folders[0]}/{name}")
    assert used is not None
    return used


def test_reading_a_large_file_does_not_look_like_a_shortage() -> None:
    platform = LinuxPlatform()
    before, used_before = platform.read_memory().available[UNIFIED], used_in_group()
    path = Path("/cache/model")
    try:
        with path.open("wb") as file:
            for _ in range(CACHED // MIB):
                file.write(os.urandom(MIB))
            file.flush()
            os.fsync(file.fileno())
        for _ in range(2):  # A second read makes the kernel treat the pages as active.
            with path.open("rb") as file:
                while file.read(MIB):
                    pass
        after, used_after = platform.read_memory().available[UNIFIED], used_in_group()
    finally:
        path.unlink(missing_ok=True)
    assert used_after - used_before > CACHED * 8 // 10, "the cache was not charged here"
    assert before - after < CACHED * 2 // 10


def test_own_memory_lowers_what_is_available() -> None:
    platform = LinuxPlatform()
    before = platform.read_memory().available[UNIFIED]
    block = bytearray(b"\x01") * (1024 * MIB)
    after = platform.read_memory().available[UNIFIED]
    assert before - after >= 900 * MIB
    assert len(block) == 1024 * MIB
