"""Limits, available memory and process memory, from recorded files. Runs on every system."""

import pytest
from platforms.linux.recorded import (
    GIB,
    MACHINE_AVAILABLE,
    MEMBER_V1,
    MOUNT_V1,
    MOUNT_V2,
    PHYSICAL,
    Machine,
    stat_v1,
    stat_v2,
)

from engine_app.contracts.memory import HOST, KIB, MIB, UNIFIED, PoolCapacity
from engine_app.platforms.fake.clock import FakeClock
from engine_app.platforms.linux.adapter import LinuxPlatform
from engine_app.platforms.linux.system import LinuxMemory, ProcessMemory

V1 = "/sys/fs/cgroup/memory"
V2 = "/sys/fs/cgroup"


def total(machine: Machine) -> int:
    return LinuxMemory(machine.files).total


def available(machine: Machine) -> int | None:
    return LinuxMemory(machine.files).available()


def container_v2(machine: Machine, limit: str | int, used: int = 0, stat: str = "") -> None:
    """What a container with its own namespace sees: its group is the top."""
    machine.join("0::/\n", MOUNT_V2)
    machine.group_v2(V2, limit, used, stat)


class TestLimit:
    def test_machine_without_control_groups(self, machine: Machine) -> None:
        assert total(machine) == PHYSICAL
        assert available(machine) == MACHINE_AVAILABLE

    def test_plt_03_container_on_version_2(self, machine: Machine) -> None:
        container_v2(machine, 4 * GIB)
        assert total(machine) == 4 * GIB

    def test_plt_03_version_2_container_that_sees_the_groups_of_the_host(
        self, machine: Machine
    ) -> None:
        machine.join("0::/system.slice/docker-3f2a.scope\n", MOUNT_V2)
        machine.write(f"{V2}/memory.stat", stat_v2())  # The top group has no limit or usage.
        machine.group_v2(f"{V2}/system.slice")
        machine.group_v2(f"{V2}/system.slice/docker-3f2a.scope", 4 * GIB, used=1 * GIB)
        assert total(machine) == 4 * GIB
        assert available(machine) == 3 * GIB

    def test_plt_03_container_on_version_1(self, machine: Machine) -> None:
        """Without a namespace, the mount shows the container's group only."""
        path = "/docker/3f2a"
        mount = f"45 41 0:33 {path} {V1} ro,nosuid master:20 - cgroup cgroup rw,memory\n"
        machine.join(f"4:memory:{path}\n", mount)
        machine.group_v1(V1, 4 * GIB)
        assert total(machine) == 4 * GIB

    @pytest.mark.parametrize(
        ("parent", "child", "expected"),
        [
            (2 * GIB, 4 * GIB, 2 * GIB),
            (4 * GIB, 2 * GIB, 2 * GIB),
            (3 * GIB, "max\n", 3 * GIB),
            ("max\n", "max\n", PHYSICAL),
            (64 * GIB, "max\n", PHYSICAL),
        ],
    )
    def test_lowest_limit_of_nested_groups_counts(
        self, machine: Machine, parent: str | int, child: str | int, expected: int
    ) -> None:
        machine.join("0::/user.slice/app.scope\n", MOUNT_V2)
        machine.group_v2(f"{V2}/user.slice", parent)
        machine.group_v2(f"{V2}/user.slice/app.scope", child)
        assert total(machine) == expected

    def test_nested_groups_on_version_1(self, machine: Machine) -> None:
        machine.join(MEMBER_V1, MOUNT_V1)
        machine.group_v1(V1)
        machine.group_v1(f"{V1}/app", 3 * GIB)
        machine.group_v1(f"{V1}/app/worker")
        assert total(machine) == 3 * GIB

    def test_version_1_reports_limits_above_the_visible_groups(self, machine: Machine) -> None:
        machine.join("4:memory:/\n", MOUNT_V1)
        machine.group_v1(V1, 8 * GIB, stat=stat_v1(hierarchical=5 * GIB))
        assert total(machine) == 5 * GIB

    def test_the_slowdown_mark_is_a_limit(self, machine: Machine) -> None:
        container_v2(machine, 4 * GIB)
        machine.write(f"{V2}/memory.high", 3 * GIB)
        assert total(machine) == 3 * GIB

    @pytest.mark.parametrize("group", ["/../other", "/not/below/the/mount"])
    def test_group_outside_the_visible_tree_uses_what_is_mounted(
        self, machine: Machine, group: str
    ) -> None:
        mount = MOUNT_V2.replace(" / /sys", " /box /sys")
        machine.join(f"0::{group}\n", mount)
        machine.group_v2(V2, 4 * GIB)
        assert total(machine) == 4 * GIB

    def test_folder_names_with_spaces_and_colons(self, machine: Machine) -> None:
        mount = MOUNT_V2.replace("/sys/fs/cgroup", "/mnt/my\\040groups")
        machine.join("0::/a/b\n", mount)
        machine.group_v2("/mnt/my groups/a/b", 4 * GIB)
        assert total(machine) == 4 * GIB
        machine.join("0::/app:web\n", MOUNT_V2)
        assert total(machine) == PHYSICAL, "the whole rest of the line is the name"

    def test_the_mount_that_shows_most_groups_is_used(self, machine: Machine) -> None:
        inner = MOUNT_V2.replace(" / /sys/fs/cgroup", " /a/b /inner")
        machine.join("0::/a/b\n", inner + MOUNT_V2)
        machine.group_v2("/inner", 4 * GIB)
        machine.group_v2(f"{V2}/a", 2 * GIB)
        machine.group_v2(f"{V2}/a/b", 4 * GIB)
        assert total(machine) == 2 * GIB

    @pytest.mark.parametrize("limit", ["", "0\n", "-1\n", "nonsense\n", "max\n"])
    def test_values_that_are_no_limit(self, machine: Machine, limit: str) -> None:
        container_v2(machine, limit)
        assert total(machine) == PHYSICAL

    @pytest.mark.parametrize("line", ["", "\n", "4:memory\n", "nonsense\n", "4:memory:/x\n"])
    def test_group_files_that_do_not_help(self, machine: Machine, line: str) -> None:
        machine.join(line, "nonsense\n" + MOUNT_V2.replace(" - cgroup2 ", " cgroup2 "))
        assert total(machine) == PHYSICAL
        assert available(machine) == MACHINE_AVAILABLE

    def test_unknown_memory_size_is_an_error(self, machine: Machine) -> None:
        machine.write("/proc/meminfo", "MemFree: 5 kB\n")
        with pytest.raises(OSError, match="physical memory"):
            LinuxMemory(machine.files)


class TestAvailable:
    def test_limit_less_usage(self, machine: Machine) -> None:
        container_v2(machine, 4 * GIB, used=1 * GIB)
        assert available(machine) == 3 * GIB

    def test_machine_can_have_less_than_the_container(self, machine: Machine) -> None:
        container_v2(machine, 4 * GIB, used=1 * GIB)
        machine.write("/proc/meminfo", "MemTotal: 16473144 kB\nMemAvailable: 1048576 kB\n")
        assert available(machine) == 1 * GIB

    def test_neighbors_in_a_parent_group_count(self, machine: Machine) -> None:
        machine.join("0::/pod/app\n", MOUNT_V2)
        machine.group_v2(f"{V2}/pod", 6 * GIB, used=5 * GIB)
        machine.group_v2(f"{V2}/pod/app", 4 * GIB, used=1 * GIB)
        assert total(machine) == 4 * GIB
        assert available(machine) == 1 * GIB

    def test_cached_model_file_does_not_count_as_used(self, machine: Machine) -> None:
        """Whether read once or, after a checksum, twice."""
        container_v2(machine, 8 * GIB, 7 * GIB, stat_v2(active=2 * GIB, inactive=2 * GIB))
        assert available(machine) == 5 * GIB

    def test_mapped_model_file_counts_as_used(self, machine: Machine) -> None:
        stat = stat_v2(active=3 * GIB, inactive=2 * GIB, mapped=4 * GIB)
        container_v2(machine, 8 * GIB, 6 * GIB, stat)
        assert available(machine) == 3 * GIB

    def test_version_1_uses_the_totals(self, machine: Machine) -> None:
        machine.join(MEMBER_V1, MOUNT_V1)
        stat = stat_v1(active=2 * GIB, inactive=1 * GIB, mapped=512 * MIB)
        machine.group_v1(f"{V1}/app/worker", 8 * GIB, 6 * GIB, stat)
        assert available(machine) == 4 * GIB + 512 * MIB

    def test_without_cache_figures_all_usage_counts(self, machine: Machine) -> None:
        container_v2(machine, 4 * GIB, 3 * GIB, "anon 5\n")
        assert available(machine) == 1 * GIB

    def test_never_negative_and_never_above_the_pool(self, machine: Machine) -> None:
        container_v2(machine, 4 * GIB, used=5 * GIB)
        assert available(machine) == 0
        container_v2(machine, 4 * GIB, 0, stat_v2(inactive=9 * GIB))
        assert available(machine) == 4 * GIB

    def test_changed_limit_is_seen(self, machine: Machine) -> None:
        container_v2(machine, 4 * GIB, used=1 * GIB)
        memory = LinuxMemory(machine.files)
        machine.write(f"{V2}/memory.max", 2 * GIB)
        assert memory.available() == 1 * GIB
        machine.write(f"{V2}/memory.max", "max\n")
        assert memory.available() == memory.total, "the pool keeps its size"

    @pytest.mark.parametrize("lost", ["memory.max", "memory.current"])
    def test_lost_group_reading_is_absent_not_zero(self, machine: Machine, lost: str) -> None:
        container_v2(machine, 4 * GIB, used=1 * GIB)
        platform = LinuxPlatform(files=machine.files, clock=FakeClock())
        machine.remove(f"{V2}/{lost}")
        assert platform.read_memory().available == {}

    def test_old_kernel_without_the_estimate(self, machine: Machine) -> None:
        machine.write("/proc/meminfo", "MemTotal: 1000 kB\nMemFree: 500 kB\n")
        platform = LinuxPlatform(files=machine.files, clock=FakeClock())
        assert platform.read_memory().available == {}


@pytest.mark.parametrize(
    ("separate_gpu", "pool"),
    [
        (False, PoolCapacity(UNIFIED, "unified", 4 * GIB)),
        (True, PoolCapacity(HOST, "host", 4 * GIB)),
    ],
)
def test_pool_name_depends_on_the_backend(
    machine: Machine, separate_gpu: bool, pool: PoolCapacity
) -> None:
    container_v2(machine, 4 * GIB, used=1 * GIB)
    platform = LinuxPlatform(separate_gpu=separate_gpu, files=machine.files, clock=FakeClock())
    assert platform.pools() == (pool,)
    assert platform.read_memory().available == {pool.id: 3 * GIB}


class TestProcess:
    def test_shared_pages_count_in_proportion(self, machine: Machine) -> None:
        assert ProcessMemory(machine.files, FakeClock()).read() == 80 * MIB

    def test_resident_set_when_the_share_cannot_be_read(self, machine: Machine) -> None:
        machine.remove("/proc/self/smaps_rollup")
        assert ProcessMemory(machine.files, FakeClock()).read() == 100 * MIB

    async def test_growth_is_seen_at_once_and_the_slow_file_is_read_seldom(
        self, machine: Machine
    ) -> None:
        clock = FakeClock()
        memory = ProcessMemory(machine.files, clock)
        memory.read()
        machine.write("/proc/self/smaps_rollup", "Rss: 200 kB\nPss: 200 kB\n")
        machine.write("/proc/self/status", f"VmRSS: {300 * KIB} kB\nRssAnon: {200 * KIB} kB\n")
        await clock.advance(9.5)
        assert memory.read() == 280 * MIB
        await clock.advance(1)
        assert memory.read() == 300 * MIB

    def test_private_memory_is_the_least(self, machine: Machine) -> None:
        """Shared files were unmapped after the share was read."""
        memory = ProcessMemory(machine.files, FakeClock())
        memory.read()
        machine.write("/proc/self/status", "VmRSS: 51200 kB\nRssAnon: 51200 kB\n")
        assert memory.read() == 50 * MIB

    @pytest.mark.parametrize("status", ["", "VmRSS: 0 kB\n", "Name: x\n"])
    def test_failed_reading_is_none_not_zero(self, machine: Machine, status: str) -> None:
        machine.write("/proc/self/status", status)
        assert ProcessMemory(machine.files, FakeClock()).read() is None
