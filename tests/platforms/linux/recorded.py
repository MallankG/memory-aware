"""Kernel files as recorded on real systems, so parsing is tested on every system."""

from pathlib import Path

from engine_app.contracts.memory import KIB, MIB
from engine_app.platforms.linux.files import KernelFiles

GIB = 1024 * MIB
PHYSICAL = 16_473_144 * KIB
MACHINE_AVAILABLE = 15_532_564 * KIB

MEMINFO = """MemTotal:       16473144 kB
MemFree:        14845712 kB
MemAvailable:   15532564 kB
Buffers:           58008 kB
Cached:           812236 kB
HugePages_Total:       0
Hugepagesize:       2048 kB
"""

STATUS = """Name:\tpython3
Umask:\t0022
State:\tR (running)
Groups:\t
VmHWM:\t  204800 kB
VmRSS:\t  102400 kB
RssAnon:\t   71680 kB
RssFile:\t   30720 kB
RssShmem:\t       0 kB
Cpus_allowed:\tf
"""

SMAPS_ROLLUP = """557818c72000-7ffeab694000 ---p 00000000 00:00 0                          [rollup]
Rss:              102400 kB
Pss:               81920 kB
Pss_Dirty:         71680 kB
Pss_Anon:          71680 kB
Shared_Clean:      25600 kB
Swap:                  0 kB
"""

STALLS = """some avg10=0.54 avg60=0.09 avg300=0.02 total=73468
full avg10=0.54 avg60=0.09 avg300=0.02 total=72428
"""

NO_LIMIT_V1 = 9_223_372_036_854_771_712

# Version 2, as on Ubuntu 24.04 or in a container on it.
MOUNT_V2 = "30 23 0:26 / /sys/fs/cgroup rw,nosuid shared:9 - cgroup2 cgroup2 rw,nsdelegate\n"
# Version 1, with the empty version 2 hierarchy that such systems mount beside it.
MOUNT_V1 = """41 23 0:29 / /sys/fs/cgroup rw,relatime - tmpfs tmpfs rw,mode=755
44 41 0:32 / /sys/fs/cgroup/cpuset rw,relatime - cgroup cgroup rw,cpuset
45 41 0:33 / /sys/fs/cgroup/memory rw,relatime - cgroup cgroup rw,memory
51 41 0:39 / /sys/fs/cgroup/unified rw,relatime - cgroup2 cgroup2 rw
"""
MEMBER_V1 = """9:name=systemd:/
8:pids:/app/shell
4:memory:/app/worker
3:cpuset:/
0::/
"""


def stat_v2(active: int = 0, inactive: int = 0, mapped: int = 0) -> str:
    return (
        f"anon 1048576\nfile {active + inactive}\nshmem 0\nfile_mapped {mapped}\n"
        f"file_dirty 0\ninactive_anon 0\nactive_anon 1048576\n"
        f"inactive_file {inactive}\nactive_file {active}\nslab_reclaimable 4096\n"
    )


def stat_v1(
    active: int = 0, inactive: int = 0, mapped: int = 0, hierarchical: int = NO_LIMIT_V1
) -> str:
    # The figures without `total_` leave out the groups below, so they must not be used.
    return (
        f"cache 0\nmapped_file 0\ninactive_file 0\nactive_file 0\n"
        f"hierarchical_memory_limit {hierarchical}\n"
        f"total_cache {active + inactive}\ntotal_mapped_file {mapped}\n"
        f"total_inactive_file {inactive}\ntotal_active_file {active}\n"
    )


class Machine:
    """A folder that looks like the root of a Linux system. No control groups at first."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.files = KernelFiles(root)
        self.write("/proc/meminfo", MEMINFO)
        self.write("/proc/self/status", STATUS)
        self.write("/proc/self/smaps_rollup", SMAPS_ROLLUP)

    def path(self, name: str) -> Path:
        return self.root / name.lstrip("/")

    def write(self, name: str, text: str | int) -> None:
        path = self.path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f"{text}\n".encode() if isinstance(text, int) else text.encode())

    def remove(self, name: str) -> None:
        self.path(name).unlink()

    def join(self, membership: str, mounts: str) -> None:
        self.write("/proc/self/cgroup", membership)
        self.write("/proc/self/mountinfo", mounts)

    def group_v2(
        self, folder: str, limit: str | int = "max\n", used: int = 0, stat: str = ""
    ) -> None:
        self.write(f"{folder}/memory.max", limit)
        self.write(f"{folder}/memory.high", "max\n")
        self.write(f"{folder}/memory.current", used)
        self.write(f"{folder}/memory.stat", stat or stat_v2())

    def group_v1(
        self, folder: str, limit: int = NO_LIMIT_V1, used: int = 0, stat: str = ""
    ) -> None:
        self.write(f"{folder}/memory.limit_in_bytes", limit)
        self.write(f"{folder}/memory.usage_in_bytes", used)
        self.write(f"{folder}/memory.stat", stat or stat_v1())
