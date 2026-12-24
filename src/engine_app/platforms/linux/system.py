"""Memory of the machine and of this process. A failed reading gives None, never zero."""

from engine_app.contracts.platform import Clock

from .cgroups import LimitReader, memory_groups
from .files import KernelFiles

SHARE_INTERVAL_S = 10.0
SHARE_COST_LIMIT = 0.01
"""Reading the shared part may take at most this share of the time."""


class LinuxMemory:
    def __init__(self, files: KernelFiles) -> None:
        self._files = files
        self._limits = LimitReader(files, memory_groups(files))
        physical = files.table("/proc/meminfo").get("MemTotal")
        if not physical:
            raise OSError("cannot read the size of physical memory")
        self._physical = physical
        self.total = min(physical, self._limits.lowest_limit() or physical)
        """The machine or the container limit, whichever is smaller, when this started."""

    def available(self) -> int | None:
        machine = self._files.table("/proc/meminfo").get("MemAvailable")
        group = self._limits.available(self._physical)
        if machine is None or group is None:
            return None
        return min(machine, group, self.total)


class ProcessMemory:
    """Memory of this process, with pages shared between processes counted in proportion.

    The kernel walks every page to work that out, about 6 ms per GiB, and the engine asks four
    times a second between steps. So only the shared part comes from that slow file, now and
    then. The resident set is read every time. Growth in between is almost always private.
    """

    def __init__(self, files: KernelFiles, clock: Clock) -> None:
        self._files = files
        self._clock = clock
        self._shared_elsewhere = 0
        self._next_share = clock.monotonic()

    def read(self) -> int | None:
        now = self._clock.monotonic()
        if now >= self._next_share:
            share = self._files.table("/proc/self/smaps_rollup")
            took = self._clock.monotonic() - now
            self._next_share = now + max(SHARE_INTERVAL_S, took / SHARE_COST_LIMIT)
            resident, proportional = share.get("Rss"), share.get("Pss")
            # Without this file the resident set counts in full, which is never too low.
            self._shared_elsewhere = (
                max(0, resident - proportional) if resident and proportional else 0
            )
        status = self._files.table("/proc/self/status")
        resident = status.get("VmRSS")
        if not resident:
            return None
        # If shared files were unmapped since, the correction must not eat private memory.
        return max(resident - self._shared_elsewhere, status.get("RssAnon", 0), 1)
