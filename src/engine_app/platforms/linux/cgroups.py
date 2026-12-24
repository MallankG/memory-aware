"""Finds this process's control groups and reads their memory limits.

A container is a control group. Every group above it can have a lower limit of its own, and
that limit also counts what the neighbors use, so each visible level is checked.
"""

import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import PurePosixPath

from .files import KernelFiles

_ESCAPE = re.compile(r"\\([0-7]{3})")


@dataclass(frozen=True, slots=True)
class Mount:
    """Shows the group `root` of one hierarchy, and everything below it, at `point`."""

    root: PurePosixPath
    point: PurePosixPath


@dataclass(frozen=True, slots=True)
class MemoryGroups:
    """The groups that limit this process, innermost first."""

    version: int
    folders: tuple[PurePosixPath, ...]


def memory_groups(files: KernelFiles) -> MemoryGroups | None:
    """None if no memory groups are visible."""
    memberships = _memberships(files)
    # A system can mount both versions. The memory controller is in only one of them.
    version, controller = (1, "memory") if "memory" in memberships else (2, "")
    folders = _folders(files, controller, memberships)
    return MemoryGroups(version, folders) if folders else None


def pressure_folder(files: KernelFiles) -> PurePosixPath | None:
    """The version 2 group of this process. Only version 2 reports pressure per group."""
    return next(iter(_folders(files, "", _memberships(files))), None)


class LimitReader:
    """Reads the limits again each time, because they can change while the process runs."""

    def __init__(self, files: KernelFiles, groups: MemoryGroups | None) -> None:
        self._files = files
        self._old = groups is not None and groups.version == 1
        self._limit_file = "memory.limit_in_bytes" if self._old else "memory.max"
        self._usage_file = "memory.usage_in_bytes" if self._old else "memory.current"
        # The top group has no limit file. A file that disappears later is a failed reading.
        self._folders = tuple(
            folder
            for folder in (groups.folders if groups else ())
            if files.text(f"{folder}/{self._limit_file}") is not None
        )

    def lowest_limit(self) -> int | None:
        limits = [self._limit(folder) for folder in self._folders]
        return min((limit for limit in limits if limit is not None), default=None)

    def available(self, physical: int) -> int | None:
        """Bytes left below the tightest limit, at most `physical`. None if unreadable."""
        lowest = physical
        for folder in self._folders:
            if self._files.text(f"{folder}/{self._limit_file}") is None:
                return None
            limit = self._limit(folder)
            if limit is None or limit >= physical:
                continue
            used = self._files.number(f"{folder}/{self._usage_file}")
            if used is None:
                return None
            lowest = min(lowest, limit - max(0, used - self._reclaimable(folder)))
        return max(0, lowest)

    def _limit(self, folder: PurePosixPath) -> int | None:
        limits = [self._files.number(f"{folder}/{self._limit_file}")]
        if self._old:
            # This one also covers groups above the ones a container can see.
            stat = self._files.table(f"{folder}/memory.stat")
            limits.append(stat.get("hierarchical_memory_limit"))
        else:
            # Above `high` the kernel slows the group down hard, so it is no usable memory.
            limits.append(self._files.number(f"{folder}/memory.high"))
        return min((limit for limit in limits if limit), default=None)

    def _reclaimable(self, folder: PurePosixPath) -> int:
        """File cache the kernel can drop when the group needs memory.

        Reading a model file fills this cache, and it stays until the limit is reached. If it
        counted as used, a healthy worker would look short of memory for good. Mapped files
        do count as used: a model that runs from a mapped file needs those pages every step.
        """
        stat = self._files.table(f"{folder}/memory.stat")
        if self._old:  # Only the totals include the groups below.
            names = ("total_active_file", "total_inactive_file", "total_mapped_file")
        else:
            names = ("active_file", "inactive_file", "file_mapped")
        if not all(name in stat for name in names):
            return 0
        active, inactive, mapped = (stat[name] for name in names)
        return max(0, active + inactive - mapped)


def _memberships(files: KernelFiles) -> dict[str, PurePosixPath]:
    """The group of this process per version 1 controller. Version 2 has the name ""."""
    found = {}
    for line in (files.text("/proc/self/cgroup") or "").splitlines():
        number, _, rest = line.partition(":")
        controllers, _, path = rest.partition(":")
        if path.startswith("/") and (controllers or number == "0"):
            for controller in controllers.split(","):
                found[controller] = PurePosixPath(path)
    return found


def _mounts(files: KernelFiles, controller: str) -> Iterator[Mount]:
    for line in (files.text("/proc/self/mountinfo") or "").splitlines():
        before, separator, after = line.partition(" - ")
        fields, kind = before.split(" "), after.split(" ")
        if not separator or len(fields) < 5 or len(kind) < 3:
            continue
        wanted = (
            kind[0] == "cgroup" and controller in kind[2].split(",")
            if controller
            else kind[0] == "cgroup2"
        )
        if wanted:
            yield Mount(PurePosixPath(_plain(fields[3])), PurePosixPath(_plain(fields[4])))


def _plain(field: str) -> str:
    """The kernel writes spaces and other separators in a path as \\040."""
    return _ESCAPE.sub(lambda match: chr(int(match[1], 8)), field)


def _folders(
    files: KernelFiles, controller: str, memberships: dict[str, PurePosixPath]
) -> tuple[PurePosixPath, ...]:
    """The folder of this process's group and of each group above it, innermost first."""
    group = memberships.get(controller)
    mounts = list(_mounts(files, controller))
    if group is None or not mounts:
        return ()
    covering = [mount for mount in mounts if group.is_relative_to(mount.root)]
    if ".." in group.parts or not covering:
        # The path is outside of what this container can see. What is mounted is then the
        # container's own group.
        return (mounts[0].point,)
    mount = min(covering, key=lambda m: len(m.root.parts))  # The one that shows most levels.
    below = group.relative_to(mount.root)
    return tuple(mount.point / level for level in (below, *below.parents))
