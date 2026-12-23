"""Memory figures from the macOS kernel. A failed call gives None, never zero.

Layouts and constants come from <sys/resource.h>, <mach/vm_statistics.h> and
<mach/host_info.h>.
"""

import ctypes
import mmap
import os
from typing import Any

_LIBRARY = "/usr/lib/libSystem.B.dylib"
_RUSAGE_INFO_V0 = 0
_HOST_VM_INFO64 = 4


class RusageInfoV0(ctypes.Structure):
    _fields_ = [
        ("uuid", ctypes.c_uint8 * 16),
        ("user_time", ctypes.c_uint64),
        ("system_time", ctypes.c_uint64),
        ("pkg_idle_wkups", ctypes.c_uint64),
        ("interrupt_wkups", ctypes.c_uint64),
        ("pageins", ctypes.c_uint64),
        ("wired_size", ctypes.c_uint64),
        ("resident_size", ctypes.c_uint64),
        ("phys_footprint", ctypes.c_uint64),
        ("proc_start_abstime", ctypes.c_uint64),
        ("proc_exit_abstime", ctypes.c_uint64),
    ]


class VmStatistics64(ctypes.Structure):
    """Revision 1. Newer systems still fill it when asked for this size."""

    _fields_ = [
        ("free_count", ctypes.c_uint32),
        ("active_count", ctypes.c_uint32),
        ("inactive_count", ctypes.c_uint32),
        ("wire_count", ctypes.c_uint32),
        ("zero_fill_count", ctypes.c_uint64),
        ("reactivations", ctypes.c_uint64),
        ("pageins", ctypes.c_uint64),
        ("pageouts", ctypes.c_uint64),
        ("faults", ctypes.c_uint64),
        ("cow_faults", ctypes.c_uint64),
        ("lookups", ctypes.c_uint64),
        ("hits", ctypes.c_uint64),
        ("purges", ctypes.c_uint64),
        ("purgeable_count", ctypes.c_uint32),
        ("speculative_count", ctypes.c_uint32),
        ("decompressions", ctypes.c_uint64),
        ("compressions", ctypes.c_uint64),
        ("swapins", ctypes.c_uint64),
        ("swapouts", ctypes.c_uint64),
        ("compressor_page_count", ctypes.c_uint32),
        ("throttled_count", ctypes.c_uint32),
        ("external_page_count", ctypes.c_uint32),
        ("internal_page_count", ctypes.c_uint32),
        ("total_uncompressed_pages_in_compressor", ctypes.c_uint64),
    ]


VM_INFO64_COUNT = ctypes.sizeof(VmStatistics64) // ctypes.sizeof(ctypes.c_int)


class MacSystem:
    def __init__(self, library: Any = None) -> None:
        """`library` stands in for the system library in tests."""
        lib = library if library is not None else ctypes.CDLL(_LIBRARY)
        lib.proc_pid_rusage.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.POINTER(RusageInfoV0)]
        lib.proc_pid_rusage.restype = ctypes.c_int
        lib.mach_host_self.argtypes = []
        lib.mach_host_self.restype = ctypes.c_uint32
        lib.host_statistics64.argtypes = [
            ctypes.c_uint32,
            ctypes.c_int,
            ctypes.POINTER(VmStatistics64),
            ctypes.POINTER(ctypes.c_uint32),
        ]
        lib.host_statistics64.restype = ctypes.c_int
        lib.sysctlbyname.argtypes = [
            ctypes.c_char_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.c_void_p,
            ctypes.c_size_t,
        ]
        lib.sysctlbyname.restype = ctypes.c_int
        self._lib = lib
        self._host = lib.mach_host_self()  # Each call takes a port reference, so call it once.

    def usage(self) -> RusageInfoV0 | None:
        info = RusageInfoV0()
        if self._lib.proc_pid_rusage(os.getpid(), _RUSAGE_INFO_V0, ctypes.byref(info)) != 0:
            return None
        return info

    def footprint(self) -> int | None:
        """What macOS charges to this process, including compressed and Metal memory."""
        info = self.usage()
        return int(info.phys_footprint) or None if info else None

    def vm_statistics(self) -> VmStatistics64 | None:
        stats, count = VmStatistics64(), ctypes.c_uint32(VM_INFO64_COUNT)
        result = self._lib.host_statistics64(
            self._host, _HOST_VM_INFO64, ctypes.byref(stats), ctypes.byref(count)
        )
        if result != 0 or count.value < VM_INFO64_COUNT:
            return None
        return stats

    def available(self) -> int | None:
        """Memory usable without compressing or swapping anything.

        Free pages, cached files and purgeable pages: what Activity Monitor does not call used.
        """
        stats = self.vm_statistics()
        if stats is None:
            return None
        # Speculative pages are inside both the free and the file-backed count.
        pages = (
            stats.free_count
            - stats.speculative_count
            + stats.external_page_count
            + stats.purgeable_count
        )
        return pages * mmap.PAGESIZE if pages > 0 else None

    def total(self) -> int | None:
        return self._sysctl(b"hw.memsize", ctypes.c_uint64()) or None

    def is_translated(self) -> bool:
        """True under Rosetta. The name does not exist on systems without it."""
        return self._sysctl(b"sysctl.proc_translated", ctypes.c_int()) == 1

    def _sysctl(self, name: bytes, value: ctypes.c_uint64 | ctypes.c_int) -> int | None:
        size = ctypes.c_size_t(ctypes.sizeof(value))
        result = self._lib.sysctlbyname(name, ctypes.byref(value), ctypes.byref(size), None, 0)
        if result != 0 or size.value != ctypes.sizeof(value):
            return None
        return value.value
