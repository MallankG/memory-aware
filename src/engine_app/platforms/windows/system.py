"""Every call into Windows, with plain Python values on the outside.

Layouts and constants come from the Windows SDK headers. Readings that may be missing return
None. File calls raise OSError with the Windows code, so "access denied" is a PermissionError.
Tests on other systems replace methods of `WindowsSystem` and never load a library.
"""

import ctypes
import sys
from ctypes import wintypes
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

_SEARCH_SYSTEM32 = 0x800
_INVALID_HANDLE = ctypes.c_void_p(-1).value

_TOKEN_QUERY = 0x0008
_TOKEN_USER = 1
_PROCESS_VM_READ = 0x0010
_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000

_GENERIC_WRITE = 0x40000000
_READ_CONTROL = 0x00020000
_FILE_LIST_DIRECTORY = 0x0001
_SHARE_READ, _SHARE_WRITE, _SHARE_DELETE = 1, 2, 4
_CREATE_NEW, _OPEN_EXISTING = 1, 3
_FILE_ATTRIBUTE_NORMAL = 0x80
_OPEN_FOLDERS_TOO = 0x02000000  # FILE_FLAG_BACKUP_SEMANTICS
_DO_NOT_FOLLOW_LINKS = 0x00200000  # FILE_FLAG_OPEN_REPARSE_POINT

_SDDL_REVISION_1 = 1
_SE_FILE_OBJECT = 1
_OWNER_AND_ACCESS_LIST = 0x1 | 0x4
_ACE_INHERIT_ONLY = 0x08
_ACE_KINDS: dict[int, Literal["allow", "deny"]] = {0: "allow", 1: "deny", 9: "allow", 10: "deny"}
"""Entry types that keep the account right after the mask. 9 and 10 also carry a condition."""

_CTRL_BREAK_EVENT = 1

# 64-bit layouts of PEB and RTL_USER_PROCESS_PARAMETERS. See process_group().
_PEB_PARAMETERS = 0x20
_PARAMETERS_GROUP = 0x408


class MemoryStatusEx(ctypes.Structure):
    _fields_ = [
        ("length", ctypes.c_uint32),
        ("load_percent", ctypes.c_uint32),
        ("total_physical", ctypes.c_uint64),
        ("available_physical", ctypes.c_uint64),
        ("commit_limit", ctypes.c_uint64),
        ("available_commit", ctypes.c_uint64),
        ("total_virtual", ctypes.c_uint64),
        ("available_virtual", ctypes.c_uint64),
        ("available_extended_virtual", ctypes.c_uint64),
    ]


class ProcessMemoryCountersEx(ctypes.Structure):
    _fields_ = [
        ("size", ctypes.c_uint32),
        ("page_fault_count", ctypes.c_uint32),
        ("peak_working_set", ctypes.c_size_t),
        ("working_set", ctypes.c_size_t),
        ("quota_peak_paged_pool", ctypes.c_size_t),
        ("quota_paged_pool", ctypes.c_size_t),
        ("quota_peak_nonpaged_pool", ctypes.c_size_t),
        ("quota_nonpaged_pool", ctypes.c_size_t),
        ("pagefile_usage", ctypes.c_size_t),
        ("peak_pagefile_usage", ctypes.c_size_t),
        ("private_usage", ctypes.c_size_t),
    ]


class SecurityAttributes(ctypes.Structure):
    _fields_ = [
        ("length", ctypes.c_uint32),
        ("descriptor", ctypes.c_void_p),
        ("inherit_handle", ctypes.c_int32),
    ]


class SidAndAttributes(ctypes.Structure):
    _fields_ = [("sid", ctypes.c_void_p), ("attributes", ctypes.c_uint32)]


class AccessList(ctypes.Structure):
    _fields_ = [
        ("revision", ctypes.c_uint8),
        ("reserved", ctypes.c_uint8),
        ("size", ctypes.c_uint16),
        ("count", ctypes.c_uint16),
        ("reserved_2", ctypes.c_uint16),
    ]


class AccessEntryHead(ctypes.Structure):
    """An account follows directly after the mask, for the types in _ACE_KINDS."""

    _fields_ = [
        ("type", ctypes.c_uint8),
        ("flags", ctypes.c_uint8),
        ("size", ctypes.c_uint16),
        ("mask", ctypes.c_uint32),
    ]


class ProcessBasicInformation(ctypes.Structure):
    _fields_ = [
        ("exit_status", ctypes.c_void_p),
        ("peb", ctypes.c_void_p),
        ("affinity_mask", ctypes.c_void_p),
        ("base_priority", ctypes.c_void_p),
        ("process_id", ctypes.c_void_p),
        ("parent_process_id", ctypes.c_void_p),
    ]


@dataclass(frozen=True, slots=True)
class MemoryStatus:
    total_physical: int
    available_physical: int
    commit_limit: int
    """What this process or the system may commit, whichever is smaller."""
    available_commit: int


@dataclass(frozen=True, slots=True)
class AccessEntry:
    kind: Literal["allow", "deny", "unknown"]
    account: str
    """A security identifier such as S-1-1-0. Empty for an unknown kind."""
    inherit_only: bool = False
    """Applies to files made later in this folder, not to the folder itself."""


@dataclass(frozen=True, slots=True)
class Security:
    owner: str
    entries: tuple[AccessEntry, ...] | None
    """None means there is no access list at all, so everyone has full access."""


def load(name: str) -> Any:
    """Only from the system folder, so a file next to the program cannot take its place."""
    if sys.platform != "win32":
        raise OSError("needs Windows")
    return ctypes.WinDLL(name, use_last_error=True, winmode=_SEARCH_SYSTEM32)


def _error(path: Path | None = None, code: int | None = None) -> OSError:
    if sys.platform != "win32":
        return OSError("needs Windows")
    code = ctypes.get_last_error() if code is None else code
    # With a fourth argument, Python picks the matching subclass, such as FileExistsError.
    name = None if path is None else str(path)
    return OSError(None, ctypes.FormatError(code).strip(), name, code)


class WindowsSystem:
    def __init__(self) -> None:
        self._kernel = _declare_kernel(load("kernel32"))
        self._security = _declare_security(load("advapi32"))
        self._nt = load("ntdll")
        self._nt.NtQueryInformationProcess.argtypes = [
            wintypes.HANDLE,
            ctypes.c_int,
            ctypes.c_void_p,
            wintypes.ULONG,
            ctypes.POINTER(wintypes.ULONG),
        ]
        self._nt.NtQueryInformationProcess.restype = ctypes.c_long

    # Memory

    def memory_status(self) -> MemoryStatus | None:
        status = MemoryStatusEx(length=ctypes.sizeof(MemoryStatusEx))
        if not self._kernel.GlobalMemoryStatusEx(ctypes.byref(status)):
            return None
        return MemoryStatus(
            status.total_physical,
            status.available_physical,
            status.commit_limit,
            status.available_commit,
        )

    def private_bytes(self) -> int | None:
        """Memory committed for this process alone, whether or not it is in RAM."""
        counters = ProcessMemoryCountersEx(size=ctypes.sizeof(ProcessMemoryCountersEx))
        ok = self._kernel.K32GetProcessMemoryInfo(
            self._kernel.GetCurrentProcess(), ctypes.byref(counters), counters.size
        )
        return (int(counters.private_usage) or None) if ok else None

    def open_memory_notification(self, kind: Literal["low", "high"]) -> int | None:
        handle = self._kernel.CreateMemoryResourceNotification(0 if kind == "low" else 1)
        return handle or None

    def is_signaled(self, notification: int) -> bool | None:
        state = wintypes.BOOL()
        if not self._kernel.QueryMemoryResourceNotification(notification, ctypes.byref(state)):
            return None
        return bool(state.value)

    def close(self, handle: int) -> None:
        self._kernel.CloseHandle(handle)

    def nvidia_gpu_count(self) -> int:
        """0 if the driver is missing or does not answer."""
        try:
            nvml = load("nvml")
        except OSError:
            return 0
        nvml.nvmlInit_v2.argtypes = nvml.nvmlShutdown.argtypes = []
        nvml.nvmlDeviceGetCount_v2.argtypes = [ctypes.POINTER(ctypes.c_uint)]
        for call in (nvml.nvmlInit_v2, nvml.nvmlShutdown, nvml.nvmlDeviceGetCount_v2):
            call.restype = ctypes.c_int
        if nvml.nvmlInit_v2() != 0:
            return 0
        try:
            count = ctypes.c_uint()
            return count.value if nvml.nvmlDeviceGetCount_v2(ctypes.byref(count)) == 0 else 0
        finally:
            nvml.nvmlShutdown()

    # Accounts and access lists

    def user_sid(self) -> str:
        """The account this process runs as."""
        token = wintypes.HANDLE()
        if not self._security.OpenProcessToken(
            self._kernel.GetCurrentProcess(), _TOKEN_QUERY, ctypes.byref(token)
        ):
            raise _error()
        try:
            size = wintypes.DWORD()
            query = self._security.GetTokenInformation
            query(token, _TOKEN_USER, None, 0, ctypes.byref(size))  # Asks for the size.
            buffer = ctypes.create_string_buffer(size.value)
            if not query(token, _TOKEN_USER, buffer, size, ctypes.byref(size)):
                raise _error()
            return self._sid_text(SidAndAttributes.from_buffer(buffer).sid)
        finally:
            self._kernel.CloseHandle(token)

    def security(self, path: Path) -> Security:
        """Who owns and who may use a file or folder. Looks at a link itself, not its target."""
        handle = self._open(
            path,
            _READ_CONTROL,
            _SHARE_READ | _SHARE_WRITE | _SHARE_DELETE,
            _OPEN_EXISTING,
            _OPEN_FOLDERS_TOO | _DO_NOT_FOLLOW_LINKS,
        )
        try:
            return self.handle_security(handle)
        finally:
            self.close(handle)

    def handle_security(self, handle: int) -> Security:
        owner, entries = ctypes.c_void_p(), ctypes.POINTER(AccessList)()
        descriptor = ctypes.c_void_p()
        code = self._security.GetSecurityInfo(
            handle,
            _SE_FILE_OBJECT,
            _OWNER_AND_ACCESS_LIST,
            ctypes.byref(owner),
            None,
            ctypes.byref(entries),
            None,
            ctypes.byref(descriptor),
        )
        if code != 0:
            raise _error(code=code)
        try:
            # Both pointers lead into the descriptor, so read them before it is freed.
            found = tuple(self._entries(entries)) if entries else None
            return Security(self._sid_text(owner.value), found)
        finally:
            self._kernel.LocalFree(descriptor)

    def _entries(self, entries: Any) -> list[AccessEntry]:
        found = []
        for index in range(entries.contents.count):
            place = ctypes.c_void_p()
            if not self._security.GetAce(entries, index, ctypes.byref(place)):
                raise _error()
            assert place.value is not None
            head = AccessEntryHead.from_address(place.value)
            kind = _ACE_KINDS.get(head.type)
            inherit_only = bool(head.flags & _ACE_INHERIT_ONLY)
            if kind is None:
                found.append(AccessEntry("unknown", "", inherit_only))
            else:
                account = self._sid_text(place.value + ctypes.sizeof(AccessEntryHead))
                found.append(AccessEntry(kind, account, inherit_only))
        return found

    def _sid_text(self, sid: int | None) -> str:
        text = wintypes.LPWSTR()
        if not self._security.ConvertSidToStringSidW(sid, ctypes.byref(text)):
            raise _error()
        try:
            return text.value or ""
        finally:
            self._kernel.LocalFree(text)

    # Files

    def create_folder(self, path: Path, sddl: str) -> None:
        """`sddl` is owner and access list in the text form that Windows defines."""
        attributes = self._attributes(sddl)
        try:
            if not self._kernel.CreateDirectoryW(str(path), ctypes.byref(attributes)):
                raise _error(path)
        finally:
            self._kernel.LocalFree(attributes.descriptor)

    def create_file(self, path: Path, sddl: str) -> int:
        """A new file, opened for writing and shared with nobody until it is closed."""
        attributes = self._attributes(sddl)
        try:
            access = _GENERIC_WRITE | _READ_CONTROL
            return self._open(path, access, 0, _CREATE_NEW, _FILE_ATTRIBUTE_NORMAL, attributes)
        finally:
            self._kernel.LocalFree(attributes.descriptor)

    def hold_folder(self, path: Path) -> int:
        """While this is open, nobody can rename the folder or put a link in its place."""
        return self._open(
            path,
            _FILE_LIST_DIRECTORY,
            _SHARE_READ | _SHARE_WRITE,
            _OPEN_EXISTING,
            _OPEN_FOLDERS_TOO | _DO_NOT_FOLLOW_LINKS,
        )

    def write(self, handle: int, data: bytes) -> None:
        """Write everything and wait until it is on the disk."""
        done = 0
        while done < len(data):
            part, written = data[done : done + 2**20], wintypes.DWORD()
            if not self._kernel.WriteFile(handle, part, len(part), ctypes.byref(written), None):
                raise _error()
            done += written.value
        if not self._kernel.FlushFileBuffers(handle):
            raise _error()

    def _attributes(self, sddl: str) -> SecurityAttributes:
        """The caller frees the descriptor."""
        descriptor = ctypes.c_void_p()
        if not self._security.ConvertStringSecurityDescriptorToSecurityDescriptorW(
            sddl, _SDDL_REVISION_1, ctypes.byref(descriptor), None
        ):
            raise _error()
        return SecurityAttributes(ctypes.sizeof(SecurityAttributes), descriptor, False)

    def _open(
        self,
        path: Path,
        access: int,
        share: int,
        disposition: int,
        flags: int,
        attributes: SecurityAttributes | None = None,
    ) -> int:
        pointer = None if attributes is None else ctypes.byref(attributes)
        handle = self._kernel.CreateFileW(
            str(path), access, share, pointer, disposition, flags, None
        )
        if handle is None or handle == _INVALID_HANDLE:
            raise _error(path)
        return int(handle)

    # Processes

    def console_processes(self) -> tuple[int, ...]:
        """Processes on the console of this one. Empty without a console."""
        size = 64
        while True:
            pids = (wintypes.DWORD * size)()
            count = self._kernel.GetConsoleProcessList(pids, size)
            if count <= size:
                return tuple(pids[:count])
            size = count + 16

    def process_group(self, pid: int) -> int | None:
        """The console process group of a process. None if it cannot be read.

        Windows has no documented call for this. The number is part of the start parameters in
        the memory of the process. The place is not documented and could move, so a caller must
        only trust it when it equals `pid`: anything else there would not match by chance.
        """
        access = _PROCESS_QUERY_LIMITED_INFORMATION | _PROCESS_VM_READ
        process = self._kernel.OpenProcess(access, False, pid)
        if not process:
            return None
        try:
            info = ProcessBasicInformation()
            size = ctypes.sizeof(info)
            query = self._nt.NtQueryInformationProcess
            if query(process, 0, ctypes.byref(info), size, None) != 0 or not info.peb:
                return None
            parameters, group = ctypes.c_uint64(), ctypes.c_uint32()
            if not self._read(process, info.peb + _PEB_PARAMETERS, parameters):
                return None
            if not self._read(process, parameters.value + _PARAMETERS_GROUP, group):
                return None
            return group.value
        finally:
            self.close(process)

    def _read(self, process: int, address: int, value: ctypes.c_uint64 | ctypes.c_uint32) -> bool:
        size, done = ctypes.sizeof(value), ctypes.c_size_t()
        ok = self._kernel.ReadProcessMemory(
            process, address, ctypes.byref(value), size, ctypes.byref(done)
        )
        return bool(ok) and done.value == size

    def send_break(self, group: int) -> bool:
        """Ctrl+Break for one console process group.

        Never call it with 0 or with a process that leads no group. Both would also reach the
        caller and everything else on its console.
        """
        return bool(self._kernel.GenerateConsoleCtrlEvent(_CTRL_BREAK_EVENT, group))


def _declare(library: Any, name: str, result: Any, *arguments: Any) -> None:
    function = getattr(library, name)
    function.argtypes, function.restype = list(arguments), result


def _declare_kernel(lib: Any) -> Any:
    flag, number, handle, pointer = (
        wintypes.BOOL,
        wintypes.DWORD,
        wintypes.HANDLE,
        ctypes.c_void_p,
    )
    number_out = ctypes.POINTER(wintypes.DWORD)
    attributes = ctypes.POINTER(SecurityAttributes)
    _declare(lib, "GlobalMemoryStatusEx", flag, ctypes.POINTER(MemoryStatusEx))
    _declare(lib, "GetCurrentProcess", handle)
    counters = ctypes.POINTER(ProcessMemoryCountersEx)
    _declare(lib, "K32GetProcessMemoryInfo", flag, handle, counters, number)
    _declare(lib, "CreateMemoryResourceNotification", handle, ctypes.c_int)
    _declare(lib, "QueryMemoryResourceNotification", flag, handle, ctypes.POINTER(flag))
    _declare(lib, "CloseHandle", flag, handle)
    _declare(lib, "LocalFree", pointer, pointer)
    _declare(lib, "CreateDirectoryW", flag, wintypes.LPCWSTR, attributes)
    _declare(
        lib,
        "CreateFileW",
        handle,
        *(wintypes.LPCWSTR, number, number, attributes, number, number, handle),
    )
    _declare(lib, "WriteFile", flag, handle, ctypes.c_char_p, number, number_out, pointer)
    _declare(lib, "FlushFileBuffers", flag, handle)
    _declare(lib, "GetConsoleProcessList", number, number_out, number)
    _declare(lib, "OpenProcess", handle, number, flag, number)
    size, size_out = ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t)
    _declare(lib, "ReadProcessMemory", flag, handle, pointer, pointer, size, size_out)
    _declare(lib, "GenerateConsoleCtrlEvent", flag, number, number)
    return lib


def _declare_security(lib: Any) -> Any:
    flag, number, handle, pointer = (
        wintypes.BOOL,
        wintypes.DWORD,
        wintypes.HANDLE,
        ctypes.c_void_p,
    )
    number_out, pointer_out = ctypes.POINTER(number), ctypes.POINTER(pointer)
    list_pointer = ctypes.POINTER(AccessList)
    _declare(lib, "OpenProcessToken", flag, handle, number, ctypes.POINTER(handle))
    _declare(lib, "GetTokenInformation", flag, handle, ctypes.c_int, pointer, number, number_out)
    _declare(lib, "ConvertSidToStringSidW", flag, pointer, ctypes.POINTER(wintypes.LPWSTR))
    _declare(lib, "GetAce", flag, list_pointer, number, pointer_out)
    _declare(
        lib,
        "ConvertStringSecurityDescriptorToSecurityDescriptorW",
        flag,
        *(wintypes.LPCWSTR, number, pointer_out, number_out),
    )
    _declare(
        lib,
        "GetSecurityInfo",
        number,
        *(handle, ctypes.c_int, number),
        *(pointer_out, pointer_out, ctypes.POINTER(list_pointer), ctypes.POINTER(list_pointer)),
        pointer_out,
    )
    return lib
