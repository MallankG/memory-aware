"""Files that only the current user can read, through Windows access lists.

A new file names one account, the current user, and takes nothing over from its folder.

When checking a file, SYSTEM and the Administrators group do not count as somebody else. They
can take over any file whatever its list says, like root on the other systems, so leaving them
out would not protect anything. Windows adds both to the folders of every user. All other
accounts and groups count, whether an entry was set on the file or inherited.
"""

import os
import secrets
import time
from contextlib import suppress
from pathlib import Path

from .system import Security, WindowsSystem

_SYSTEM = "S-1-5-18"
_ADMINISTRATORS = "S-1-5-32-544"
_OWNER_RIGHTS = "S-1-3-4"
_CREATOR_OWNER = "S-1-3-0"

REPLACE_WAIT_S = 2.0
"""Windows refuses to replace a file while another program has it open, so try again."""
_RETRY_S = 0.02


def write_private(system: WindowsSystem, path: Path, data: bytes) -> None:
    """Replace `path` atomically with a file that only this user may open.

    Missing parent folders are created just as private. Existing ones keep their access list.
    Raises PermissionError if `path` or its folder is a link, if the disk keeps no access lists,
    or if another program keeps the old file open.
    """
    user = system.user_sid()
    folder = path.parent
    if _is_link(path) or _is_link(folder):
        raise PermissionError(f"refusing to write through a link: {path}")
    _make_private_folders(system, folder, user)
    held = system.hold_folder(folder)
    try:
        if _is_link(folder):  # It may have been swapped just before it was held.
            raise PermissionError(f"refusing to write through a link: {path}")
        temporary = folder / f".tmp-{secrets.token_hex(8)}"
        # O and D are owner and access list, P keeps inherited entries out, FA is full access.
        handle = system.create_file(temporary, f"O:{user}D:P(A;;FA;;;{user})")
        try:
            try:
                # A disk without access lists, such as FAT, ignores the list without an error.
                if not _only_for(user, system.handle_security(handle)):
                    raise PermissionError(f"this disk cannot keep a file private: {path}")
                system.write(handle, data)
            finally:
                system.close(handle)
            _replace(temporary, path)
        except BaseException:
            with suppress(FileNotFoundError):
                temporary.unlink()
            raise
    finally:
        system.close(held)


def is_private(system: WindowsSystem, path: Path) -> bool:
    """True for a file or folder owned by this user that no other user can open."""
    try:
        if _is_link(path) or not (path.is_file() or path.is_dir()):
            return False
        return _only_for(system.user_sid(), system.security(path))
    except OSError:
        return False


def _only_for(user: str, security: Security) -> bool:
    if security.owner != user or security.entries is None:
        return False
    # Rights for the owner are rights for this user, because the owner was just checked.
    allowed = {user, _SYSTEM, _ADMINISTRATORS, _OWNER_RIGHTS}
    for entry in security.entries:
        if entry.kind == "deny" or entry.account in allowed:
            continue
        # A template for new files: whoever creates one gets access to that one only.
        if entry.account == _CREATOR_OWNER and entry.inherit_only:
            continue
        return False
    return True


def _is_link(path: Path) -> bool:
    return path.is_symlink() or path.is_junction()


def _make_private_folders(system: WindowsSystem, folder: Path, user: str) -> None:
    missing = []
    while not folder.exists():
        missing.append(folder)
        folder = folder.parent
    for new in reversed(missing):
        with suppress(FileExistsError):  # Another process made it first.
            # OI and CI: files and folders made inside later get the same entry.
            system.create_folder(new, f"O:{user}D:P(A;OICI;FA;;;{user})")


def _replace(source: Path, target: Path) -> None:
    deadline = time.monotonic() + REPLACE_WAIT_S
    while True:
        try:
            os.replace(source, target)
            return
        except PermissionError:
            if target.is_dir() or time.monotonic() >= deadline:
                raise
        time.sleep(_RETRY_S)
