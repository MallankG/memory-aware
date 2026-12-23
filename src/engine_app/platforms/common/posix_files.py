"""Files that only the current user can read, for macOS and Linux."""

import os
import secrets
import stat
import sys
from contextlib import suppress
from pathlib import Path


def write_private(path: Path, data: bytes) -> None:
    """Replace `path` atomically with a 0600 file.

    Missing parent folders are created with mode 0700. Existing ones keep their mode.
    Raises PermissionError if `path` or its folder is a link.
    """
    if sys.platform == "win32":
        raise NotImplementedError("POSIX only")
    folder_path = path.parent
    if path.is_symlink() or folder_path.is_symlink():
        raise PermissionError(f"refusing to write through a link: {path}")
    _make_private_folders(folder_path)
    # Working through an open folder means it cannot be swapped for a link meanwhile.
    folder = os.open(folder_path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        temporary = f".tmp-{secrets.token_hex(8)}"
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
        handle = os.open(temporary, flags, 0o600, dir_fd=folder)
        try:
            with os.fdopen(handle, "wb") as file:
                os.fchmod(file.fileno(), 0o600)  # The umask may have removed owner bits.
                file.write(data)
                file.flush()
                os.fsync(file.fileno())
            os.replace(temporary, path.name, src_dir_fd=folder, dst_dir_fd=folder)
        except BaseException:
            with suppress(FileNotFoundError):
                os.unlink(temporary, dir_fd=folder)
            raise
        os.fsync(folder)
    finally:
        os.close(folder)


def is_private(path: Path) -> bool:
    """True for a file or folder owned by this user that nobody else can open."""
    if sys.platform == "win32":
        raise NotImplementedError("POSIX only")
    try:
        info = path.lstat()
    except OSError:
        return False
    return (
        (stat.S_ISREG(info.st_mode) or stat.S_ISDIR(info.st_mode))
        and info.st_uid == os.geteuid()
        and info.st_mode & 0o077 == 0
    )


def _make_private_folders(folder: Path) -> None:
    missing = []
    while not folder.exists():
        missing.append(folder)
        folder = folder.parent
    for new in reversed(missing):
        with suppress(FileExistsError):  # Another process made it first.
            new.mkdir(mode=0o700)
            new.chmod(0o700)  # The umask may have removed owner bits.
