"""One writer at a time for files that several commands change."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from filelock import FileLock

from engine_app.contracts.platform import Platform


@contextmanager
def locked(platform: Platform, path: Path, timeout_s: float = 10.0) -> Iterator[None]:
    """Hold the lock that guards `path`. Raises TimeoutError if another process keeps it."""
    _make_folder(platform, path.parent)
    # The lock file stays, so every process always locks the same file.
    with FileLock(
        path.with_name(path.name + ".lock"),
        timeout=timeout_s,
        mode=0o600,
        poll_interval=0.01,
        fallback_to_soft=False,
        preserve_lock_file=True,
    ):
        yield


def _make_folder(platform: Platform, folder: Path) -> None:
    """Only the platform knows how to make a private folder, and it does so when writing."""
    if folder.is_dir():
        return
    try:
        platform.write_private(folder / ".private", b"")
    except OSError:
        if not folder.is_dir():  # Otherwise another process was faster.
            raise
