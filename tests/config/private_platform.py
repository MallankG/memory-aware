"""The fake platform with real private files, as far as this system has them so far."""

import sys
from pathlib import Path

from engine_app.platforms.common import posix_files
from engine_app.platforms.fake.platform import FakePlatform


class PrivatePlatform(FakePlatform):
    """Two instances with one root behave like two processes on one machine.

    There is no Windows helper until WP-18, so nothing is enforced there.
    """

    def write_private(self, path: Path, data: bytes) -> None:
        if sys.platform == "win32":
            super().write_private(path, data)
        else:
            posix_files.write_private(path, data)

    def is_private(self, path: Path) -> bool:
        if sys.platform == "win32":
            return path.exists() and not path.is_symlink()
        return posix_files.is_private(path)
