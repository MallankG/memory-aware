import platform
import sys

from engine_app.contracts.backend import Availability
from engine_app.contracts.platform import Platform, PlatformPlugin

from .adapter import MacPlatform
from .helper import find_helper
from .system import MacSystem


def check_support(system: str, machine: str, version: str, translated: bool) -> Availability:
    if system != "darwin":
        return Availability(False, "needs macOS")
    if translated:
        return Availability(False, "Python is running under Rosetta. Install an arm64 Python")
    if machine != "arm64":
        return Availability(False, "needs a Mac with Apple silicon")
    major = version.split(".")[0]
    if not major.isdigit() or int(major) < 15:
        return Availability(False, f"needs macOS 15 or newer, found {version or 'unknown'}")
    return Availability(True)


def probe() -> Availability:
    translated = sys.platform == "darwin" and MacSystem().is_translated()
    return check_support(sys.platform, platform.machine(), platform.mac_ver()[0], translated)


def create(*, separate_gpu: bool = False) -> Platform:
    """`separate_gpu` changes nothing, because Apple silicon has one shared memory."""
    return MacPlatform(helper=find_helper())


PLUGIN = PlatformPlugin(name="macos", probe=probe, create=create)
