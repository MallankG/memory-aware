import platform
import struct
import sys

from engine_app.contracts.backend import Availability
from engine_app.contracts.platform import Platform, PlatformPlugin

from .adapter import WindowsPlatform

_WINDOWS_11 = 22000


def check_support(system: str, machine: str, version: str, pointer_bits: int) -> Availability:
    if system != "win32":
        return Availability(False, "needs Windows")
    if machine.upper() != "AMD64":
        return Availability(False, "needs a 64-bit Intel or AMD processor")
    if pointer_bits != 64:
        return Availability(False, "needs a 64-bit Python")
    build = version.split(".")[-1]
    if not build.isdigit() or int(build) < _WINDOWS_11:
        return Availability(False, f"needs Windows 11 or newer, found {version or 'unknown'}")
    return Availability(True)


def probe() -> Availability:
    bits = struct.calcsize("P") * 8
    return check_support(sys.platform, platform.machine(), platform.version(), bits)


def create(*, separate_gpu: bool = False) -> Platform:
    """Pass `separate_gpu=bool(backend.device_pools())`.

    `PlatformPlugin.create` has no such argument yet. See docs/handoff/WP-18.md.
    """
    return WindowsPlatform(separate_gpu=separate_gpu)


PLUGIN = PlatformPlugin(name="windows", probe=probe, create=create)
