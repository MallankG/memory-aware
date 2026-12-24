import platform
import struct
import sys

from engine_app.contracts.backend import Availability
from engine_app.contracts.platform import Platform, PlatformPlugin

from .adapter import WindowsPlatform
from .system import WindowsSystem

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


def create() -> Platform:
    # The contract does not tell the platform which backend will run. A machine with an NVIDIA
    # GPU is assumed to use it. See the handoff note of WP-18.
    system = WindowsSystem()
    return WindowsPlatform(separate_gpu=system.nvidia_gpu_count() > 0, system=system)


PLUGIN = PlatformPlugin(name="windows", probe=probe, create=create)
