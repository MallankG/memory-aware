import sys

from engine_app.contracts.backend import Availability
from engine_app.contracts.platform import Platform, PlatformPlugin

from .adapter import LinuxPlatform


def check_support(system: str) -> Availability:
    return Availability(True) if system == "linux" else Availability(False, "needs Linux")


def probe() -> Availability:
    return check_support(sys.platform)


def create(*, separate_gpu: bool = False) -> Platform:
    """Pass `separate_gpu=bool(backend.device_pools())`.

    `PlatformPlugin.create` has no such argument yet. See docs/adr/0017-linux-platform.md.
    """
    return LinuxPlatform(separate_gpu=separate_gpu)


PLUGIN = PlatformPlugin(name="linux", probe=probe, create=create)
