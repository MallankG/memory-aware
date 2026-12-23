from engine_app.contracts.backend import Availability
from engine_app.contracts.platform import PlatformPlugin

from .platform import FakePlatform

PLUGIN = PlatformPlugin(name="fake", probe=lambda: Availability(True), create=FakePlatform)
