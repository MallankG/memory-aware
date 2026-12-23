from engine_app.contracts.backend import Availability, BackendPlugin

from .backend import FakeBackend

PLUGIN = BackendPlugin(name="fake", probe=lambda: Availability(True), create=FakeBackend)
