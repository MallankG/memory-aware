"""The `engine` command on a simulated machine, for tests on every operating system.

    python fake_engine.py serve fake --port 9100
    python fake_engine.py worker

The code of the product runs unchanged in real processes. Only the platform, the model library
and the catalog entry are replaced, at the places where the product looks them up.
ENGINE_FAKE_ROOT names the folder that stands for the user's folders.
"""

import asyncio
import importlib
import os
import sys
import time
from collections.abc import AsyncIterator
from pathlib import Path

if __name__ in ("__main__", "__mp_main__"):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine_app import discovery
from engine_app.backends.fake.backend import FAKE_MODEL, FakeBackend
from engine_app.cli import wiring
from engine_app.cli.main import main
from engine_app.contracts.backend import Availability, BackendPlugin, StepResult
from engine_app.contracts.enums import PressureLevel
from engine_app.contracts.platform import PlatformPlugin, PressureEvent
from engine_app.contracts.requests import ModelRef
from engine_app.platforms.common import posix_files
from engine_app.platforms.common.system_clock import SystemClock
from engine_app.platforms.fake.platform import FakePlatform

ROOT = "ENGINE_FAKE_ROOT"
STEP = "ENGINE_FAKE_STEP_S"
"""Seconds that one model step takes, so that work overlaps as in real life."""
PRESSURE_FILE = "pressure"
"""Holds one word: normal, warning, critical, or stop to end the signal."""
LEVELS = {
    "normal": PressureLevel.NORMAL,
    "warning": PressureLevel.CONSTRAINED,
    "critical": PressureLevel.CRITICAL,
}


class SharedPlatform(FakePlatform):
    """Several processes with the same root see the same machine."""

    def __init__(self) -> None:
        super().__init__(Path(os.environ[ROOT]), SystemClock())

    async def pressure_events(self) -> AsyncIterator[PressureEvent]:
        while (word := (self.root / PRESSURE_FILE).read_text()) != "stop":
            yield PressureEvent(self.clock.monotonic(), LEVELS[word])
            await asyncio.sleep(0.2)

    def write_private(self, path: Path, data: bytes) -> None:
        if sys.platform == "win32":
            super().write_private(path, data)
        else:
            posix_files.write_private(path, data)

    def is_private(self, path: Path) -> bool:
        # Nothing on Windows is enforced until WP-18.
        if sys.platform == "win32":
            return path.exists() and not path.is_symlink()
        return posix_files.is_private(path)


class PacedBackend(FakeBackend):
    def step(self, group: int, chunk_tokens: int) -> StepResult:
        time.sleep(float(os.environ.get(STEP, "0")))
        return super().step(group, chunk_tokens)


PLATFORM = PlatformPlugin("simulated", lambda: Availability(True), SharedPlatform)
BACKEND = BackendPlugin("fake", lambda: Availability(True), PacedBackend)


def _installed(alias: str, backend: str | None) -> ModelRef:
    if alias != FAKE_MODEL.alias:
        raise wiring.SetupProblem(f"{alias} is not installed. Run: engine pull {alias}")
    return FAKE_MODEL


def replace_machine() -> None:
    discovery.platforms = lambda package="": {"simulated": PLATFORM}
    discovery.backends = lambda package="": {"fake": BACKEND}
    wiring.installed_model = _installed
    wiring.worker_command = lambda: (sys.executable, str(Path(__file__).resolve()), "worker")


def run_worker() -> int:
    # Imported by name, because this module belongs to WP-09 and has not merged yet.
    worker = importlib.import_module("engine_app.worker.__main__")
    code: int = worker.serve(SharedPlatform, {"fake": BACKEND})
    return code


if __name__ in ("__main__", "__mp_main__"):
    # Also in the child that measures memory, which imports this file under the second name.
    replace_machine()
if __name__ == "__main__":
    if sys.argv[1:] == ["worker"]:
        os._exit(run_worker())
    main()
