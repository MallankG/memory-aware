"""The `engine` command on a simulated machine, for tests on every operating system.

    python fake_engine.py serve fake --port 9100
    python fake_engine.py worker

The code of the product runs unchanged in real processes. Only the platform, the model library
and the catalog entry are replaced, at the places where the product looks them up.
ENGINE_FAKE_ROOT names the folder that stands for the user's folders.
"""

import asyncio
import os
import sys
import time
from collections.abc import AsyncIterator
from functools import partial
from pathlib import Path

if __name__ in ("__main__", "__mp_main__"):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine_app import discovery
from engine_app.backends.fake.backend import FakeBackend, FakeConfig
from engine_app.catalog.store import Installed
from engine_app.cli import wiring
from engine_app.cli.main import main
from engine_app.contracts.backend import Availability, BackendPlugin, ModelInfo, StepResult
from engine_app.contracts.enums import PressureLevel
from engine_app.contracts.errors import ApiError, ErrorCode
from engine_app.contracts.memory import Bytes
from engine_app.contracts.platform import Platform, PlatformPlugin, PressureEvent
from engine_app.contracts.requests import ModelProfile, ModelRef
from engine_app.platforms.common import posix_files
from engine_app.platforms.common.system_clock import SystemClock
from engine_app.platforms.fake.platform import FakePlatform
from engine_app.worker.__main__ import serve

ALIAS = "fake"
OTHER_ALIAS = "fake-again"
"""Another name of the same model."""
ROOT = "ENGINE_FAKE_ROOT"
STEP = "ENGINE_FAKE_STEP_S"
"""Seconds that one model step takes, so that work overlaps as in real life."""
GPU = "ENGINE_FAKE_GPU"
"""Set to any text to give the machine a GPU with 24 GiB of its own."""
LOADS = "loads"
"""A file that gets one line when a model starts to load, and one when it has loaded."""
PRESSURE_FILE = "pressure"
"""Holds one word: normal, warning, critical, or stop to end the signal."""
LEVELS = {
    "normal": PressureLevel.NORMAL,
    "warning": PressureLevel.CONSTRAINED,
    "critical": PressureLevel.CRITICAL,
}


class SharedPlatform(FakePlatform):
    """Several processes with the same root see the same machine."""

    def __init__(self, *, separate_gpu: bool = False) -> None:
        super().__init__(Path(os.environ[ROOT]), SystemClock(), separate_gpu=separate_gpu)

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
    def __init__(self) -> None:
        super().__init__(FakeConfig(pool="gpu:0") if GPU in os.environ else None)

    def load(self, model: ModelRef, budgets: Bytes) -> ModelInfo:
        with (Path(os.environ[ROOT]) / LOADS).open("a") as file:
            print(f"start {model.alias}", file=file, flush=True)
            time.sleep(20 * float(os.environ.get(STEP, "0")))
            info = super().load(model, budgets)
            print(f"end {model.alias}", file=file, flush=True)
        return info

    def step(self, group: int, chunk_tokens: int) -> StepResult:
        time.sleep(float(os.environ.get(STEP, "0")))
        return super().step(group, chunk_tokens)


PLATFORM = PlatformPlugin("simulated", lambda: Availability(True), SharedPlatform)
BACKEND = BackendPlugin("simulated", lambda: Availability(True), PacedBackend)


class SimulatedCatalog:
    """One installed model. Its backend is not called "fake", so every rule for real ones holds."""

    entries = ()

    def __init__(self, platform: Platform) -> None:
        self._folder = platform.paths().models / "fake.simulated"
        file = self._folder / "model.safetensors"
        if not file.exists():
            self._folder.mkdir(parents=True, exist_ok=True)
            with file.open("wb") as weights:
                weights.truncate(FakeConfig().weights)  # Never written, so it takes no space.

    def resolve(self, alias: str, backend: str) -> ModelRef:
        if alias not in (ALIAS, OTHER_ALIAS):
            raise ApiError(ErrorCode.MODEL_NOT_FOUND, f"No {alias}. Run: engine pull {alias}")
        return ModelRef(alias, BACKEND.name, self._folder, "rev-1")

    def profile(self, alias: str) -> ModelProfile:
        # Enough text to fill the network buffers of a client that does not read.
        return ModelProfile(max_output_tokens=30_000)

    def installed(self) -> list[Installed]:
        return [Installed(ALIAS, BACKEND.name, FakeConfig().weights, True)]


def replace_machine() -> None:
    discovery.platforms = lambda package="": {PLATFORM.name: PLATFORM}
    discovery.backends = lambda package="": {BACKEND.name: BACKEND}
    wiring.catalog = SimulatedCatalog  # type: ignore[assignment]
    wiring.WORKER_COMMAND = (sys.executable, str(Path(__file__).resolve()), "worker")


if __name__ in ("__main__", "__mp_main__"):
    # Also in the child that measures memory, which imports this file under the second name.
    replace_machine()
if __name__ == "__main__":
    if sys.argv[1:] == ["worker"]:
        os._exit(
            serve(partial(SharedPlatform, separate_gpu=GPU in os.environ), {BACKEND.name: BACKEND})
        )
    main()
