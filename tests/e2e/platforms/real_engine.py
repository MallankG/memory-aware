"""The `engine` command on the real platform of this computer, with a real backend.

    python real_engine.py serve fake --port 9100
    python real_engine.py worker

Everything is the product, except what a test must not leave to chance:

- the user's folders are below ENGINE_FAKE_ROOT, so no real key or setting is touched
- a word in the file `pressure` replaces the pressure level that the system reports
- without ENGINE_E2E_MODEL, the model is a tiny random one for llama.cpp, on the CPU, and
  every step takes at least ENGINE_FAKE_STEP_S

With ENGINE_E2E_MODEL, backend, catalog and GPU are those of the product. ENGINE_E2E_MODELS then
names the folder with the installed models.
"""

import asyncio
import os
import sys
import time
from collections.abc import AsyncIterator
from contextlib import aclosing
from pathlib import Path
from typing import Any, Literal, cast

if __name__ in ("__main__", "__mp_main__"):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import psutil
from backends.llamacpp.tiny_gguf import SPECIAL, write_gguf
from e2e.fake_engine import ALIAS, LEVELS, OTHER_ALIAS, PRESSURE_FILE, ROOT, STEP

from engine_app import discovery
from engine_app.backends.llamacpp.plugin import PLUGIN as LLAMACPP
from engine_app.catalog.store import Installed
from engine_app.cli import wiring
from engine_app.cli.main import main
from engine_app.contracts.backend import Availability, BackendPlugin, ModelBackend
from engine_app.contracts.enums import PressureLevel
from engine_app.contracts.errors import ApiError, ErrorCode
from engine_app.contracts.platform import AppPaths, Platform, PlatformPlugin, PressureEvent
from engine_app.contracts.requests import ModelProfile, ModelRef
from engine_app.worker.__main__ import serve

MODELS = "ENGINE_E2E_MODELS"
REAL_MODEL = os.environ.get("ENGINE_E2E_MODEL")
CONTEXT = 9_216
"""Room for the review of 8,192 tokens and its reply."""
SEED = 13
"""Of the seeds 11 to 18, this one decides most clearly between tokens. In the reply to the review,
the best token always leads by at least 0.079. Grouping rows changes scores by up to 0.0005, see
ADR 0016, so the text of the review must not depend on what else runs, on any system."""


def real_platform() -> PlatformPlugin:
    """The one that fits this system. Raises LookupError with the reasons if none does."""
    reasons = []
    for name, plugin in FOUND.items():
        if name == "fake":
            continue
        if (found := plugin.probe()).ok:
            return plugin
        reasons.append(f"{name}: {found.reason}")
    raise LookupError("; ".join(reasons))


FOUND = discovery.platforms()


class SteeredPlatform:
    """The real platform. Only the user's folders and simulated pressure are added."""

    def __init__(self, *, separate_gpu: bool = False) -> None:
        self._real = real_platform().create(separate_gpu=separate_gpu)
        self._root = Path(os.environ[ROOT])

    def __getattr__(self, name: str) -> Any:
        return getattr(self._real, name)

    @property
    def pressure_source(self) -> Literal["native", "estimated"]:
        # A simulated signal is one the engine must listen to, also where the system has none.
        return "native"

    def _simulated(self) -> PressureLevel | None:
        word = (self._root / PRESSURE_FILE).read_text()
        return None if word == "normal" else LEVELS[word]

    async def pressure_events(self) -> AsyncIterator[PressureEvent]:
        """The real events at their real times, with a worse level if one is simulated."""
        if self._real.pressure_source == "native":
            async with aclosing(cast(Any, self._real.pressure_events())) as events:
                async for event in events:
                    yield PressureEvent(event.at, self._simulated() or event.level)
            return
        while True:
            yield PressureEvent(time.monotonic(), self._simulated() or PressureLevel.NORMAL)
            await asyncio.sleep(0.2)

    def paths(self) -> AppPaths:
        models = os.environ.get(MODELS)
        return AppPaths(
            self._root / "config",
            self._root / "data",
            Path(models) if models else self._root / "models",
            self._root / "logs",
        )


def create_platform(*, separate_gpu: bool = False) -> Platform:
    return cast(Platform, SteeredPlatform(separate_gpu=separate_gpu))


def create_backend() -> ModelBackend:
    """llama.cpp on the CPU, with a pause in every step so that work overlaps."""
    from engine_app.backends.llamacpp import native
    from engine_app.backends.llamacpp.backend import LlamaCppBackend

    native.cuda_device = lambda: None
    # Gives one compute thread. More would wait for each other and be many times slower on a
    # busy test machine.
    psutil.cpu_count = lambda logical=True: 1

    class PacedBackend(LlamaCppBackend):
        def step(self, group: int, chunk_tokens: int) -> Any:
            time.sleep(float(os.environ.get(STEP, "0")))
            return super().step(group, chunk_tokens)

    return PacedBackend()


def probe_backend() -> Availability:
    """Installed is enough here. A GPU is never used, so it must not be named either."""
    found = LLAMACPP.probe()
    return Availability(True, "tiny model on the CPU") if found.ok else found


PLATFORM = PlatformPlugin("steered", lambda: real_platform().probe(), create_platform)
TINY = {"llamacpp": BackendPlugin("llamacpp", probe_backend, create_backend)}


class TinyCatalog:
    """One installed model file, made on this computer."""

    entries = ()

    def __init__(self, platform: Platform) -> None:
        self._file = platform.paths().models / "tiny" / "tiny.gguf"
        if not self._file.exists():
            self._file.parent.mkdir(parents=True, exist_ok=True)
            part = self._file.with_suffix(f".{os.getpid()}.part")
            # Never says the end token, so that every reply is as long as the test asks for.
            silent = range(256, 256 + len(SPECIAL))
            write_gguf(part, silent=silent, seed=SEED, context_length=CONTEXT, block_count=1)
            part.replace(self._file)

    def resolve(self, alias: str, backend: str) -> ModelRef:
        if alias not in (ALIAS, OTHER_ALIAS):
            raise ApiError(ErrorCode.MODEL_NOT_FOUND, f"No {alias}. Run: engine pull {alias}")
        return ModelRef(alias, "llamacpp", self._file, f"tiny-{SEED}")

    def profile(self, alias: str) -> ModelProfile:
        return ModelProfile(max_output_tokens=4096)

    def installed(self) -> list[Installed]:
        return [Installed(ALIAS, "llamacpp", self._file.stat().st_size, True)]


def prepare_machine() -> None:
    discovery.platforms = lambda package="": {"steered": PLATFORM}
    wiring.WORKER_COMMAND = (sys.executable, str(Path(__file__).resolve()), "worker")
    if REAL_MODEL is None:
        discovery.backends = lambda package="": TINY
        wiring.catalog = TinyCatalog  # type: ignore[assignment]


if __name__ in ("__main__", "__mp_main__"):
    # Also in the child that measures memory, which imports this file under the second name.
    prepare_machine()
if __name__ == "__main__":
    if sys.argv[1:] == ["worker"]:
        os._exit(serve(lambda: create_platform))
    main()
