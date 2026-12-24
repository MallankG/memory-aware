"""TEST ONLY. The real worker program with a backend or platform that misbehaves.

Run as `python child.py NAME`.
"""

import asyncio
import os
import sys
import threading
import time
from collections.abc import AsyncIterator, Callable, Sequence
from functools import partial
from pathlib import Path
from typing import Literal, Never

from engine_app import discovery
from engine_app.backends.fake.backend import FakeBackend, FakeConfig
from engine_app.backends.fake.tokenizer import FakeTokenizer
from engine_app.contracts.backend import Availability, BackendPlugin, ModelInfo, StepResult
from engine_app.contracts.enums import PressureLevel, WorkerState
from engine_app.contracts.errors import BackendError, DeviceLost
from engine_app.contracts.memory import Bytes
from engine_app.contracts.messages import Hello, State, encode
from engine_app.contracts.platform import PressureEvent
from engine_app.contracts.requests import ChatMessage, ModelRef
from engine_app.platforms.common.system_clock import SystemClock
from engine_app.platforms.fake.platform import FakePlatform
from engine_app.worker.__main__ import find_platform, serve


class Noisy(FakeBackend):
    """Prints like a model library, from Python and from below it."""

    def load(self, model: ModelRef, budgets: Bytes) -> ModelInfo:
        print("loading weights")
        os.write(1, b"native library output\n")
        return super().load(model, budgets)


class LosesDevice(FakeBackend):
    """Works for a while, then the device is gone."""

    def step(self, group: int, chunk_tokens: int) -> StepResult:
        if self.steps > 50:
            raise DeviceLost("gone")
        return super().step(group, chunk_tokens)


class LosesDeviceUnderLoad(LosesDevice):
    """Keeps the device until the worker has read four requests.

    The worker cannot answer a request that is still in the pipe. The gateway does that.
    """

    def __init__(self) -> None:
        super().__init__()
        self.read = threading.Semaphore(0)

    def tokenizer(self) -> FakeTokenizer:
        return CountingTokenizer(self.read)

    def step(self, group: int, chunk_tokens: int) -> StepResult:
        if self.steps > 50:
            for _ in range(4):
                self.read.acquire()
        return super().step(group, chunk_tokens)


class CountingTokenizer(FakeTokenizer):
    def __init__(self, count: threading.Semaphore) -> None:
        self._count = count

    def render(self, messages: Sequence[ChatMessage]) -> list[int]:
        if messages[0].content != "Hello":  # The prompt that warms up the model.
            self._count.release()
        return super().render(messages)


class Stuck(FakeBackend):
    """The first step of a request never returns."""

    def step(self, group: int, chunk_tokens: int) -> StepResult:
        if group > 0:
            threading.Event().wait()
        return super().step(group, chunk_tokens)


class Broken(FakeBackend):
    def load(self, model: ModelRef, budgets: Bytes) -> ModelInfo:
        raise BackendError(f"cannot parse {model.path}")


class Crashing(FakeBackend):
    def load(self, model: ModelRef, budgets: Bytes) -> ModelInfo:
        os._exit(9)


class SlowToLoad(FakeBackend):
    def load(self, model: ModelRef, budgets: Bytes) -> ModelInfo:
        time.sleep(60)
        return super().load(model, budgets)


class Sensor(FakePlatform):
    """A native signal that works for one second and then stops for good."""

    @property
    def pressure_source(self) -> Literal["native", "estimated"]:
        return "native"

    async def pressure_events(self) -> AsyncIterator[PressureEvent]:
        for _ in range(4):
            yield PressureEvent(self.clock.monotonic(), PressureLevel.NORMAL)
            await asyncio.sleep(0.25)
        await asyncio.Event().wait()


BACKENDS: dict[str, Callable[[], FakeBackend]] = {
    "noisy": Noisy,
    "loses-device": LosesDevice,
    "loses-device-under-load": LosesDeviceUnderLoad,
    "stuck": Stuck,
    "broken": Broken,
    "crashing": Crashing,
    "slow-to-load": SlowToLoad,
    "gpu": partial(FakeBackend, FakeConfig(layout="cells", pool="gpu:0")),
}


def other_version() -> Never:
    os.write(1, encode(Hello(protocol_version=2)) + encode(State(state=WorkerState.STARTING)))
    sys.stdin.buffer.read()
    os._exit(2)


def main(arguments: Sequence[str]) -> int:
    name = arguments[0]
    if name == "other-version":
        other_version()
    if name == "sensor":
        return serve(lambda: partial(Sensor, Path("unused"), SystemClock()))
    if name == "real":
        # Every rule for a real backend applies, because it is not called "fake".
        plugin = BackendPlugin("real", lambda: Availability(True), FakeBackend)
        return serve(lambda: find_platform("fake"), {"real": plugin})
    plugin = BackendPlugin("fake", lambda: Availability(True), BACKENDS[name])
    return serve(lambda: find_platform("fake"), {**discovery.backends(), "fake": plugin})


if __name__ == "__main__":
    os._exit(main(sys.argv[1:]))
