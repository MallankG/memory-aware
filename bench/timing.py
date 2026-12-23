"""Real time for real models, simulated time for the fake backend."""

import time
from dataclasses import dataclass
from typing import Any, Protocol, cast

from engine_app.contracts.backend import GroupId, ModelBackend, StepResult


class BenchClock(Protocol):
    @property
    def simulated(self) -> bool: ...

    def start(self) -> None:
        """Make now() count from here."""
        ...

    def now(self) -> float:
        """Seconds since start()."""
        ...

    def wait_until(self, at_s: float) -> None: ...

    def charge(self, prompt_tokens: int, output_tokens: int) -> None:
        """Add the cost of one model step. Does nothing in real time."""
        ...


class RealClock:
    simulated = False

    def __init__(self) -> None:
        self._start = time.perf_counter()

    def start(self) -> None:
        self._start = time.perf_counter()

    def now(self) -> float:
        return time.perf_counter() - self._start

    def wait_until(self, at_s: float) -> None:
        while (left := at_s - self.now()) > 0:
            time.sleep(left)

    def charge(self, prompt_tokens: int, output_tokens: int) -> None:
        pass


@dataclass(frozen=True, slots=True)
class StepCost:
    """Invented seconds per model step. Not fitted to any machine."""

    step_s: float = 0.010
    prompt_token_s: float = 0.0005
    output_token_s: float = 0.001


class VirtualClock:
    """Moves only when a step is charged or something waits."""

    simulated = True

    def __init__(self, cost: StepCost | None = None) -> None:
        self.cost = cost or StepCost()
        self._now = 0.0

    def start(self) -> None:
        self._now = 0.0

    def now(self) -> float:
        return self._now

    def wait_until(self, at_s: float) -> None:
        self._now = max(self._now, at_s)

    def charge(self, prompt_tokens: int, output_tokens: int) -> None:
        c = self.cost
        self._now += c.step_s + prompt_tokens * c.prompt_token_s + output_tokens * c.output_token_s


class _Charged:
    def __init__(self, backend: ModelBackend, clock: BenchClock) -> None:
        self._backend = backend
        self._clock = clock

    def __getattr__(self, name: str) -> Any:
        return getattr(self._backend, name)

    def step(self, group: GroupId, chunk_tokens: int) -> StepResult:
        result = self._backend.step(group, chunk_tokens)
        self._clock.charge(
            sum(r.prompt_consumed for r in result.rows), sum(len(r.tokens) for r in result.rows)
        )
        return result


def charged(backend: ModelBackend, clock: BenchClock) -> ModelBackend:
    """The same backend, with every step charged to the clock.

    Anything that drives a backend gets simulated time this way without knowing about it.
    """
    return cast(ModelBackend, _Charged(backend, clock))
