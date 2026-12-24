"""How long one scheduling decision takes with 64 running and 1,000 waiting requests.

Run `python -m bench.load.decisions`. The model and the platform are simulated and take no time
themselves, so this measures only the engine. The number depends on the machine and on what else
runs there. For gate G4 it has to come from the computer the service is meant for.
"""

import argparse
import gc
import json
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass

from bench.load.states import ACTIVE, WAITING, Loaded, loaded_engine
from engine_app.contracts.messages import PreviewBudget, Reply
from engine_app.engine import controls
from engine_app.policy import pricing

LIMIT_MS = 5.0
"""Gate G4: 99 of 100 decisions take at most this long."""
DECISIONS = 6000
STEPS = 300
"""At most this many from one engine, so that there are at least twenty different ones."""
SPARE = 8
"""Engines start with more rows than the gate asks for, because some end before others start. They
also start with more waiting requests, because an arrival counts only after the next step began."""
FIRST_STATES = 40
FIRST_SEED = 100_000


@dataclass(frozen=True, slots=True)
class Times:
    """Milliseconds."""

    count: int
    p50: float
    p99: float
    max: float


@dataclass(frozen=True, slots=True)
class Result:
    active: int
    waiting: int
    """Every measured decision had at least this many running and waiting requests."""
    engines: int
    decisions: Times
    """Of running engines, including the first decision of each. This is the number of the gate."""
    first: Times
    """With nothing remembered: after a start, under any pressure and with a new price table."""
    status: Times
    """The status report. It also holds up the next step."""
    budget: Times
    """The check whether a lower budget is safe."""

    @property
    def passed(self) -> bool:
        return self.decisions.p99 <= LIMIT_MS


def times(seconds: Sequence[float]) -> Times:
    """The p99 is the smallest time that at least 99 of 100 do not exceed."""
    ordered = sorted(seconds)

    def percentile(percent: int) -> float:
        return round(ordered[max(0, -(-len(ordered) * percent // 100) - 1)] * 1000, 3)

    return Times(len(ordered), percentile(50), percentile(99), round(ordered[-1] * 1000, 3))


def measure(
    decisions: int = DECISIONS,
    first_states: int = FIRST_STATES,
    active: int = ACTIVE,
    waiting: int = WAITING,
    say: Callable[[str], None] = lambda _: None,
) -> Result:
    """Each engine works until it has fewer rows than asked for. Then the next one starts."""
    taken: list[float] = []
    status: list[float] = []
    budget: list[float] = []
    engines = 0
    while len(taken) < decisions:
        pricing.forget()
        loaded = loaded_engine(engines, active + SPARE, waiting + SPARE, calm=True)
        gc.collect()  # What setting up left behind is not work of the engine.
        for step in range(STEPS):
            running, waits = loaded.counts()
            if running < active or waits < waiting:
                break
            loaded.tick()
            taken.append(loaded.engine.decision_s[-1])
            if step % 10 == 0:
                status.append(_status_s(loaded))
                budget.append(_budget_s(loaded))
        engines += 1
        say(f"{len(taken)} decisions of {engines} engines")

    first: list[float] = []
    for seed in range(first_states):
        loaded = loaded_engine(FIRST_SEED + seed, active, waiting)
        gc.collect()
        pricing.forget()
        loaded.engine._decide(())
        first += loaded.engine.decision_s
    return Result(
        active, waiting, engines, times(taken), times(first), times(status), times(budget)
    )


def _status_s(loaded: Loaded) -> float:
    started = time.perf_counter()
    loaded.engine.report()
    return time.perf_counter() - started


def _budget_s(loaded: Loaded) -> float:
    """A slightly lower budget for every pool, answered as between two steps."""
    engine = loaded.engine
    lower = {pool: fact.budget * 99 // 100 for pool, fact in engine._watch.idle_facts().items()}
    command = PreviewBudget(call_id="measure", generation=engine._generation, budgets=lower)
    replies: list[Reply] = []
    started = time.perf_counter()
    controls.answer(engine, command, replies.append)
    return time.perf_counter() - started


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decisions", type=int, default=DECISIONS)
    result = measure(parser.parse_args().decisions, say=print)
    print(json.dumps(asdict(result), indent=2))
    print(f"p99 of {result.decisions.p99} ms against a limit of {LIMIT_MS} ms")


if __name__ == "__main__":
    main()
