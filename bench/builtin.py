"""The six built-in traces. The same seed always gives the same trace."""

import random
from collections.abc import Callable

from engine_app.contracts.enums import PressureLevel, ServiceClass

from .trace import After, Trace, TraceEvent, TraceRequest

_BACKGROUND = ServiceClass.BACKGROUND
_NORMAL = ServiceClass.NORMAL
_INTERACTIVE = ServiceClass.INTERACTIVE

QUESTIONS = 100
"""Interactive requests in one mixed run, from the benchmark rules in PRD section 13."""
REVIEW_EVERY_S = 60.0
"""In `mixed-reviews`. Its other sizes and the reasons are in docs/adr/0010-g1-decision.md."""


class _Builder:
    """Hands out prompt seeds and random gaps from one generator."""

    def __init__(self, seed: int) -> None:
        self.random = random.Random(seed)  # noqa: S311 - repeatable, not secret
        self.requests: list[TraceRequest] = []

    def add(
        self,
        id: str,
        service_class: ServiceClass,
        prompt: int,
        reply: int,
        *,
        at_s: float | None = None,
        after: After | None = None,
        client: str = "client",
    ) -> None:
        seed = self.random.getrandbits(32)
        self.requests.append(
            TraceRequest(id, service_class, prompt, reply, seed, client, at_s, after)
        )

    def questions(self, count: int, mean_gap_s: float) -> None:
        """Interactive questions with random gaps, starting at the review's first chunk."""
        delay = 0.0
        for i in range(count):
            after = After("review", "first_chunk", round(delay, 6))
            client = f"user-{i % 20:02}"
            self.add(f"question-{i:03}", _INTERACTIVE, 512, 64, after=after, client=client)
            delay += self.random.expovariate(1 / mean_gap_s)


def mixed(seed: int, mean_gap_s: float = 1.0) -> Trace:
    b = _Builder(seed)
    b.add("review", _BACKGROUND, 8192, 256, at_s=0.0, client="reviewer")
    b.questions(QUESTIONS, mean_gap_s)
    return Trace("mixed", "One long review and many short questions", seed, tuple(b.requests))


def mixed_reviews(seed: int, mean_gap_s: float = 15.0) -> Trace:
    """`mixed` with lighter questions, and a new review every minute until the last question.

    It replaced `mixed` in gate G1 after the first result.
    """
    b = _Builder(seed)
    # A generator of its own. The simulation in the decision record used the same arrivals.
    gaps = random.Random(seed)  # noqa: S311 - repeatable, not secret
    delays = [0.0]
    while len(delays) < QUESTIONS:
        delays.append(delays[-1] + gaps.expovariate(1 / mean_gap_s))
    for i in range(int(delays[-1] // REVIEW_EVERY_S) + 1):
        # The questions refer to the first one.
        id = f"review-{i:02}" if i else "review"
        b.add(id, _BACKGROUND, 4096, 256, at_s=i * REVIEW_EVERY_S, client="reviewer")
    for i, delay in enumerate(delays):
        after = After("review", "first_chunk", round(delay, 6))
        b.add(f"question-{i:03}", _INTERACTIVE, 256, 64, after=after, client=f"user-{i % 20:02}")
    return Trace("mixed-reviews", "Questions beside a review a minute", seed, tuple(b.requests))


def padding_heavy(seed: int, mean_gap_s: float = 1.0) -> Trace:
    b = _Builder(seed)
    b.add("long", _NORMAL, 8192, 256, at_s=0.0)
    for i in range(3):
        b.add(f"short-{i}", _NORMAL, 512, 256, at_s=0.0)
    return Trace("padding-heavy", "One long and three short prompts", seed, tuple(b.requests))


def uniform(seed: int, mean_gap_s: float = 1.0) -> Trace:
    b = _Builder(seed)
    for i in range(32):
        # Everything waits from the start, so throughput shows capacity, not the arrival rate.
        b.add(f"job-{i:02}", _NORMAL, 512, 64, at_s=0.0, client=f"group-{i // 4}")
    return Trace("uniform", "Eight groups of four equal short jobs", seed, tuple(b.requests))


def three_class(seed: int, mean_gap_s: float = 1.0) -> Trace:
    b = _Builder(seed)
    b.add("review", _BACKGROUND, 8192, 256, at_s=0.0, client="reviewer")
    for i in range(4):
        at_s = round(b.random.uniform(0, 4 * mean_gap_s), 6)
        b.add(f"chat-{i}", _NORMAL, 2048, 256, at_s=at_s, client=f"chat-{i}")
    b.questions(20, mean_gap_s)
    return Trace("three-class", "Review, chat and questions together", seed, tuple(b.requests))


def overload(seed: int, mean_gap_s: float = 1.0) -> Trace:
    b = _Builder(seed)
    b.add("review", _BACKGROUND, 8192, 256, at_s=0.0, client="reviewer")
    # Longer than any supported context, so it can never run.
    b.add("impossible", _NORMAL, 40_000, 256, at_s=0.0)
    for i in range(60):
        service_class = b.random.choice([_BACKGROUND, _NORMAL, _INTERACTIVE])
        prompt = b.random.choice([512, 1024, 2048, 4096])
        at_s = round(b.random.uniform(0, 8 * mean_gap_s), 6)
        client = f"client-{i % 10}"
        b.add(f"job-{i:02}", service_class, prompt, 128, at_s=at_s, client=client)
    # More than the queue holds, all at once.
    for i in range(40):
        client = f"burst-{i % 8}"
        b.add(f"burst-{i:02}", _NORMAL, 512, 128, at_s=mean_gap_s, client=client)

    def pressure(gaps: float, level: PressureLevel) -> TraceEvent:
        return TraceEvent("pressure", level=level, at_s=gaps * mean_gap_s)

    events = (
        TraceEvent("cancel", "review", after=After("review", "first_chunk", 0.05)),
        TraceEvent("cancel", "burst-20", at_s=1.01 * mean_gap_s),
        pressure(3, PressureLevel.CONSTRAINED),
        pressure(4, PressureLevel.NORMAL),
        pressure(5, PressureLevel.CRITICAL),
        pressure(6, PressureLevel.CONSTRAINED),
        pressure(7, PressureLevel.NORMAL),
    )
    description = "Too much work, one impossible request, cancellations and memory pressure"
    return Trace("overload", description, seed, tuple(b.requests), events)


BUILTIN: dict[str, Callable[[int, float], Trace]] = {
    "mixed": mixed,
    "mixed-reviews": mixed_reviews,
    "padding-heavy": padding_heavy,
    "uniform": uniform,
    "three-class": three_class,
    "overload": overload,
}
