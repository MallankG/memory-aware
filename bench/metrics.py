"""Numbers computed from raw records.

Percentiles use the nearest-rank method: sort n values and take the one at position
ceil(p * n / 100), counted from 1. No interpolation, so a percentile is always a value that
was measured.

Only a finished request with text has a time to first text. Every other request counts as
infinitely slow, so a failure can push a percentile up but never down. A percentile that lands
on such a request is None.
"""

import itertools
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

from .target import LayoutSample, MemorySample, Outcome, RequestRecord, Setting

OUTCOMES: tuple[Outcome, ...] = (
    "finished",
    "failed",
    "rejected",
    "canceled",
    "expired",
    "missing",
)


@dataclass(frozen=True, slots=True)
class RunResult:
    """Raw values of one replay by one system."""

    target: str
    run: int
    simulated: bool
    requests: tuple[RequestRecord, ...]
    memory: tuple[MemorySample, ...] = ()
    layout: tuple[LayoutSample, ...] = ()
    allocation_failures: int = 0
    prompt_digest: str = ""
    settings: Mapping[str, Setting] = field(default_factory=dict)
    error: str = ""
    """Set when the replay itself broke, for example because its process died."""


@dataclass(frozen=True, slots=True)
class Metrics:
    target: str
    run: int
    outcomes: Mapping[str, int]
    allocation_failures: int
    values: Mapping[str, float | None]
    """Flat, so runs can be paired by name. None means it could not be measured.

    - ttft_p50_s.CLASS, ttft_p95_s.CLASS: scheduled arrival to first text, queueing included
    - output_tokens_per_s: reply tokens of finished requests over the whole trace
    - peak_bytes.POOL: highest active memory
    - padding_share: reserved position-seconds lost to rows of unequal length
    - completion_s.CLASS: slowest arrival to end in the class, only if all of it finished
    """


def percentile(values: Iterable[float], p: int) -> float | None:
    """Nearest rank. None for no values or an infinite result."""
    ordered = sorted(values)
    if not ordered:
        return None
    if not 0 < p <= 100:
        raise ValueError("p must be from 1 to 100")
    value = ordered[-(-p * len(ordered) // 100) - 1]
    return None if math.isinf(value) else value


def first_text_wait(r: RequestRecord) -> float:
    if r.outcome != "finished" or r.first_text_s is None:
        return math.inf
    return r.first_text_s - r.scheduled_s


def completion(r: RequestRecord) -> float:
    if r.outcome != "finished" or r.ended_s is None:
        return math.inf
    return r.ended_s - r.scheduled_s


def measure(result: RunResult) -> Metrics:
    values: dict[str, float | None] = {}
    for name in sorted({r.service_class for r in result.requests}):
        rows = [r for r in result.requests if r.service_class == name]
        waits = [first_text_wait(r) for r in rows]
        values[f"ttft_p50_s.{name}"] = percentile(waits, 50)
        values[f"ttft_p95_s.{name}"] = percentile(waits, 95)
        values[f"completion_s.{name}"] = percentile([completion(r) for r in rows], 100)
    values["output_tokens_per_s"] = _throughput(result.requests)
    values["padding_share"] = _padding(result)
    for pool in sorted({pool for sample in result.memory for pool in sample.peak}):
        values[f"peak_bytes.{pool}"] = max(s.peak.get(pool, 0) for s in result.memory)
    outcomes: dict[str, int] = {o: sum(r.outcome == o for r in result.requests) for o in OUTCOMES}
    return Metrics(result.target, result.run, outcomes, result.allocation_failures, values)


def _throughput(requests: Sequence[RequestRecord]) -> float | None:
    ends = [r.ended_s for r in requests if r.ended_s is not None]
    span = max(ends, default=0.0) - min(r.scheduled_s for r in requests)
    tokens = sum(r.output_tokens for r in requests if r.outcome == "finished")
    return tokens / span if span > 0 else None


def _padding(result: RunResult) -> float | None:
    reserved = padded = 0.0
    for sample, following in itertools.pairwise(result.layout):
        seconds = following.at_s - sample.at_s
        reserved += sample.reserved * seconds
        padded += sample.padded * seconds
    return padded / reserved if reserved else None
