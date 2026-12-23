"""What a system under test has to do, and what it reports.

An adapter needs `prepare`, `run` and `close`. A typical `run` is:

    schedule = Schedule(self.trace)
    while True:
        for action in schedule.due(clock.now()):
            ...submit, cancel or change pressure...
        if engine_has_work:
            ...run one step and pass what happened to the recorder...
        elif schedule.next_at is None:
            return
        else:
            clock.wait_until(schedule.next_at)

The recorder stamps events with the benchmark clock. An adapter never computes a metric.
"""

import hashlib
import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Literal, Protocol

from engine_app.contracts.backend import BackendMemory, ModelBackend, RowSpec
from engine_app.contracts.enums import ServiceClass
from engine_app.contracts.memory import GroupShape
from engine_app.contracts.requests import ChatMessage

from .timing import BenchClock
from .trace import Moment, Trace, TraceError, TraceEvent, TraceRequest

type Outcome = Literal["finished", "failed", "rejected", "canceled", "expired", "missing"]
type Setting = str | int | float | bool | None


@dataclass(frozen=True, slots=True)
class RequestRecord:
    """Raw facts about one request. Times are seconds from the start of the run."""

    id: str
    service_class: ServiceClass
    prompt_tokens: int
    max_output_tokens: int
    scheduled_s: float
    """When the trace says it arrives. Waiting is counted from here."""
    submitted_s: float | None = None
    """When the system took it, which is later if a step was running."""
    admitted_s: float | None = None
    first_chunk_s: float | None = None
    """End of the step that processed its first prompt tokens."""
    first_text_s: float | None = None
    """First text that is not empty."""
    ended_s: float | None = None
    outcome: Outcome = "missing"
    """Stays "missing" if the system never said how it ended."""
    reason: str = ""
    output_tokens: int = 0


@dataclass(frozen=True, slots=True)
class MemorySample:
    at_s: float
    active: Mapping[str, int]
    pooled: Mapping[str, int]
    peak: Mapping[str, int]
    """Highest active memory since the previous sample."""


@dataclass(frozen=True, slots=True)
class LayoutSample:
    """Reserved cache positions from this moment until the next sample."""

    at_s: float
    reserved: int
    padded: int


class Recorder:
    """Collects events. The first final event of a request wins, later ones are ignored."""

    def __init__(self, trace: Trace, clock: BenchClock) -> None:
        self._clock = clock
        self._records = {
            r.id: RequestRecord(
                r.id, r.service_class, r.prompt_tokens, r.max_output_tokens, _time(r)
            )
            for r in trace.requests
        }
        self.memory_samples: list[MemorySample] = []
        self.layout_samples: list[LayoutSample] = []
        self.allocation_failures = 0

    @property
    def records(self) -> tuple[RequestRecord, ...]:
        return tuple(self._records.values())

    def submitted(self, id: str) -> None:
        if self._records[id].submitted_s is None:
            self._records[id] = replace(self._records[id], submitted_s=self._clock.now())

    def admitted(self, id: str, at_s: float | None = None) -> None:
        if self._records[id].admitted_s is None:
            at_s = self._clock.now() if at_s is None else at_s
            self._records[id] = replace(self._records[id], admitted_s=at_s)

    def first_chunk(self, id: str) -> None:
        if self._records[id].first_chunk_s is None:
            self._records[id] = replace(self._records[id], first_chunk_s=self._clock.now())

    def output(self, id: str, tokens: int, text: str) -> None:
        """New reply tokens, and the text they completed. The text itself is not kept."""
        record = self._records[id]
        if record.outcome != "missing":
            return
        first = record.first_text_s
        if first is None and text:
            first = self._clock.now()
        self._records[id] = replace(
            record, output_tokens=record.output_tokens + tokens, first_text_s=first
        )

    def ended(self, id: str, outcome: Outcome, reason: str = "") -> None:
        """`reason` is a code, such as a ReasonCode. Never put text or paths in it."""
        record = self._records[id]
        if record.outcome == "missing":
            self._records[id] = replace(
                record, outcome=outcome, reason=str(reason), ended_s=self._clock.now()
            )

    def allocation_failed(self) -> None:
        """Call for every refused allocation, even if the system recovered from it."""
        self.allocation_failures += 1

    def memory(self, m: BackendMemory) -> None:
        """Pass every measure() result, because each one resets the peak."""
        self.memory_samples.append(
            MemorySample(self._clock.now(), dict(m.active), dict(m.pooled), dict(m.peak))
        )

    def layout(self, groups: Sequence[GroupShape], block_tokens: int, dense: bool = True) -> None:
        """Call when the set of active rows changes. `groups` holds admitted, unfinished rows."""
        reserved = used = 0
        for group in groups:
            sizes = [-(-row.positions // block_tokens) * block_tokens for row in group.rows]
            used += sum(sizes)
            reserved += len(sizes) * max(sizes, default=0) if dense else sum(sizes)
        self.layout_samples.append(LayoutSample(self._clock.now(), reserved, reserved - used))


class Target(Protocol):
    """One system under test. Used by one thread for one replay."""

    def prepare(self, trace: Trace) -> None:
        """Load the model, build all prompts and warm up. Not timed."""
        ...

    def settings(self) -> Mapping[str, Setting]:
        """Limits and sizes worth recording. No paths."""
        ...

    @property
    def prompt_digest(self) -> str:
        """`digest_prompts` of the prompts used, to prove every system read the same input."""
        ...

    def run(self, clock: BenchClock, recorder: Recorder) -> None:
        """Replay the prepared trace and return when nothing is left to do."""
        ...

    def close(self) -> None: ...


class Schedule:
    """Hands out requests and events when their time comes."""

    def __init__(self, trace: Trace) -> None:
        if not trace.is_resolved:
            raise TraceError("resolve the trace before replaying it")
        # Stable: at the same time, requests come before events and keep the trace order.
        self._items: list[TraceRequest | TraceEvent] = list(trace.items)
        self._items.sort(key=_time)
        self._next = 0

    @property
    def next_at(self) -> float | None:
        return _time(self._items[self._next]) if self._next < len(self._items) else None

    def due(self, now: float) -> list[TraceRequest | TraceEvent]:
        start = self._next
        while self.next_at is not None and self.next_at <= now:
            self._next += 1
        return self._items[start : self._next]


def _time(item: TraceRequest | TraceEvent) -> float:
    if item.at_s is None:
        raise TraceError("resolve the trace before replaying it")
    return item.at_s


_WORDS = ("review", "this", "function", "and", "list", "tests", "for", "empty", "large", "input")
_TAIL = 16


def build_prompt(
    request: TraceRequest, render: Callable[[Sequence[ChatMessage]], Sequence[int]]
) -> tuple[int, ...]:
    """Synthetic text of exactly `prompt_tokens` tokens, chat template included."""
    words = random.Random(request.prompt_seed)  # noqa: S311 - repeatable, not secret
    text: list[str] = []
    tokens: list[int] = []
    want = request.prompt_tokens
    while len(tokens) < want:
        text += words.choices(_WORDS, k=max(16, want - len(tokens)))
        before, tokens = len(tokens), list(render([ChatMessage("user", " ".join(text))]))
        if len(tokens) <= before:
            raise TraceError("the tokenizer ignores the text of a prompt")
    # Cut from the middle, so the start and the reply marker of the template survive.
    tail = min(_TAIL, want // 2)
    return tuple(tokens[: want - tail] + tokens[len(tokens) - tail :])


def digest_prompts(prompts: Mapping[str, Sequence[int]]) -> str:
    sha = hashlib.sha256()
    for id in sorted(prompts):
        sha.update(f"{id}:{','.join(map(str, prompts[id]))};".encode())
    return sha.hexdigest()


def warm_up(backend: ModelBackend, prompt: Sequence[int], chunk_tokens: int) -> None:
    """Run one short request, so the first timed step is like the others."""
    backend.create_group(0)
    backend.add_row(0, RowSpec("warm-up", tuple(prompt[:64]), 4))
    while backend.step(0, chunk_tokens).rows:
        pass
    backend.destroy_group(0)
    backend.synchronize()
    backend.release_unused()


def moments(records: Sequence[RequestRecord]) -> dict[str, float]:
    """Times that a trace can refer to, keyed like After.key."""
    found: dict[str, float] = {}

    def note(id: str, moment: Moment, at_s: float | None) -> None:
        if at_s is not None:
            found[f"{id}:{moment}"] = at_s

    for r in records:
        note(r.id, "first_chunk", r.first_chunk_s)
        note(r.id, "first_text", r.first_text_s)
        note(r.id, "finished", r.ended_s if r.outcome == "finished" else None)
    return found
