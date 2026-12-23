"""Versioned traces: what arrives, when, and what goes wrong.

A trace holds sizes and seeds, never real prompts. An arrival may be given relative to
something that happens to another request. `resolve` measures that moment once and writes fixed
times, so every system under test replays exactly the same trace.
"""

import hashlib
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal

from pydantic import ValidationError

from engine_app.contracts.codec import from_json, to_json
from engine_app.contracts.enums import PressureLevel, ServiceClass

FORMAT_VERSION = 1

type Moment = Literal["first_chunk", "first_text", "finished"]


class TraceError(ValueError):
    """The trace is malformed or cannot be replayed."""


@dataclass(frozen=True, slots=True)
class After:
    """A time relative to a moment in the life of another request."""

    request: str
    moment: Moment
    delay_s: float = 0.0

    @property
    def key(self) -> str:
        return f"{self.request}:{self.moment}"


@dataclass(frozen=True, slots=True)
class TraceRequest:
    id: str
    service_class: ServiceClass
    prompt_tokens: int
    max_output_tokens: int
    """Every system writes exactly this many tokens. End tokens are ignored, see targets."""
    prompt_seed: int
    client: str = "client"
    at_s: float | None = None
    """Seconds from the start. None until `after` is resolved."""
    after: After | None = None


@dataclass(frozen=True, slots=True)
class TraceEvent:
    """A cancellation of one request, or a change of the memory pressure level."""

    kind: Literal["cancel", "pressure"]
    request: str | None = None
    level: PressureLevel | None = None
    at_s: float | None = None
    after: After | None = None


@dataclass(frozen=True, slots=True)
class Resolution:
    """Where relative times came from."""

    target: str
    simulated: bool
    moments: Mapping[str, float]


@dataclass(frozen=True, slots=True)
class Trace:
    name: str
    description: str
    seed: int
    requests: tuple[TraceRequest, ...]
    events: tuple[TraceEvent, ...] = ()
    resolution: Resolution | None = None
    format_version: int = field(default=FORMAT_VERSION)

    def __post_init__(self) -> None:
        if self.format_version != FORMAT_VERSION:
            raise TraceError(f"trace format {self.format_version} is not supported")
        by_id = {r.id: r for r in self.requests}
        if not by_id or len(by_id) != len(self.requests):
            raise TraceError("a trace needs requests with unique IDs")
        for r in self.requests:
            if r.prompt_tokens < 1 or r.max_output_tokens < 1:
                raise TraceError(f"{r.id} needs at least one prompt and one output token")
        for event in self.events:
            if event.kind == "cancel" and event.request not in by_id:
                raise TraceError("a cancel event names an unknown request")
            if event.kind == "pressure" and event.level is None:
                raise TraceError("a pressure event needs a level")
        for item in self.items:
            if item.at_s is None and item.after is None:
                raise TraceError("everything in a trace needs at_s or after")
            if item.at_s is not None and item.at_s < 0:
                raise TraceError("times cannot be negative")
            if item.after is not None:
                anchor = by_id.get(item.after.request)
                if anchor is None or anchor.after is not None:
                    raise TraceError("`after` must name a request with a fixed arrival")

    @property
    def items(self) -> tuple[TraceRequest | TraceEvent, ...]:
        return (*self.requests, *self.events)

    @property
    def is_resolved(self) -> bool:
        return all(item.at_s is not None for item in self.items)

    @property
    def digest(self) -> str:
        """SHA-256 of the whole trace, resolved times included."""
        canonical = json.dumps(json.loads(to_json(self)), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode()).hexdigest()


def resolve(
    trace: Trace, target: str, simulated: bool, probe: Callable[[Trace], Mapping[str, float]]
) -> Trace:
    """Replace relative times with measured ones.

    `probe` replays a trace that holds only the referenced requests and returns the time of
    every moment it saw, keyed like After.key.
    """
    if trace.is_resolved:
        return trace
    wanted = {i.after.key: i.after.request for i in trace.items if i.after}
    anchors = tuple(r for r in trace.requests if r.id in wanted.values())
    seen = probe(replace(trace, requests=anchors, events=()))
    if missing := sorted(wanted.keys() - seen.keys()):
        raise TraceError(f"the probe run never reached {', '.join(missing)}")
    moments = {key: seen[key] for key in sorted(wanted)}

    def fixed(at_s: float | None, after: After | None) -> float | None:
        return moments[after.key] + after.delay_s if after else at_s

    return replace(
        trace,
        requests=tuple(replace(r, at_s=fixed(r.at_s, r.after)) for r in trace.requests),
        events=tuple(replace(e, at_s=fixed(e.at_s, e.after)) for e in trace.events),
        resolution=Resolution(target, simulated, moments),
    )


def save(trace: Trace, path: Path) -> None:
    text = json.dumps(json.loads(to_json(trace)), indent=2, sort_keys=True) + "\n"
    path.write_text(text, encoding="utf-8")


def load(path: Path) -> Trace:
    try:
        return from_json(Trace, path.read_bytes())
    except ValidationError as error:
        first = error.errors()[0]
        raise TraceError(f"not a valid trace: {first['msg']}") from error
