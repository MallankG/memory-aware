"""Counts what happens to requests. Lives in the gateway, so a worker restart resets nothing.

`observe(app)` connects it. No other package has to call anything:
- the request registry is wrapped, because every request event passes through it once
- the handler that answers ApiError is wrapped, to count errors by code
"""

from collections import OrderedDict, deque
from collections.abc import Sequence
from dataclasses import dataclass, replace
from inspect import isawaitable
from typing import Any

from fastapi import FastAPI, Request
from prometheus_client import CollectorRegistry, Counter, Histogram
from starlette.responses import Response

from engine_app.contracts.enums import ReasonCode, RequestState, ServiceClass
from engine_app.contracts.errors import ApiError, ErrorCode
from engine_app.contracts.gateway import Principal, RequestRecord, RequestRegistry
from engine_app.contracts.messages import Admitted, Delta, Failed, Finished, Queued, RequestEvent
from engine_app.contracts.platform import Clock
from engine_app.gateway.metrics.labels import NONE, amount, every, known, optional
from engine_app.gateway.metrics.status import StatusSource

RECENT_DECISIONS = 100
RECENT_ERRORS = 50
MAX_TRACKED = 10_000
"""Far above what the queue and the engine hold. Only requests that never end reach it."""

SECONDS = (0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120, 300, 600, 1800)


@dataclass(frozen=True, slots=True)
class Noted:
    """One entry of the recent history. Every text in it comes from a closed set."""

    at: float
    service_class: str
    what: str
    reason: str
    code: str


@dataclass(slots=True)
class _Tracked:
    """What was already counted for one open request."""

    reason: ReasonCode | None = None
    admitted: bool = False
    first_text: bool = False
    tokens: int = 0


class Recorder:
    def __init__(self, clock: Clock) -> None:
        self._clock = clock
        self._open: OrderedDict[str, _Tracked] = OrderedDict()
        self.decisions: deque[Noted] = deque(maxlen=RECENT_DECISIONS)
        self.errors: deque[Noted] = deque(maxlen=RECENT_ERRORS)
        # Apart from the others, so that a flood of bad keys cannot push out real failures.
        self.api_errors: deque[Noted] = deque(maxlen=RECENT_ERRORS)

        # One registry per app. The global one would mix several apps and add process data.
        self.registry = CollectorRegistry()
        by_class = ("class",)

        def counter(name: str, text: str, labels: Sequence[str] = by_class) -> Counter:
            return Counter(name, text, labels, registry=self.registry)

        def histogram(name: str, text: str, labels: Sequence[str] = by_class) -> Histogram:
            return Histogram(name, text, labels, registry=self.registry, buckets=SECONDS)

        self.received = counter("engine_requests_received", "Requests that were opened.")
        self.admitted = counter(
            "engine_requests_admitted", "Requests that started.", ("class", "reason")
        )
        self.delayed = counter(
            "engine_requests_delayed",
            "Reasons to wait, counted once per change of reason.",
            ("class", "reason"),
        )
        self.ended = counter(
            "engine_requests_ended",
            "Requests that ended, by outcome and reason.",
            ("class", "outcome", "reason"),
        )
        self.api_error_count = counter(
            "engine_api_errors", "Errors answered over HTTP, by error code.", ("code",)
        )
        self.prompt_tokens = counter("engine_prompt_tokens", "Prompt tokens of started requests.")
        self.completion_tokens = counter("engine_completion_tokens", "Tokens generated.")
        self.queue_wait = histogram(
            "engine_queue_wait_seconds",
            "Time in the queue, until the request started or gave up.",
            ("class", "outcome"),
        )
        self.first_text = histogram(
            "engine_first_text_seconds", "Time from arrival to the first text."
        )
        self.completion = histogram(
            "engine_completion_seconds", "Time from arrival to the end of a completed request."
        )
        # Start at zero, or the first increase after a gateway start would be invisible.
        for name in every(ServiceClass):
            for metric in (self.received, self.prompt_tokens, self.completion_tokens):
                metric.labels(name)
            for timer in (self.first_text, self.completion):
                timer.labels(name)
            for outcome in ("admitted", "ended"):
                self.queue_wait.labels(name, outcome)

    def opened(self, record: RequestRecord) -> None:
        self.received.labels(known(ServiceClass, record.service_class)).inc()
        self._open[record.id] = _Tracked()
        if len(self._open) > MAX_TRACKED:
            self._open.popitem(last=False)

    def event(self, record: RequestRecord, event: RequestEvent) -> None:
        """Count one event. `record` is the request after that event."""
        seen = self._open.get(record.id)
        if seen is None:
            return  # Already ended. Only the first final event counts.
        name = known(ServiceClass, record.service_class)
        match event:
            case Queued():
                if event.reason is not None and event.reason is not seen.reason:
                    seen.reason = event.reason
                    reason = known(ReasonCode, event.reason)
                    self.delayed.labels(name, reason).inc()
                    self._decided(name, "waiting", reason)
            case Admitted() if not seen.admitted:
                seen.admitted = True
                reason = known(ReasonCode, event.reason)
                self.admitted.labels(name, reason).inc()
                self._decided(name, "admitted", reason)
                self.prompt_tokens.labels(name).inc(amount(event.prompt_tokens))
                self._time(self.queue_wait, record.queued_at, record.admitted_at, name, "admitted")
            case Delta():
                self._tokens(seen, name, event.completion_tokens)
                if not seen.first_text and record.first_text_at is not None:
                    seen.first_text = True
                    self._time(self.first_text, record.received_at, record.first_text_at, name)
            case Finished() | Failed():
                self._final(seen, name, record, event)

    def _final(
        self, seen: _Tracked, name: str, record: RequestRecord, event: Finished | Failed
    ) -> None:
        del self._open[record.id]
        outcome = known(RequestState, record.state)
        reason = optional(ReasonCode, event.reason if isinstance(event, Failed) else None)
        self.ended.labels(name, outcome, reason).inc()
        if not seen.admitted:
            self._time(self.queue_wait, record.queued_at, record.ended_at, name, "ended")
        if isinstance(event, Finished):
            self._tokens(seen, name, event.usage.completion_tokens)
            self._time(self.completion, record.received_at, record.ended_at, name)
            return
        self._decided(name, outcome, reason)
        if record.state is not RequestState.CANCELED:
            code = known(ErrorCode, event.code)
            self.errors.append(Noted(self._clock.monotonic(), name, outcome, reason, code))

    def api_error(self, error: ApiError) -> None:
        code = known(ErrorCode, error.code)
        self.api_error_count.labels(code).inc()
        self.api_errors.append(Noted(self._clock.monotonic(), NONE, "answered", NONE, code))

    def _decided(self, name: str, what: str, reason: str) -> None:
        self.decisions.append(Noted(self._clock.monotonic(), name, what, reason, NONE))

    def _tokens(self, seen: _Tracked, name: str, total: int) -> None:
        """Events carry running totals. Count only the growth."""
        self.completion_tokens.labels(name).inc(amount(total - seen.tokens))
        seen.tokens = max(seen.tokens, total)

    @staticmethod
    def _time(timer: Histogram, start: float | None, end: float | None, *labels: str) -> None:
        if start is not None and end is not None:
            timer.labels(*labels).observe(amount(end - start))


class MeteredRegistry:
    """The real registry, with every event also shown to the recorder."""

    def __init__(self, inner: RequestRegistry, recorder: Recorder) -> None:
        self._inner = inner
        self._recorder = recorder

    def open(self, principal: Principal, public_id: str | None, model: str) -> RequestRecord:
        record = self._inner.open(principal, public_id, model)
        self._recorder.opened(record)
        return record

    def record(self, request_id: str, event: RequestEvent) -> RequestRecord:
        record = self._inner.record(request_id, event)
        self._recorder.event(record, event)
        return record

    def find(self, principal: Principal, any_id: str) -> RequestRecord:
        return self._inner.find(principal, any_id)

    def list(self, principal: Principal) -> Sequence[RequestRecord]:
        return self._inner.list(principal)

    def __getattr__(self, name: str) -> Any:
        # The real registry may offer more than the contract to its own package.
        return getattr(self._inner, name)


@dataclass(frozen=True, slots=True)
class Observer:
    recorder: Recorder
    status: StatusSource


def observe(app: FastAPI) -> Observer:
    """The observer of this app. The first call connects it, so the order does not matter."""
    found = getattr(app.state, "observer", None)
    if isinstance(found, Observer):
        return found
    context = app.state.context
    recorder = Recorder(context.clock)
    # Routes read the context for each request, so they all get the metered registry.
    app.state.context = replace(context, registry=MeteredRegistry(context.registry, recorder))
    _count_api_errors(app, recorder)
    app.state.observer = observer = Observer(recorder, StatusSource(context.worker, context.clock))
    return observer


def _count_api_errors(app: FastAPI, recorder: Recorder) -> None:
    answer = app.exception_handlers[ApiError]

    async def count(request: Request, error: Exception) -> Response:
        if isinstance(error, ApiError):
            recorder.api_error(error)
        response = answer(request, error)
        done: Response = await response if isawaitable(response) else response
        return done

    app.add_exception_handler(ApiError, count)
