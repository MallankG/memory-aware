"""In-memory stand-ins for the parts of GatewayContext."""

import asyncio
import itertools
from collections.abc import AsyncGenerator, Callable, Sequence
from dataclasses import dataclass, field, replace

from engine_app.contracts.enums import ReasonCode, RequestState, ServiceClass, WorkerState
from engine_app.contracts.errors import ApiError, ErrorCode
from engine_app.contracts.gateway import GatewayContext, Principal, RequestRecord
from engine_app.contracts.messages import (
    Admitted,
    Cancel,
    Control,
    Delta,
    Failed,
    Finished,
    Hello,
    Load,
    Queued,
    Reply,
    RequestEvent,
    Submit,
)
from engine_app.contracts.platform import Clock
from engine_app.contracts.requests import ModelRef
from engine_app.contracts.status import StatusReport
from engine_app.worker.fake import FakeWorker, Script

OPERATOR_KEY = "operator-key"
DEFAULT_KEYS = {
    "editor-key": Principal("editor", ServiceClass.INTERACTIVE),
    "chat-key": Principal("chat", ServiceClass.NORMAL),
    "review-key": Principal("review", ServiceClass.BACKGROUND),
    OPERATOR_KEY: Principal("operator", ServiceClass.INTERACTIVE, is_operator=True),
}


@dataclass(slots=True)
class FakeAuthenticator:
    keys: dict[str, Principal] = field(default_factory=lambda: dict(DEFAULT_KEYS))

    def authenticate(self, token: str | None) -> Principal:
        if token is None or token not in self.keys:
            raise ApiError(ErrorCode.INVALID_KEY, "The key is missing or not valid.")
        return self.keys[token]

    def is_active(self, client_id: str) -> bool:
        return any(p.client_id == client_id for p in self.keys.values())


class FakeWorkerClient:
    """Runs FakeWorker in this process. Waiting requests resume with release()."""

    def __init__(self, model: ModelRef, script: Callable[[Submit], Script] | None = None) -> None:
        self.worker = FakeWorker(script) if script else FakeWorker()
        self.worker.handle(Hello())
        self.worker.handle(Load(model=model))
        self._queues: dict[str, asyncio.Queue[RequestEvent]] = {}

    @property
    def state(self) -> WorkerState:
        return self.worker.state

    @property
    def models(self) -> Sequence[str]:
        return [self.worker.model] if self.worker.model else []

    def _route(self, messages: Sequence[object]) -> None:
        for message in messages:
            if isinstance(message, Queued | Admitted | Delta | Finished | Failed):
                queue = self._queues.get(message.request_id)
                if queue is not None:
                    queue.put_nowait(message)

    def release(self, request_id: str) -> None:
        self._route(self.worker.release(request_id))

    async def submit(self, request: Submit) -> AsyncGenerator[RequestEvent]:
        queue: asyncio.Queue[RequestEvent] = asyncio.Queue()
        self._queues[request.request_id] = queue
        ended = False
        try:
            self._route(self.worker.handle(request))
            while not ended:
                event = await queue.get()
                ended = isinstance(event, Finished | Failed)
                yield event
        finally:
            del self._queues[request.request_id]
            if not ended:
                self.worker.handle(Cancel(request_id=request.request_id))

    async def cancel(self, request_id: str, reason: ReasonCode) -> None:
        self._route(self.worker.handle(Cancel(request_id=request_id, reason=reason)))

    async def status(self) -> StatusReport:
        return self.worker.report()

    async def control(self, command: Control) -> Reply:
        (reply,) = self.worker.handle(command)
        assert isinstance(reply, Reply)
        return reply


class FakeRegistry:
    """Unlimited history. The real registry bounds it."""

    def __init__(self, clock: Clock) -> None:
        self._clock = clock
        self._records: dict[str, RequestRecord] = {}
        self._ids = itertools.count(1)

    def open(self, principal: Principal, public_id: str | None, model: str) -> RequestRecord:
        if public_id is not None and any(
            r.public_id == public_id and r.client_id == principal.client_id
            for r in self._records.values()
        ):
            raise ApiError(ErrorCode.DUPLICATE_REQUEST_ID, "This request ID is already in use.")
        internal = f"req_{next(self._ids)}"
        record = RequestRecord(
            id=internal,
            public_id=public_id or internal,
            client_id=principal.client_id,
            model=model,
            service_class=principal.service_class,
            state=RequestState.VALIDATING,
            received_at=self._clock.monotonic(),
        )
        self._records[internal] = record
        return record

    def record(self, request_id: str, event: RequestEvent) -> RequestRecord:
        old = self._records[request_id]
        if not old.state.is_final:
            self._records[request_id] = self._apply(old, event)
        return self._records[request_id]

    def set_class(self, request_id: str, service_class: ServiceClass) -> RequestRecord:
        old = self._records[request_id]
        if not old.state.is_final:
            self._records[request_id] = replace(old, service_class=service_class)
        return self._records[request_id]

    def _apply(self, old: RequestRecord, event: RequestEvent) -> RequestRecord:
        now = self._clock.monotonic()
        match event:
            case Queued():
                return replace(
                    old,
                    state=RequestState.QUEUED,
                    reason=event.reason,
                    prompt_tokens=event.prompt_tokens,
                    queued_at=now if old.queued_at is None else old.queued_at,
                )
            case Admitted():
                return replace(
                    old, state=RequestState.PREFILL, reason=event.reason, admitted_at=now
                )
            case Delta():
                return replace(
                    old,
                    state=RequestState.DECODE,
                    completion_tokens=event.completion_tokens,
                    first_text_at=now if old.first_text_at is None else old.first_text_at,
                )
            case Finished():
                return replace(
                    old,
                    state=RequestState.COMPLETED,
                    completion_tokens=event.usage.completion_tokens,
                    ended_at=now,
                )
            case Failed():
                state = {
                    ErrorCode.REQUEST_CANCELED: RequestState.CANCELED,
                    ErrorCode.QUEUE_EXPIRED: RequestState.EXPIRED,
                }.get(event.code, RequestState.FAILED)
                if old.state is RequestState.VALIDATING and state is RequestState.FAILED:
                    state = RequestState.REJECTED
                return replace(old, state=state, reason=event.reason, ended_at=now)

    def find(self, principal: Principal, any_id: str) -> RequestRecord:
        for r in self._records.values():
            if (
                any_id == r.id
                if principal.is_operator
                else (any_id == r.public_id and r.client_id == principal.client_id)
            ):
                return r
        raise ApiError(ErrorCode.REQUEST_NOT_FOUND, "No such request.")

    def list(self, principal: Principal) -> Sequence[RequestRecord]:
        return [
            r
            for r in self._records.values()
            if principal.is_operator or r.client_id == principal.client_id
        ]


def fake_context(
    clock: Clock, model: ModelRef, script: Callable[[Submit], Script] | None = None
) -> GatewayContext:
    return GatewayContext(
        authenticator=FakeAuthenticator(),
        worker=FakeWorkerClient(model, script),
        registry=FakeRegistry(clock),
        clock=clock,
        port=9000,
    )
