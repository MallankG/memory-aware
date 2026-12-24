"""Current requests and a limited history. Holds no prompt or reply text.

Not safe for threads. All calls come from the event loop of the gateway.
"""

import secrets
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, replace

from engine_app.contracts.enums import (
    STATE_TRANSITIONS,
    ReasonCode,
    RequestState,
    ServiceClass,
)
from engine_app.contracts.errors import ApiError, ErrorCode
from engine_app.contracts.gateway import Principal, RequestRecord
from engine_app.contracts.messages import Admitted, Delta, Failed, Finished, Queued, RequestEvent
from engine_app.contracts.platform import Clock
from engine_app.contracts.requests import RequestId

_CANCELED = {
    ReasonCode.CANCELED_CLIENT,
    ReasonCode.CANCELED_OPERATOR,
    ReasonCode.CANCELED_PRESSURE,
    ReasonCode.CANCELED_SLOW_CONSUMER,
    ReasonCode.CANCELED_SHUTDOWN,
}
_BROKEN = {
    ReasonCode.FAILED_DEVICE,
    ReasonCode.FAILED_WORKER,
    ErrorCode.ENGINE_ERROR,
    ErrorCode.DEVICE_UNAVAILABLE,
}


@dataclass(frozen=True, slots=True)
class DecisionNote:
    """A request got a new reason. `at` is in monotonic seconds."""

    at: float
    request_id: RequestId
    client_id: str
    state: RequestState
    reason: ReasonCode


class Registry:
    """Implements RequestRegistry.

    The history is limited per client. With one shared limit, a client could watch its own
    records disappear and learn how busy the others are.
    """

    def __init__(
        self,
        clock: Clock,
        *,
        history_per_client: int = 200,
        history_age_s: float = 3600.0,
        decisions: int = 100,
    ) -> None:
        if history_per_client < 1:
            raise ValueError("the history needs room for at least one request")
        self._clock = clock
        self._history = history_per_client
        self._age_s = history_age_s
        self._records: dict[RequestId, RequestRecord] = {}
        self._public: dict[str, dict[str, RequestId]] = {}
        """Internal IDs by client and public ID."""
        self._finished: dict[str, deque[RequestId]] = {}
        """Per client, in the order they ended."""
        self._decisions: deque[DecisionNote] = deque(maxlen=decisions)

    def open(self, principal: Principal, public_id: str | None, model: str) -> RequestRecord:
        self._forget_old()
        own = self._public.setdefault(principal.client_id, {})
        if public_id is not None and public_id in own:
            raise ApiError(ErrorCode.DUPLICATE_REQUEST_ID, "This request ID is already in use.")
        # Random, because a counter would show clients how much work the others send.
        internal = f"req_{secrets.token_hex(16)}"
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
        own[record.public_id] = internal
        return record

    def record(self, request_id: RequestId, event: RequestEvent) -> RequestRecord:
        old = self._records.get(request_id)
        if old is None:
            raise _not_found()
        if old.state.is_final:
            return old
        now = self._clock.monotonic()
        new = _apply(old, event, now)
        self._records[request_id] = new
        if new.reason is not None and new.reason is not old.reason:
            self._decisions.append(DecisionNote(now, new.id, new.client_id, new.state, new.reason))
        if new.state.is_final:
            self._finished.setdefault(new.client_id, deque()).append(new.id)
            self._forget_old()
        return new

    def set_class(self, request_id: RequestId, service_class: ServiceClass) -> RequestRecord:
        old = self._records.get(request_id)
        if old is None:
            raise _not_found()
        if old.state.is_final:
            return old
        new = replace(old, service_class=service_class)
        self._records[request_id] = new
        return new

    def find(self, principal: Principal, any_id: str) -> RequestRecord:
        self._forget_old()
        # A client only searches its own IDs, so a foreign ID and an unknown one take the same path.
        internal = (
            any_id
            if principal.is_operator
            else self._public.get(principal.client_id, {}).get(any_id, "")
        )
        record = self._records.get(internal)
        if record is None:
            raise _not_found()
        return record

    def list(self, principal: Principal) -> Sequence[RequestRecord]:
        """Oldest first."""
        self._forget_old()
        if principal.is_operator:
            return tuple(self._records.values())
        return tuple(self._records[i] for i in self._public.get(principal.client_id, {}).values())

    def decisions(self) -> Sequence[DecisionNote]:
        """Newest first. For the operator only, because it covers all clients."""
        return tuple(reversed(self._decisions))

    def _forget_old(self) -> None:
        oldest = self._clock.monotonic() - self._age_s
        for client_id, ended in list(self._finished.items()):
            while ended and (len(ended) > self._history or self._ended_at(ended[0]) < oldest):
                record = self._records.pop(ended.popleft())
                del self._public[client_id][record.public_id]
            if not ended:
                del self._finished[client_id]
            if not self._public[client_id]:
                del self._public[client_id]

    def _ended_at(self, request_id: RequestId) -> float:
        ended_at = self._records[request_id].ended_at
        assert ended_at is not None
        return ended_at


def _not_found() -> ApiError:
    return ApiError(ErrorCode.REQUEST_NOT_FOUND, "No such request.")


def _apply(old: RequestRecord, event: RequestEvent, now: float) -> RequestRecord:
    """The record after an event.

    A progress event that is not a legal move changes nothing. A final event always ends the
    request, because a record that never ends would never leave memory.
    """
    match event:
        case Queued() if _may(old, RequestState.QUEUED):
            return replace(
                old,
                state=RequestState.QUEUED,
                reason=event.reason,
                prompt_tokens=event.prompt_tokens,
                queued_at=now if old.queued_at is None else old.queued_at,
            )
        case Admitted() if _may(old, RequestState.PREFILL):
            return replace(
                old,
                state=RequestState.PREFILL,
                reason=event.reason,
                prompt_tokens=event.prompt_tokens,
                admitted_at=now if old.admitted_at is None else old.admitted_at,
            )
        case Delta() if _may(old, RequestState.DECODE):
            return replace(
                old,
                state=RequestState.DECODE,
                completion_tokens=event.completion_tokens,
                first_text_at=now if old.first_text_at is None else old.first_text_at,
            )
        case Finished() if _may(old, RequestState.COMPLETED):
            return replace(
                old,
                state=RequestState.COMPLETED,
                prompt_tokens=event.usage.prompt_tokens,
                completion_tokens=event.usage.completion_tokens,
                ended_at=now,
            )
        case Finished():  # A reply to a request that never started: the worker is broken.
            return replace(
                old, state=RequestState.FAILED, reason=ReasonCode.FAILED_WORKER, ended_at=now
            )
        case Failed():
            return replace(old, state=_ending(old, event), reason=event.reason, ended_at=now)
        case _:
            return old


def _may(old: RequestRecord, state: RequestState) -> bool:
    return state is old.state or state in STATE_TRANSITIONS[old.state]


def _ending(old: RequestRecord, event: Failed) -> RequestState:
    if event.code is ErrorCode.REQUEST_CANCELED or event.reason in _CANCELED:
        state = RequestState.CANCELED
    elif event.code is ErrorCode.QUEUE_EXPIRED:
        state = RequestState.EXPIRED
    elif event.code in _BROKEN or event.reason in _BROKEN:
        state = RequestState.FAILED
    else:
        state = RequestState.REJECTED
    return state if _may(old, state) else RequestState.FAILED
