"""One request inside the engine and its state machine."""

from dataclasses import dataclass, field
from typing import Self

from engine_app.contracts.backend import GroupId, RowProgress, RowSpec, Tokenizer
from engine_app.contracts.enums import (
    STATE_TRANSITIONS,
    FinishReason,
    ReasonCode,
    RequestState,
    ServiceClass,
)
from engine_app.contracts.memory import Bytes, RowShape
from engine_app.contracts.messages import Submit
from engine_app.contracts.policy import ActiveRow, WaitingRequest
from engine_app.contracts.requests import RequestId, Sampling, Usage

from .interfaces import Handle
from .text import StopFilter


@dataclass(frozen=True, slots=True)
class EngineRequest:
    """A submitted request after the worker has applied the template and counted tokens."""

    request_id: RequestId
    client_id: str
    service_class: ServiceClass
    prompt: tuple[int, ...] = field(repr=False)
    max_output_tokens: int
    sampling: Sampling = field(default_factory=Sampling)
    stop: tuple[str, ...] = field(default=(), repr=False)

    @classmethod
    def from_submit(cls, submit: Submit, prompt: tuple[int, ...]) -> Self:
        return cls(
            request_id=submit.request_id,
            client_id=submit.client_id,
            service_class=submit.service_class,
            prompt=prompt,
            max_output_tokens=submit.max_output_tokens,
            sampling=submit.sampling,
            stop=submit.stop,
        )


class IllegalTransition(RuntimeError):
    """A request was moved in a way STATE_TRANSITIONS does not allow."""


class Request:
    """Mutable record. Deliberately has no repr that shows its contents."""

    def __init__(self, request: EngineRequest) -> None:
        self.request = request
        self.id = request.request_id
        self.state = RequestState.VALIDATING
        self.reason: ReasonCode | None = None
        self.projected: Bytes = {}
        self.arrival = 0
        self.expires_at = 0.0
        self.bypasses = 0
        self.admitted = 0
        self.group: GroupId | None = None
        self.reservation: Handle = None
        self.prompt_done = 0
        self.generated = 0
        self._shape: RowShape | None = None
        self._waiting: WaitingRequest | None = None

    def __repr__(self) -> str:
        return f"<Request {self.id} {self.state.value}>"

    @property
    def prompt_tokens(self) -> int:
        return len(self.request.prompt)

    @property
    def shape(self) -> RowShape:
        """Never changes, so it is made once. Every decision asks for it."""
        if self._shape is None:
            self._shape = RowShape(self.prompt_tokens, self.request.max_output_tokens)
        return self._shape

    @property
    def usage(self) -> Usage:
        return Usage(self.prompt_tokens, self.generated)

    def move(self, state: RequestState) -> None:
        if state not in STATE_TRANSITIONS[self.state]:
            raise IllegalTransition(f"{self.id}: {self.state.value} to {state.value}")
        self.state = state

    # Lifecycle

    def queue(self, arrival: int, expires_at: float, tokenizer: Tokenizer) -> None:
        self.move(RequestState.QUEUED)
        self.arrival, self.expires_at = arrival, expires_at
        self._end_tokens = tokenizer.end_token_ids
        self._text = tokenizer.detokenizer()
        self._stop = StopFilter(self.request.stop)

    def admit(self, group: GroupId, order: int, reason: ReasonCode) -> None:
        self.move(RequestState.PREFILL)
        self.group, self.admitted, self.reason = group, order, reason

    def pause(self) -> None:
        self.move(RequestState.PAUSED)

    def resume(self) -> None:
        unread = self.prompt_done < self.prompt_tokens
        self.move(RequestState.PREFILL if unread else RequestState.DECODE)

    def advance(self, progress: RowProgress) -> tuple[str, FinishReason | None]:
        """Apply one step. Return the text to send and the finish reason, if any."""
        self.prompt_done += progress.prompt_consumed
        if self.state is RequestState.PREFILL and self.prompt_done >= self.prompt_tokens:
            self.move(RequestState.DECODE)
        sent = ""
        for token in progress.tokens:
            self.generated += 1
            if token in self._end_tokens:
                continue
            text, stopped = self._stop.push(self._text.add(token))
            sent += text
            if stopped:
                return sent, FinishReason.STOP
        if progress.finish is None:
            return sent, None
        text, stopped = self._stop.push(self._text.finish())
        if stopped:
            return sent + text, FinishReason.STOP
        return sent + text + self._stop.flush(), progress.finish

    # Views without text or tokens for the policy, and the row for the backend

    def as_row(self) -> RowSpec:
        r = self.request
        return RowSpec(r.request_id, r.prompt, r.max_output_tokens, r.sampling, self._end_tokens)

    def as_waiting(self) -> WaitingRequest:
        """The same object as last time, unless something has changed."""
        seen, service_class = self._waiting, self.request.service_class
        if (
            seen is None
            or seen.bypasses != self.bypasses
            or seen.service_class is not service_class
            or seen.expires_at != self.expires_at
            or seen.arrival != self.arrival
        ):
            seen = self._waiting = WaitingRequest(
                id=self.id,
                client_id=self.request.client_id,
                service_class=service_class,
                shape=self.shape,
                arrival=self.arrival,
                expires_at=self.expires_at,
                bypasses=self.bypasses,
            )
        return seen

    def as_active(self) -> ActiveRow:
        return ActiveRow(self.id, self.shape, self.admitted, self.prompt_done, self.generated)
