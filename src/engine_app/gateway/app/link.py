"""The gateway's side of the pipe: which request gets which event, and what the worker is doing.

Survives restarts of the worker. The supervisor attaches it to a new process and detaches it
when that process has gone. Everything here runs on the event loop.
"""

import asyncio
import itertools
from collections import deque
from collections.abc import AsyncGenerator, Callable, Collection, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal

from engine_app.contracts.enums import PressureLevel, ReasonCode, WorkerState
from engine_app.contracts.errors import ApiError, ErrorCode
from engine_app.contracts.messages import (
    Admitted,
    Cancel,
    Control,
    Delta,
    Drain,
    Failed,
    Finished,
    GetStatus,
    Queued,
    Ready,
    Reply,
    RequestEvent,
    State,
    Status,
    Submit,
    ToGateway,
    ToWorker,
)
from engine_app.contracts.platform import Clock
from engine_app.contracts.requests import RequestId
from engine_app.contracts.status import StatusReport
from engine_app.worker.protocol import canceled

STATUS_WAIT_S = 2.0
"""A model step cannot be interrupted, so a late report is normal. After this, show the last."""


@dataclass(slots=True, eq=False)
class _Stream:
    request: Submit
    events: asyncio.Queue[RequestEvent] = field(default_factory=asyncio.Queue)
    """Holds at most one event per reply token, so the reply limit bounds it."""


class WorkerLink:
    """The WorkerClient half of a SupervisedWorker."""

    def __init__(
        self,
        alias: str,
        clock: Clock,
        pressure_source: Literal["native", "estimated"],
        tokenization_jobs: int,
    ) -> None:
        self._alias = alias
        self._clock = clock
        self._pressure_source = pressure_source
        self._jobs = max(1, tokenization_jobs)
        self._state = WorkerState.STARTING
        self._reason = ""
        self._send: Callable[[ToWorker], None] | None = None
        self._stopping = False
        self._streams: dict[RequestId, _Stream] = {}
        self._unsent: deque[_Stream] = deque()
        self._tokenizing: set[RequestId] = set()
        self._controls: dict[str, asyncio.Future[Reply]] = {}
        self._calls = itertools.count(1)
        self._report: tuple[float, StatusReport] | None = None
        self.probe: asyncio.Future[StatusReport] | None = None
        """The status question that is still open. Its age shows if the engine is stuck."""
        self.ready = False
        self.heard = False
        """Set by every message. The supervisor clears it to notice silence."""

    # WorkerClient

    @property
    def state(self) -> WorkerState:
        return self._state

    @property
    def reason(self) -> str:
        return self._reason

    @property
    def models(self) -> Sequence[str]:
        """The model of this worker, also while it loads, restarts or is stopped.

        A client then gets a 503 that says so, instead of a 404 for a model that exists.
        """
        return (self._alias,)

    async def submit(self, request: Submit) -> AsyncGenerator[RequestEvent]:
        if request.request_id in self._streams:
            raise ApiError(ErrorCode.DUPLICATE_REQUEST_ID, "This request ID is already in use.")
        if (refusal := self._refusal(request.request_id)) is not None:
            yield refusal
            return
        stream = _Stream(request)
        self._streams[request.request_id] = stream
        self._unsent.append(stream)
        self._send_waiting()
        try:
            while True:
                event = await stream.events.get()
                yield event
                if isinstance(event, Finished | Failed):
                    return
        finally:
            # Still open only if the caller left early.
            if self._streams.get(request.request_id) is stream:
                self._cancel(stream, ReasonCode.CANCELED_CLIENT)
                self._streams.pop(request.request_id, None)

    async def cancel(self, request_id: RequestId, reason: ReasonCode) -> None:
        if (stream := self._streams.get(request_id)) is not None:
            self._cancel(stream, reason)

    async def status(self) -> StatusReport:
        if self._send is None or not self.ready:
            return self._own_report()
        probe = self.ask_status()
        waiting = asyncio.ensure_future(self._clock.sleep(STATUS_WAIT_S))
        both: set[asyncio.Future[Any]] = {probe, waiting}
        try:
            # Unlike wait_for, this does not cancel the question, which others may share.
            await asyncio.wait(both, return_when=asyncio.FIRST_COMPLETED)
        finally:
            waiting.cancel()
        if probe.done() and not probe.cancelled():
            return probe.result()
        if self._report is None or not self.ready:
            return self._own_report()
        at, report = self._report
        age = self._clock.monotonic() - at
        return replace(
            report,
            state=self._state,
            state_reason=f"The model is busy. These values are {age:.0f} seconds old.",
        )

    @property
    def status_at(self) -> float | None:
        """Monotonic time of the report that status() returns now.

        None while the worker has sent no report, because status() then only shows what the
        gateway knows.
        """
        return None if self._report is None else self._report[0]

    async def control(self, command: Control) -> Reply:
        if self._send is None or not self.ready:
            return _no_worker(command.call_id)
        answer: asyncio.Future[Reply] = asyncio.get_running_loop().create_future()
        self._controls[command.call_id] = answer
        try:
            self._send(command)
            return await answer
        finally:
            self._controls.pop(command.call_id, None)

    # For the supervisor and the service

    def clients(self) -> set[str]:
        """Clients with open requests."""
        return {stream.request.client_id for stream in self._streams.values()}

    def cancel_clients(self, clients: Collection[str], reason: ReasonCode) -> None:
        for stream in list(self._streams.values()):
            if stream.request.client_id in clients:
                self._cancel(stream, reason)

    def attach(self, send: Callable[[ToWorker], None]) -> None:
        self._send = send
        self.heard = True

    def detach(self) -> None:
        """The process has gone. It cannot answer any more, so end everything here."""
        self._send, self.ready, self._report = None, False, None
        # Keep the reason if the worker could still give one.
        self.show(WorkerState.FAILED, self._reason if self._state is WorkerState.FAILED else "")
        self._unsent.clear()
        self._tokenizing.clear()
        for request_id in list(self._streams):
            self._deliver(_lost(request_id, self._stopping))
        for call_id, answer in self._controls.items():
            if not answer.done():
                answer.set_result(_no_worker(call_id))
        if self.probe is not None:
            self.probe.cancel()
            self.probe = None

    def show(self, state: WorkerState, reason: str = "") -> None:
        # While stopping, nothing but the end is news.
        if not self._stopping:
            self._state, self._reason = state, reason

    def drain(self, grace_s: float) -> None:
        """Refuse new work from now on, and let the worker finish what runs."""
        self.show(WorkerState.DRAINING, "The service is stopping.")
        self._stopping = True
        for stream in list(self._unsent):
            self._cancel(stream, ReasonCode.CANCELED_SHUTDOWN)
        if self._send is not None:
            self._send(Drain(grace_s=grace_s))

    def ask_status(self) -> asyncio.Future[StatusReport]:
        """Ask the engine thread, or join the question that is still open."""
        assert self._send is not None
        if self.probe is None:
            self.probe = asyncio.get_running_loop().create_future()
            self._send(GetStatus(call_id=f"status-{next(self._calls)}"))
        return self.probe

    def receive(self, message: ToGateway) -> None:
        self.heard = True
        match message:
            case Queued() | Admitted() | Delta() | Finished() | Failed():
                self._tokenized(message.request_id)
                self._deliver(message)
            case Reply():
                # The worker also sends one with the request ID when a prompt is tokenized.
                self._tokenized(message.call_id)
                answer = self._controls.get(message.call_id)
                if answer is not None and not answer.done():
                    answer.set_result(message)
            case Status():
                self._report = (self._clock.monotonic(), message.report)
                if self.probe is not None:
                    self.probe.set_result(message.report)
                    self.probe = None
            case State():
                self.show(message.state, message.reason)
            case Ready():
                self.ready = True

    # Internals

    def _refusal(self, request_id: RequestId) -> Failed | None:
        """Answer at once if no worker can. The worker itself refuses under critical pressure."""
        if self._stopping:
            return canceled(request_id, ReasonCode.CANCELED_SHUTDOWN)
        if self._send is not None and self.ready and self._state is not WorkerState.FAILED:
            return None
        failed = self._state is WorkerState.FAILED
        return Failed(
            request_id=request_id,
            code=ErrorCode.DEVICE_UNAVAILABLE if failed else ErrorCode.LOADING,
            message="The model is not running." if failed else "The model is still loading.",
            reason=ReasonCode.FAILED_WORKER if failed else None,
        )

    def _send_waiting(self) -> None:
        """Send prompts while the worker has a free tokenization job."""
        while self._unsent and self._send is not None and len(self._tokenizing) < self._jobs:
            request = self._unsent.popleft().request
            self._tokenizing.add(request.request_id)
            self._send(request)

    def _tokenized(self, request_id: RequestId) -> None:
        if request_id in self._tokenizing:
            self._tokenizing.remove(request_id)
            self._send_waiting()

    def _cancel(self, stream: _Stream, reason: ReasonCode) -> None:
        request_id = stream.request.request_id
        if stream in self._unsent:
            self._unsent.remove(stream)
            self._deliver(canceled(request_id, reason))
        elif self._send is not None:
            self._send(Cancel(request_id=request_id, reason=reason))

    def _deliver(self, event: RequestEvent) -> None:
        """The first final event closes the stream, so nothing can follow it."""
        stream = self._streams.get(event.request_id)
        if stream is None:
            return
        stream.events.put_nowait(event)
        if isinstance(event, Finished | Failed):
            del self._streams[event.request_id]

    def _own_report(self) -> StatusReport:
        """What the gateway knows without a worker."""
        return StatusReport(
            state=self._state,
            state_reason=self._reason,
            model=self._alias,
            generation=1,
            pressure=PressureLevel.UNKNOWN,
            pressure_source=self._pressure_source,
        )


def _lost(request_id: RequestId, stopping: bool) -> Failed:
    if stopping:
        return canceled(request_id, ReasonCode.CANCELED_SHUTDOWN)
    return Failed(
        request_id=request_id,
        code=ErrorCode.DEVICE_UNAVAILABLE,
        message="The model process stopped. The request was interrupted.",
        reason=ReasonCode.FAILED_WORKER,
    )


def _no_worker(call_id: str) -> Reply:
    return Reply(
        call_id=call_id, error=ErrorCode.INVALID_STATE, message="The model is not running."
    )
