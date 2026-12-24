"""The decision loop.

One thread calls load() and then run(), or tick() repeatedly. Only that thread touches the
backend. Other threads may call submit, cancel, drain, pressure, control and request_status,
which leave a note for the loop.
"""

import logging
import threading
from collections.abc import Callable, Iterable, Mapping
from contextlib import suppress
from dataclasses import dataclass, field, replace

from engine_app.contracts.backend import (
    BackendMemory,
    Capabilities,
    GroupId,
    ModelBackend,
    ModelInfo,
    StepResult,
)
from engine_app.contracts.enums import (
    FinishReason,
    PressureLevel,
    ReasonCode,
    RequestState,
    ServiceClass,
    WorkerState,
)
from engine_app.contracts.errors import (
    AllocationFailed,
    BackendError,
    CapacityExceeded,
    DeviceLost,
    ErrorCode,
    UnknownGroup,
)
from engine_app.contracts.memory import (
    MIB,
    Bytes,
    GroupShape,
    Operation,
    OperationKind,
    PoolFacts,
    PoolId,
    UncalibratedShape,
)
from engine_app.contracts.messages import (
    Admitted,
    Control,
    Delta,
    Failed,
    Finished,
    Queued,
    Ready,
    Reply,
    State,
    ToGateway,
)
from engine_app.contracts.platform import Clock, Platform, PressureEvent
from engine_app.contracts.policy import Admission, Dispatch, GroupState, Plan, Policy, Snapshot
from engine_app.contracts.requests import Limits, ModelRef, RequestId
from engine_app.contracts.status import GroupStatus, RequestStatus, StatusReport

from . import controls
from .interfaces import MemoryFactory
from .request import EngineRequest, Request
from .watch import MemoryWatch

_log = logging.getLogger(__name__)

type Facts = Mapping[PoolId, PoolFacts]

_CANCEL_CODES = {
    ReasonCode.CANCELED_PRESSURE: (
        ErrorCode.CRITICAL_PRESSURE,
        "The request was stopped because the machine ran low on memory.",
    ),
    ReasonCode.CANCELED_SHUTDOWN: (ErrorCode.DRAINING, "The service is stopping."),
}
_CANCELED = (ErrorCode.REQUEST_CANCELED, "The request was canceled.")

_NEEDS_MEMORY = (ReasonCode.WAIT_MEMORY, ReasonCode.WAIT_INTERACTIVE_RESERVE)

_PRESSURE_STATES = {
    PressureLevel.NORMAL: (WorkerState.READY, ""),
    PressureLevel.CONSTRAINED: (
        WorkerState.CONSTRAINED,
        "Memory is low. New work waits in the queue.",
    ),
    PressureLevel.CRITICAL: (
        WorkerState.CRITICAL,
        "Memory is critically low. New requests are refused.",
    ),
    PressureLevel.UNKNOWN: (
        WorkerState.CONSTRAINED,
        "Memory readings are missing. Work is on hold.",
    ),
}


class EngineClosed(RuntimeError):
    """The engine has stopped and takes no more requests."""


class InvalidPlan(RuntimeError):
    """The policy returned a plan that does not match the snapshot it was given."""


@dataclass(slots=True)
class _Group:
    id: GroupId
    service_class: ServiceClass
    rows: list[Request] = field(default_factory=list)
    last_dispatch: int = 0
    paused: bool = False
    version: int = 0

    @property
    def shape(self) -> GroupShape:
        return GroupShape(tuple(row.shape for row in self.rows))

    def as_state(self) -> GroupState:
        return GroupState(
            id=self.id,
            service_class=self.service_class,
            rows=tuple(row.as_active() for row in self.rows),
            last_dispatch=self.last_dispatch,
            paused=self.paused,
            version=self.version,
        )


class Engine:
    def __init__(
        self,
        *,
        backend: ModelBackend,
        platform: Platform,
        clock: Clock,
        policy: Policy,
        memory: MemoryFactory,
        budgets: Bytes,
        emit: Callable[[ToGateway], None],
        limits: Limits | None = None,
    ) -> None:
        """`emit` is called on the engine thread and must not block."""
        self._backend = backend
        self._platform = platform
        self._clock = clock
        self._policy = policy
        self._make_memory = memory
        self._budgets = dict(budgets)
        self._emit = emit
        self._limits = limits or Limits()

        self._state = WorkerState.STARTING
        self._state_reason = ""
        self._model: str | None = None
        self._owner: int | None = None
        self._requests: dict[RequestId, Request] = {}
        """Every request without a final event, in order of arrival."""
        self._groups: dict[GroupId, _Group] = {}
        self._arrivals = 0
        self._admissions = 0
        self._dispatches = 0
        self._cycle_position = 0
        self._next_group_id: GroupId = 1
        self._generation = 1
        self._drain_until: float | None = None
        self._stalled_at: float | None = None

        self._wake = threading.Event()
        self._lock = threading.Lock()
        """Guards the three fields below. Nothing else is shared between threads."""
        self._inbox: list[Callable[[], None]] = []
        self._ids: set[RequestId] = set()
        self._closed = False

    # Called from any thread

    def submit(self, request: EngineRequest) -> None:
        """Raise EngineClosed after a stop, or ValueError if the ID is still in use."""
        with self._lock:
            if self._closed:
                raise EngineClosed
            if request.request_id in self._ids:
                raise ValueError("this request ID is still in use")
            self._ids.add(request.request_id)
            self._inbox.append(lambda: self._receive(request))
        self._wake.set()

    def cancel(
        self, request_id: RequestId, reason: ReasonCode = ReasonCode.CANCELED_CLIENT
    ) -> None:
        """Harmless for a finished or unknown request."""
        self._post(lambda: self._cancel([request_id], reason))

    def drain(self, grace_s: float) -> None:
        """Refuse new work, end waiting work now and running work after `grace_s`."""
        self._post(lambda: self._drain(grace_s))

    def pressure(self, event: PressureEvent) -> None:
        """Deliver a native signal or heartbeat from Platform.pressure_events()."""
        self._post(lambda: self._watch.native_event(event))

    def request_status(self, reply: Callable[[StatusReport], None]) -> None:
        """Call `reply` with a report at the next step boundary."""
        if not self._post(lambda: reply(self.report())):
            reply(self.report())

    def control(self, command: Control, reply: Callable[[Reply], None]) -> None:
        """Carry out a live control at the next step boundary, then call `reply` once."""
        if not self._post(lambda: controls.answer(self, command, reply)):
            controls.answer(self, command, reply)

    def _post(self, command: Callable[[], None]) -> bool:
        with self._lock:
            if self._closed:
                return False
            self._inbox.append(command)
        self._wake.set()
        return True

    # Called from the engine thread

    @property
    def state(self) -> WorkerState:
        return self._state

    @property
    def closed(self) -> bool:
        return self._closed

    def load(
        self,
        model: ModelRef,
        *,
        first_generation: int = 1,
        first_group_id: GroupId = 1,
        victim_order: int = 0,
    ) -> ModelInfo:
        """Load the model. The calling thread owns the device from here on.

        The options have the names and meaning of the fields of the `Load` message.
        """
        if self._owner is not None:
            raise RuntimeError("the engine already loaded a model")
        self._generation, self._next_group_id = first_generation, first_group_id
        self._owner = threading.get_ident()
        self._set_state(WorkerState.LOADING)
        try:
            self._watch = MemoryWatch(
                self._backend,
                self._platform,
                self._policy,
                self._clock,
                self._budgets,
                victim_order,
            )
            info = self._backend.load(model, self._budgets)
            self._limits = _within(self._limits, self._backend.capabilities())
            self._tokenizer = self._backend.tokenizer()
            self._memory, self._ledger = self._make_memory(info)
            self._watch.start(info)
        except Exception as error:
            self._fail(error)
            raise
        self._info, self._model = info, info.alias
        self._send(Ready(model=info))
        self._show_pressure()
        return info

    def run(self) -> None:
        """Loop until drained or failed."""
        while (wait := self.tick()) is not None:
            if wait > 0:
                self._wake.wait(wait)

    def tick(self) -> float | None:
        """Make one decision and run at most one model step.

        Return the seconds to wait before the next call unless something new arrives. Zero
        means there is more to do now, and None means the engine has stopped.
        """
        if threading.get_ident() != self._owner:
            raise RuntimeError("the engine belongs to the thread that called load()")
        if self._closed:
            return None
        try:
            return self._tick()
        except Exception as error:
            self._fail(error)
            return None

    def close(self) -> None:
        """Cancel whatever is left and release the device. Safe to call twice."""
        code, message = _CANCEL_CODES[ReasonCode.CANCELED_SHUTDOWN]
        self._shut(RequestState.CANCELED, code, message, ReasonCode.CANCELED_SHUTDOWN)

    def pause_group(self, group_id: GroupId) -> None:
        """Keep the reservation but give the group no turns. KeyError if it is gone."""
        group = self._groups[group_id]
        if not group.paused:
            self._each(group.rows, Request.pause)
            group.paused = True
            group.version += 1

    def resume_group(self, group_id: GroupId) -> None:
        group = self._groups[group_id]
        if group.paused:
            self._each(group.rows, Request.resume)
            group.paused = False
            group.version += 1

    @staticmethod
    def _each(rows: Iterable[Request], action: Callable[[Request], None]) -> None:
        for row in rows:
            action(row)

    def report(self) -> StatusReport:
        loaded = self._model is not None
        reserved = self._ledger.reserved() if loaded else {}
        peak = controls.projected_peak(self, reserved) if loaded else {}
        return StatusReport(
            state=self._state,
            state_reason=self._state_reason,
            model=self._model,
            generation=self._generation,
            pressure=self._watch.state.level if loaded else PressureLevel.UNKNOWN,
            pressure_source=self._platform.pressure_source,
            missing_sensors=self._watch.missing_sensors() if loaded else (),
            pools=self._watch.pool_status(reserved, peak) if loaded else (),
            groups=tuple(self._group_status(group) for group in self._groups.values()),
            requests=tuple(self._request_status(r) for r in self._requests.values()),
        )

    def _group_status(self, group: _Group) -> GroupStatus:
        model = self._memory
        return GroupStatus(
            id=group.id,
            service_class=group.service_class,
            version=group.version,
            paused=group.paused,
            request_ids=tuple(row.id for row in group.rows),
            reserved=model.reserved(group.shape),
            padding_percent=float(100 * model.padding_share(group.shape)),
        )

    @staticmethod
    def _request_status(request: Request) -> RequestStatus:
        return RequestStatus(
            id=request.id,
            client_id=request.request.client_id,
            service_class=request.request.service_class,
            state=request.state,
            reason=request.reason,
            group_id=request.group,
            prompt_tokens=request.prompt_tokens,
            generated_tokens=request.generated,
            max_output_tokens=request.request.max_output_tokens,
            projected=request.projected,
        )

    # One decision, in the order of PRD section 8

    def _tick(self) -> float | None:
        self._wake.clear()
        with self._lock:
            arrived = len(self._inbox)
        for _ in range(arrived):
            # One at a time. If a command fails, _shut still has to see those behind it.
            with self._lock:
                command = self._inbox.pop(0)
            command()
        if self._drained():
            self.close()
            return None

        self._watch.refresh()
        self._show_pressure()
        for request in self._in_state(RequestState.VALIDATING):
            self._validate(request)

        waiting = self._in_state(RequestState.QUEUED)
        if not waiting and not self._groups:
            return self._watch.wait_s
        plan = self._decide(waiting)
        if self._apply(plan):
            self._stalled_at = None
            return 0.0
        self._check_stall(plan)
        return self._watch.wait_s

    def _decide(self, waiting: Iterable[Request]) -> Plan:
        """Ask the policy. Release reusable buffers first if that lets more work run.

        They count as in use, because nothing else can have them. Without this, a request
        could wait forever for memory that only the engine can give back.

        All plans of one decision look at the same work at the same time. Only memory differs.
        """
        snapshot = self._snapshot(waiting)

        def plan(memory: Facts) -> Plan:
            return self._policy.decide(
                replace(snapshot, memory=memory), self._limits, self._memory
            )

        def gain(plan: Plan) -> tuple[int, int]:
            return len(plan.admissions), plan.dispatch.chunk_tokens if plan.dispatch else 0

        first = plan(snapshot.memory)
        short = any(decision.reason in _NEEDS_MEMORY for decision in first.decisions)
        slow = first.dispatch is None or first.dispatch.chunk_tokens < self._chunk
        if not self._watch.has_reusable or not (short or (slow and self._groups)):
            return first
        admitted, chunk = gain(first)
        expected = self._facts(released=True)
        second = plan(expected)
        more_admitted, larger_chunk = gain(second)
        if more_admitted <= admitted and larger_chunk <= chunk:
            return first
        self._watch.release_unused()
        measured = self._facts()
        # Usually exactly what was expected. The same question then has the same answer.
        return second if measured == expected else plan(measured)

    def _facts(self, released: bool = False) -> Facts:
        return self._watch.facts(self._ledger.reserved(), released=released)

    def _check_stall(self, plan: Plan) -> None:
        """Free memory when rows are ready but no step of theirs fits.

        Releasing reusable buffers did not help, or _decide would have done it. If the next
        reading finds the same, treat it as a failed allocation, which lets the policy choose
        a victim.
        """
        level = self._watch.state.level
        ready = any(not group.paused for group in self._groups.values())
        if plan.victims or not ready or level in (PressureLevel.CRITICAL, PressureLevel.UNKNOWN):
            self._stalled_at = None
        elif self._stalled_at is None:
            self._stalled_at = self._watch.reading_at
        elif self._watch.reading_at > self._stalled_at:
            self._stalled_at = None
            self._watch.allocation_failed()

    def _snapshot(self, waiting: Iterable[Request]) -> Snapshot:
        return Snapshot(
            now=self._clock.monotonic(),
            generation=self._generation,
            memory=self._facts(),
            waiting=tuple(request.as_waiting() for request in waiting),
            groups=tuple(group.as_state() for group in self._groups.values()),
            pressure=self._watch.state,
            cycle_position=self._cycle_position,
            next_group_id=self._next_group_id,
        )

    def _apply(self, plan: Plan) -> bool:
        """Carry out a plan. Return whether anything changed.

        A victim or a failure ends the plan early, because the rest was decided from
        memory that no longer looks the same.
        """
        for request_id in plan.expired:
            self._expire(self._planned(request_id, RequestState.QUEUED))
        self._explain(plan)
        if plan.victims:
            if not self._watch.may_cancel_victim():
                return bool(plan.expired)
            for victim in plan.victims:
                if self._requests.get(victim) is None or self._requests[victim].group is None:
                    raise InvalidPlan("a victim is not running")
            self._cancel(plan.victims, ReasonCode.CANCELED_PRESSURE)
            self._watch.measure()
            self._watch.release_unused()
            self._watch.victim_canceled()
            return True

        reasons = {decision.request_id: decision.reason for decision in plan.decisions}
        for admission in plan.admissions:
            if not self._admit(admission, reasons.get(admission.request_id)):
                return True
        if plan.admissions and self._watch.state.admissions == "one":
            self._watch.trial_admitted()
        for request_id in plan.bypassed:
            if (bypassed := self._requests.get(request_id)) is not None:
                bypassed.bypasses += 1
        self._cycle_position = plan.cycle_position
        if plan.dispatch is not None:
            self._step(plan.dispatch)
        return bool(plan.expired or plan.admissions or plan.dispatch)

    def _planned(self, request_id: RequestId, state: RequestState) -> Request:
        request = self._requests.get(request_id)
        if request is None or request.state is not state:
            raise InvalidPlan(f"a planned request is not {state.value}")
        return request

    def _explain(self, plan: Plan) -> None:
        """Tell clients why they wait, once per change of reason."""
        admitted = {admission.request_id for admission in plan.admissions}
        for decision in plan.decisions:
            request = self._requests.get(decision.request_id)
            if request is None or request.state is not RequestState.QUEUED:
                continue
            request.projected = decision.projected
            if request.id not in admitted and request.reason is not decision.reason:
                request.reason = decision.reason
                self._send_queued(request)

    # Arrival

    def _receive(self, request: EngineRequest) -> None:
        self._requests[request.request_id] = Request(request)

    def _validate(self, request: Request) -> None:
        refusal = self._refusal(request)
        if refusal is not None:
            self._finish(request, RequestState.REJECTED, refusal)
            return
        self._arrivals += 1
        timeout = self._limits.queue_timeout_s[request.request.service_class]
        request.queue(self._arrivals, self._clock.monotonic() + timeout, self._tokenizer)
        self._send_queued(request)

    def _refusal(self, request: Request) -> Failed | None:
        def failed(
            code: ErrorCode,
            message: str,
            reason: ReasonCode | None = None,
            param: str | None = None,
        ) -> Failed:
            return Failed(
                request_id=request.id, code=code, message=message, reason=reason, param=param
            )

        if self._drain_until is not None:
            return failed(ErrorCode.DRAINING, "The service is stopping.")
        if self._state is WorkerState.CRITICAL:
            return failed(ErrorCode.CRITICAL_PRESSURE, self._state_reason)
        if not request.request.prompt or request.request.max_output_tokens < 1:
            return failed(
                ErrorCode.INVALID_REQUEST, "A request needs a prompt and room for a reply."
            )
        positions, context = request.shape.positions, self._info.context_tokens
        if positions > context:
            return failed(
                ErrorCode.CONTEXT_EXCEEDED,
                f"The prompt and reply limit need {positions:,} tokens. "
                f"The model allows {context:,}.",
                ReasonCode.REJECT_CONTEXT,
                "max_tokens",
            )
        if (too_big := self._too_big(request)) is not None:
            return failed(
                ErrorCode.BUDGET_EXCEEDED, too_big, ReasonCode.REJECT_BUDGET, "max_tokens"
            )
        if self._queue_is_full(request):
            return failed(
                ErrorCode.QUEUE_FULL,
                "Too many requests are waiting. Try again later.",
                ReasonCode.REJECT_QUEUE_FULL,
            )
        return None

    def _too_big(self, request: Request) -> str | None:
        """Explain why a request can never run, or None if it can run alone."""
        facts = self._watch.idle_facts()
        uncalibrated = "No memory measurement covers a request of this size."
        try:
            needed = self._policy.check_alone(request.shape, facts, self._limits, self._memory)
        except UncalibratedShape:
            return uncalibrated
        if needed is None:
            return None
        if not needed:
            return uncalibrated
        parts = [
            f"This request needs about {_mib(needed[pool])} MiB. "
            f"The budget is {_mib(fact.budget)} MiB."
            for pool, fact in facts.items()
            if needed.get(pool, 0) > fact.budget
        ]
        return parts[0] if parts else "This request does not fit the memory budget."

    def _queue_is_full(self, request: Request) -> bool:
        waiting, limits = self._in_state(RequestState.QUEUED), self._limits
        client = request.request.client_id
        return (
            len(waiting) >= limits.queue_requests
            or sum(r.request.client_id == client for r in waiting)
            >= limits.queue_requests_per_client
            or sum(r.prompt_tokens for r in waiting) + request.prompt_tokens
            > limits.queue_prompt_tokens
        )

    # Device work

    def _admit(self, admission: Admission, reason: ReasonCode | None) -> bool:
        """Reserve, then add the row. Return False if the plan must be abandoned."""
        request = self._planned(admission.request_id, RequestState.QUEUED)
        group = self._groups.get(admission.group_id)
        if admission.new_group:
            if group is not None or admission.group_id < self._next_group_id:
                raise InvalidPlan("a group ID was used twice")
            group = _Group(admission.group_id, request.request.service_class)
            self._groups[group.id] = group
            self._next_group_id = group.id + 1
        elif group is None or group.paused:
            raise InvalidPlan("a planned group cannot be joined")
        elif group.service_class is not request.request.service_class:
            raise InvalidPlan("a group holds one class only")

        before, usage = group.shape, self._watch.usage
        request.reservation = self._ledger.reserve(group.id, request.id, request.shape)
        group.rows.append(request)
        try:
            if admission.new_group:
                self._backend.create_group(group.id)
            self._backend.add_row(group.id, request.as_row())
            if not admission.new_group:
                self._observe(Operation("join", before, group.shape, self._chunk), usage)
        except DeviceLost:
            raise
        except CapacityExceeded:
            # Nothing changed on the device, so only this request is affected.
            self._remove(group, already_gone=[request])
            self._finish(request, RequestState.FAILED, _device_failure(request))
            return False
        except BackendError as error:
            self._lose(group, error)
            return False

        self._admissions += 1
        group.version += 1
        fallback = (
            ReasonCode.ADMITTED_NEW_GROUP if admission.new_group else ReasonCode.ADMITTED_JOIN
        )
        request.admit(group.id, self._admissions, reason or fallback)
        self._send(
            Admitted(
                request_id=request.id,
                prompt_tokens=request.prompt_tokens,
                reason=reason or fallback,
            )
        )
        return True

    def _step(self, dispatch: Dispatch) -> None:
        group = self._groups.get(dispatch.group_id)
        if group is None or group.paused:
            raise InvalidPlan("a planned group cannot run")
        self._dispatches += 1
        group.last_dispatch = self._dispatches
        operation = _step_operation(group, dispatch.chunk_tokens)
        # Start from a fresh peak, so that this step is not blamed for earlier work.
        self._watch.measure()
        usage = self._watch.usage
        try:
            result = self._backend.step(group.id, dispatch.chunk_tokens)
            self._observe(operation, usage)
        except DeviceLost:
            raise
        except BackendError as error:
            if isinstance(error, AllocationFailed):
                # Learn from it, or the same plan would fail again.
                self._observe(operation, usage)
            self._lose(group, error)
            return
        self._deliver(group, result)

    @property
    def _chunk(self) -> int:
        """The chunk size the policy prices joins with."""
        normal = self._watch.state.level is PressureLevel.NORMAL
        limits = self._limits
        return limits.chunk_tokens if normal else limits.constrained_chunk_tokens

    def _observe(self, operation: Operation, before: BackendMemory) -> None:
        """Compare the measured peak with the price, and use the corrected model from now on."""
        reserved = self._ledger.reserved()
        facts = self._watch.facts(reserved)
        after = self._watch.measure()
        with suppress(UncalibratedShape):  # Then there is no estimate to correct.
            self._memory = self._memory.observe(operation, facts, reserved, before, after).model

    def _deliver(self, group: _Group, result: StepResult) -> None:
        rows = {row.id: row for row in group.rows}
        gone: list[Request] = []
        stopped: list[Request] = []
        done: list[tuple[Request, FinishReason]] = []
        for progress in result.rows:
            request = rows[progress.request_id]
            text, finish = request.advance(progress)
            if text:
                self._send(
                    Delta(request_id=request.id, text=text, completion_tokens=request.generated)
                )
            if finish is not None:
                done.append((request, finish))
                (stopped if progress.finish is None else gone).append(request)
        if done:
            self._remove(group, already_gone=gone, still_there=stopped)
        for request, finish in done:
            self._finish(
                request,
                RequestState.COMPLETED,
                Finished(request_id=request.id, finish_reason=finish, usage=request.usage),
            )

    def _remove(
        self,
        group: _Group,
        *,
        already_gone: Iterable[Request] = (),
        still_there: Iterable[Request] = (),
    ) -> None:
        """Take rows off the device, then shrink or release the reservation.

        The caller sends the final events of these rows afterwards.
        """
        gone, leaving = list(already_gone), list(still_there)
        for request in (*gone, *leaving):
            self._ledger.begin_release(request.reservation)
        for request in gone:
            group.rows.remove(request)
        staying = [row for row in group.rows if row not in leaving]
        before, usage = group.shape, self._watch.usage
        try:
            self._backend.synchronize()
            if not staying:
                self._destroy(group)
            elif leaving:
                self._backend.remove_rows(group.id, [row.id for row in leaving])
                self._observe(Operation("remove", before, _shape(staying), self._chunk), usage)
            self._backend.synchronize()
        except DeviceLost:
            raise
        except BackendError as error:
            self._lose(group, error, ending=leaving, released=gone)
            return
        group.rows = staying
        group.version += 1
        self._release((*gone, *leaving))
        if not staying:
            del self._groups[group.id]

    def _lose(
        self,
        group: _Group,
        error: BackendError,
        *,
        ending: Iterable[Request] = (),
        released: Iterable[Request] = (),
    ) -> None:
        """Clean up after a failure that cost one group. Other groups are intact.

        The caller ends the requests in `ending`, which are still rows of the group, and in
        `released`, which are not.
        """
        _log.warning("group %d was lost: %s", group.id, type(error).__name__)
        self._destroy(group)
        self._backend.release_unused()
        self._watch.measure()
        self._release((*group.rows, *released))
        del self._groups[group.id]
        if isinstance(error, AllocationFailed):
            self._watch.allocation_failed()
            self._watch.relieved()
        for request in group.rows:
            if request not in ending:
                self._finish(request, RequestState.FAILED, _device_failure(request))

    def _destroy(self, group: _Group) -> None:
        try:
            self._backend.destroy_group(group.id)
        except UnknownGroup:
            return  # Already gone, which is the goal.

    def _release(self, rows: Iterable[Request]) -> None:
        """Give back reservations. Only after the device has cleaned up."""
        for request in rows:
            self._ledger.begin_release(request.reservation)
            self._ledger.finish_release(request.reservation)
            request.reservation = None

    # Endings

    def _cancel(self, ids: Iterable[RequestId], reason: ReasonCode) -> None:
        code, message = _CANCEL_CODES.get(reason, _CANCELED)
        for request_id in ids:
            request = self._requests.get(request_id)
            if request is None:
                continue
            if request.group is not None:
                self._remove(self._groups[request.group], still_there=[request])
            self._finish(
                request,
                RequestState.CANCELED,
                Failed(request_id=request.id, code=code, message=message, reason=reason),
            )

    def _expire(self, request: Request) -> None:
        self._finish(
            request,
            RequestState.EXPIRED,
            Failed(
                request_id=request.id,
                code=ErrorCode.QUEUE_EXPIRED,
                message="The request waited too long to start.",
                reason=ReasonCode.EXPIRED,
            ),
        )

    def _finish(self, request: Request, state: RequestState, event: Finished | Failed) -> None:
        """The only place that ends a request, so there is exactly one final event."""
        request.move(state)
        del self._requests[request.id]
        with self._lock:
            self._ids.discard(request.id)
        _log.info("request %s: %s", request.id, state.value)
        self._send(event)

    def _drain(self, grace_s: float) -> None:
        until = self._clock.monotonic() + grace_s
        self._drain_until = until if self._drain_until is None else min(self._drain_until, until)
        self._set_state(WorkerState.DRAINING)
        idle = [r.id for r in self._requests.values() if r.group is None]
        self._cancel(idle, ReasonCode.CANCELED_SHUTDOWN)

    def _drained(self) -> bool:
        if self._drain_until is None:
            return False
        return not self._groups or self._clock.monotonic() >= self._drain_until

    def _fail(self, error: Exception) -> None:
        """Stop for good. The worker has to restart to get a usable device."""
        # Only the type is logged. A library message could quote its input.
        _log.error("the engine failed: %s", type(error).__name__)
        device = isinstance(error, BackendError)
        self._shut(
            RequestState.FAILED,
            ErrorCode.DEVICE_UNAVAILABLE if device else ErrorCode.ENGINE_ERROR,
            "The model stopped working. The request was interrupted.",
            ReasonCode.FAILED_DEVICE if device else ReasonCode.FAILED_WORKER,
        )
        self._set_state(WorkerState.FAILED, "The model stopped working.")

    def _shut(self, state: RequestState, code: ErrorCode, message: str, reason: ReasonCode) -> None:
        """Close the inbox, release everything, then end every request."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            inbox, self._inbox = self._inbox, []
        try:
            self._backend.close()
        except Exception as error:
            _log.error("closing the backend failed: %s", type(error).__name__)
        # By request, because a row that was just being removed has already left its group.
        self._release(r for r in self._requests.values() if r.reservation is not None)
        self._groups.clear()
        for request in self._requests.values():
            request.group = None
        self._end_all(state, code, message, reason)
        # Nothing runs any more, so late commands only touch requests that never started.
        for command in inbox:
            try:
                command()
            except Exception as error:
                _log.error("a late command failed: %s", type(error).__name__)
        self._end_all(state, code, message, reason)

    def _end_all(
        self, state: RequestState, code: ErrorCode, message: str, reason: ReasonCode
    ) -> None:
        for request in list(self._requests.values()):
            event = Failed(request_id=request.id, code=code, message=message, reason=reason)
            self._finish(request, state, event)

    # Small helpers

    def _send(self, message: ToGateway) -> None:
        try:
            self._emit(message)
        except Exception as error:
            if not self._closed:
                raise
            # A broken receiver must not stop the cleanup of the remaining requests.
            _log.error("an event was not delivered: %s", type(error).__name__)

    def _in_state(self, state: RequestState) -> list[Request]:
        return [request for request in self._requests.values() if request.state is state]

    def _send_queued(self, request: Request) -> None:
        self._send(
            Queued(
                request_id=request.id, prompt_tokens=request.prompt_tokens, reason=request.reason
            )
        )

    def _show_pressure(self) -> None:
        if self._drain_until is None:
            self._set_state(*_PRESSURE_STATES[self._watch.state.level])

    def _set_state(self, state: WorkerState, reason: str = "") -> None:
        if (state, reason) != (self._state, self._state_reason):
            self._state, self._state_reason = state, reason
            self._send(State(state=state, reason=reason))


def _within(limits: Limits, capabilities: Capabilities) -> Limits:
    """Lower the limits to what the backend can do.

    The policy cannot see a limit on rows per group, so `max_active` carries it. If the
    chunk size is fixed, the policy must plan with that size under pressure as well.
    """
    return replace(
        limits,
        max_groups=min(limits.max_groups, capabilities.max_groups),
        max_active=min(limits.max_active, capabilities.max_rows_per_group),
        constrained_chunk_tokens=limits.constrained_chunk_tokens
        if capabilities.dynamic_chunk
        else limits.chunk_tokens,
    )


def _shape(rows: Iterable[Request]) -> GroupShape:
    return GroupShape(tuple(row.shape for row in rows))


def _step_operation(group: _Group, chunk_tokens: int) -> Operation:
    """Label a step exactly as the policy prices it, or corrections would not reach it.

    A step that both reads prompts and decodes has one label, and so has the step that
    finishes a prompt.
    """
    reading = any(row.prompt_done < row.prompt_tokens for row in group.rows)
    kind: OperationKind = "prefill" if reading else "decode"
    return Operation(kind, group.shape, group.shape, chunk_tokens)


def _device_failure(request: Request) -> Failed:
    return Failed(
        request_id=request.id,
        code=ErrorCode.ENGINE_ERROR,
        message="The device could not continue this request.",
        reason=ReasonCode.FAILED_DEVICE,
    )


def _mib(size: int) -> str:
    return f"{-(-size // MIB):,}"
