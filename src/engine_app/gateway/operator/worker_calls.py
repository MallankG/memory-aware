"""Calls to a worker that may be slow, restarting or gone. None of them can block a route."""

import asyncio
import logging
from dataclasses import replace

from engine_app.contracts.enums import PressureLevel, ReasonCode, RequestState, WorkerState
from engine_app.contracts.errors import ApiError
from engine_app.contracts.gateway import GatewayContext, Principal, RequestRecord, WorkerClient
from engine_app.contracts.platform import Clock
from engine_app.contracts.status import StatusReport

ANSWER_WAIT_S = 0.5
"""How long a route waits for the worker."""
GIVE_UP_S = 15.0
"""A step can take seconds. After this time a status call counts as lost."""
RETRY_S = 0.1
MAX_RETRY_S = 5.0

_log = logging.getLogger(__name__)

_STATE_TEXT = {
    WorkerState.STARTING: "The model process is starting.",
    WorkerState.LOADING: "The model is loading.",
    WorkerState.READY: "",
    WorkerState.CONSTRAINED: "Memory is low. New work waits in the queue.",
    WorkerState.CRITICAL: "Memory is critically low. New requests are refused.",
    WorkerState.DRAINING: "The service is stopping.",
    WorkerState.FAILED: "The model process has failed.",
}
_WITHOUT_MODEL = {WorkerState.STARTING, WorkerState.LOADING, WorkerState.FAILED}


def measured_at(worker: WorkerClient, clock: Clock) -> float:
    """When the report that `status()` just returned was made.

    During a long step, a client answers with an older report. The contract does not say how
    old, so a client can tell it with an optional `status_at`.
    """
    at = getattr(worker, "status_at", None)
    return at if isinstance(at, float) else clock.monotonic()


async def _done_within[T](clock: Clock, seconds: float, task: asyncio.Task[T]) -> bool:
    """Wait for a task without canceling it when time runs out."""
    timer = asyncio.create_task(clock.sleep(seconds))
    try:
        await asyncio.wait({task, timer}, return_when=asyncio.FIRST_COMPLETED)
    finally:
        timer.cancel()
    return task.done()


class StatusReader:
    """Asks for one report at a time and remembers the last one."""

    def __init__(self) -> None:
        self._last: tuple[StatusReport, float, float] | None = None
        """The report, when it was made and when it arrived."""
        self._call: tuple[asyncio.Task[None], float] | None = None

    async def read(self, context: GatewayContext) -> tuple[StatusReport, float | None]:
        """A report and its age in seconds. The age is None if the worker sent no report."""
        clock, asked_at = context.clock, context.clock.monotonic()
        if self._call is not None and asked_at - self._call[1] >= GIVE_UP_S:
            self._call[0].cancel()
            self._call = None
        if self._call is None or self._call[0].done():
            self._call = asyncio.create_task(self._ask(context)), asked_at
        await _done_within(clock, ANSWER_WAIT_S, self._call[0])

        now, state = clock.monotonic(), context.worker.state
        if self._last is not None:
            report, at, arrived = self._last
            if arrived >= asked_at:
                return report, now - at
            if state not in _WITHOUT_MODEL:
                if report.state is not state:
                    report = replace(report, state=state, state_reason=_STATE_TEXT[state])
                return report, now - at
            # Its groups and memory went away with the old process.
            self._last = None
        return _without_report(state, next(iter(context.worker.models), None)), None

    async def _ask(self, context: GatewayContext) -> None:
        try:
            report = await context.worker.status()
        except Exception as error:
            # Only the type is logged. A message could quote private data.
            _log.warning("the worker gave no status: %s", type(error).__name__)
        else:
            clock = context.clock
            self._last = report, measured_at(context.worker, clock), clock.monotonic()


def _without_report(state: WorkerState, model: str | None) -> StatusReport:
    return StatusReport(
        state=state,
        state_reason=_STATE_TEXT[state] or "The model process has not reported yet.",
        model=model,
        generation=0,
        pressure=PressureLevel.UNKNOWN,
        pressure_source="estimated",
        missing_sensors=("available_memory", "process_memory", "pressure"),
    )


class Canceler:
    """Sends cancellations, and repeats one that the worker cannot have noticed."""

    def __init__(self) -> None:
        self._running: dict[str, tuple[asyncio.Task[None], asyncio.Event]] = {}

    async def cancel(
        self, context: GatewayContext, caller: Principal, record: RequestRecord
    ) -> None:
        """Return after the first attempt, at most ANSWER_WAIT_S later."""
        if record.id not in self._running:
            tried = asyncio.Event()
            task = asyncio.create_task(self._stop(context, caller, record, tried))
            self._running[record.id] = task, tried
            task.add_done_callback(lambda _: self._running.pop(record.id))
        await self._running[record.id][1].wait()

    async def _stop(
        self,
        context: GatewayContext,
        caller: Principal,
        record: RequestRecord,
        tried: asyncio.Event,
    ) -> None:
        reason = ReasonCode.CANCELED_OPERATOR if caller.is_operator else ReasonCode.CANCELED_CLIENT
        address = record.id if caller.is_operator else record.public_id
        pause = RETRY_S
        while True:
            # The worker ignores a cancel for a request it has not received yet. Only an event
            # for the request proves that it has.
            known = record.state is not RequestState.VALIDATING
            sent = await self._send(context, record.id, reason)
            tried.set()
            if sent and known:
                return
            if not sent:
                pause = min(2 * pause, MAX_RETRY_S)
            while True:
                await context.clock.sleep(pause)
                try:
                    current = context.registry.find(caller, address)
                except ApiError:
                    return
                if current.id != record.id or current.state.is_final:
                    return
                if not sent or current.state is not RequestState.VALIDATING:
                    record = current
                    break

    @staticmethod
    async def _send(context: GatewayContext, request_id: str, reason: ReasonCode) -> bool:
        async def send() -> bool:
            try:
                await context.worker.cancel(request_id, reason)
            except Exception as error:
                _log.warning("a cancellation was not sent: %s", type(error).__name__)
                return False
            return True

        task = asyncio.create_task(send())
        if await _done_within(context.clock, ANSWER_WAIT_S, task):
            return task.result()
        task.cancel()
        return False
