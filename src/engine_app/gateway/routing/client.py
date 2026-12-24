"""The WorkerClient that the rest of the gateway sees when there are several workers."""

import asyncio
import logging
from collections.abc import AsyncGenerator, Sequence

from engine_app.contracts.enums import ReasonCode, ServiceClass, WorkerState
from engine_app.contracts.errors import ApiError, ErrorCode
from engine_app.contracts.gateway import Principal, RequestRegistry
from engine_app.contracts.messages import (
    ApplyBudget,
    Control,
    Failed,
    PauseGroup,
    PreviewBudget,
    Reply,
    RequestEvent,
    ResumeGroup,
    SetClass,
    Submit,
)
from engine_app.contracts.requests import RequestId
from engine_app.contracts.status import StatusReport
from engine_app.worker.registry import WorkerRegistry

from .budgets import BudgetControl
from .merge import GroupNumbers, merge_reports, merged_state

_log = logging.getLogger(__name__)

_ROUTER = Principal("routing", ServiceClass.INTERACTIVE, is_operator=True)
"""Lets the router look up any request by its internal ID. It never authenticates."""

_LOADING = (ErrorCode.LOADING, "The model is still loading. Try again later.", None)
_REFUSALS: dict[WorkerState, tuple[ErrorCode, str, ReasonCode | None]] = {
    WorkerState.STARTING: _LOADING,
    WorkerState.LOADING: _LOADING,
    WorkerState.DRAINING: (ErrorCode.DRAINING, "The model is stopping or stopped.", None),
    WorkerState.FAILED: (
        ErrorCode.DEVICE_UNAVAILABLE,
        "The model stopped working. Try again later.",
        ReasonCode.FAILED_WORKER,
    ),
}


class RoutingClient:
    """Sends each request to the worker of its model.

    `Submit` does not name the model, but every request is opened in the request registry
    first, together with its model. That record decides the worker.
    """

    def __init__(
        self,
        workers: WorkerRegistry,
        requests: RequestRegistry,
        *,
        status_timeout_s: float = 5.0,
        control_timeout_s: float = 10.0,
    ) -> None:
        """A busy worker shows its last report after 2 seconds, so wait longer than that."""
        self._workers = workers
        self._requests = requests
        self._status_timeout_s = status_timeout_s
        self._budgets = BudgetControl(workers, control_timeout_s)
        self._groups = GroupNumbers()
        self._routes: dict[RequestId, str] = {}
        """The alias of every request that is with a worker now."""

    @property
    def state(self) -> WorkerState:
        return merged_state([self._workers.state(alias) for alias in self._workers.aliases])

    @property
    def models(self) -> Sequence[str]:
        """Every alias of this service, also while its worker loads, restarts or is stopped.

        Otherwise a client would hear that the model does not exist, and would not try again.
        """
        return self._workers.aliases

    @property
    def restarts(self) -> int:
        """Of all workers together, also those that were stopped since. It never goes down."""
        return self._workers.restarts

    @property
    def status_at(self) -> float | None:
        """When the oldest part of a status report was measured. None if a part has no report.

        A worker without a process has nothing to report, so it does not count.
        """
        oldest = None
        for alias in self._workers.aliases:
            worker = self._workers.worker(alias)
            if worker is None or worker.ended:
                continue
            if (at := worker.status_at) is None:
                return None
            oldest = at if oldest is None else min(oldest, at)
        return oldest

    async def submit(self, request: Submit) -> AsyncGenerator[RequestEvent]:
        request_id = request.request_id
        try:
            alias = self._requests.find(_ROUTER, request_id).model
            if request_id in self._routes:
                raise ApiError(ErrorCode.DUPLICATE_REQUEST_ID, "This request is already running.")
            if alias not in self._workers.aliases:
                raise ApiError(ErrorCode.MODEL_NOT_FOUND, "There is no model with this name.")
        except ApiError as error:
            yield Failed(
                request_id=request_id, code=error.code, message=error.message, param=error.param
            )
            return
        state, worker = self._workers.state(alias), self._workers.worker(alias)
        if worker is None or state in _REFUSALS:
            code, message, reason = _REFUSALS[state]
            yield Failed(request_id=request_id, code=code, message=message, reason=reason)
            return

        self._routes[request_id] = alias
        events = worker.submit(request)
        try:
            async for event in events:
                yield event
        finally:
            del self._routes[request_id]
            # Leaving a loop does not close the iterator, and closing it is what cancels.
            if isinstance(events, AsyncGenerator):
                await events.aclose()

    async def cancel(self, request_id: RequestId, reason: ReasonCode) -> None:
        worker = self._workers.worker(self._routes.get(request_id, ""))
        if worker is not None:
            await worker.cancel(request_id, reason)

    async def status(self) -> StatusReport:
        aliases = self._workers.aliases
        running = [alias for alias in aliases if self._workers.worker(alias) is not None]
        reports = await asyncio.gather(*map(self._report, running))
        return merge_reports(
            {alias: self._workers.state(alias) for alias in aliases},
            dict(zip(running, reports, strict=True)),
            {alias: self._workers.held(alias) for alias in aliases},
            self._workers.budgets,
            self._workers.generation,
        )

    async def _report(self, alias: str) -> StatusReport | None:
        """None if the worker does not answer in time, so that it cannot hide the others."""
        worker, incarnation = self._workers.worker(alias), self._workers.incarnation(alias)
        if worker is None:
            return None
        try:
            async with asyncio.timeout(self._status_timeout_s):
                report = await worker.status()
        except Exception as error:
            _log.warning("model %s did not report its status: %s", alias, type(error).__name__)
            return None
        if self._workers.incarnation(alias) != incarnation:
            return None
        return self._groups.renumber(alias, incarnation, report)

    async def control(self, command: Control) -> Reply:
        match command:
            case PreviewBudget() | ApplyBudget():
                return await self._budgets.handle(command)
            case SetClass():
                worker = self._workers.worker(self._routes.get(command.request_id, ""))
                if worker is None:
                    return _error(command, ErrorCode.REQUEST_NOT_FOUND, "No such request.")
                return await worker.control(command)
            case PauseGroup() | ResumeGroup():
                found = self._groups.find(command.group_id)
                if found is not None:
                    alias, incarnation, group = found
                    worker = self._workers.worker(alias)
                    if worker is not None and self._workers.incarnation(alias) == incarnation:
                        return await worker.control(command.model_copy(update={"group_id": group}))
                return _error(command, ErrorCode.STALE_VERSION, "This group is gone.")


def _error(command: Control, code: ErrorCode, message: str) -> Reply:
    return Reply(call_id=command.call_id, error=code, message=message)
