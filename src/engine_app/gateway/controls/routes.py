"""Operator routes that change a running service. PRD section 9.

The worker decides everything between two steps of the model, so that nothing can change
between its check and its action. These routes only translate.
"""

import uuid
from collections.abc import Mapping

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

import engine_app.ui.controls
from engine_app.contracts.enums import WorkerState
from engine_app.contracts.errors import ApiError, ErrorCode
from engine_app.contracts.gateway import GatewayContext
from engine_app.contracts.memory import MIB
from engine_app.contracts.messages import (
    ApplyBudget,
    Control,
    PauseGroup,
    PreviewBudget,
    Reply,
    ResumeGroup,
    SetClass,
)
from engine_app.gateway.deps import Context, Operator

from .body import BudgetChange, ClassChange, group_id, group_version, read

LOWEST_BUDGET_MIB = 1024
"""For a whole pool, from the table in PRD section 7."""

_NOT_READY = {
    WorkerState.STARTING: (ErrorCode.LOADING, "The model is still loading."),
    WorkerState.LOADING: (ErrorCode.LOADING, "The model is still loading."),
    WorkerState.FAILED: (ErrorCode.DEVICE_UNAVAILABLE, "The model is not running."),
}


async def _send(context: GatewayContext, command: Control) -> Reply:
    if (not_ready := _NOT_READY.get(context.worker.state)) is not None:
        raise ApiError(*not_ready)
    return await context.worker.control(command)


def _check(reply: Reply) -> None:
    if reply.error is not None:
        raise ApiError(reply.error, reply.message)


def _check_lowest(budget_mib: Mapping[str, int]) -> None:
    """The worker checks everything else. It may hold only a share, so it cannot check this."""
    for pool, size in budget_mib.items():
        if size < LOWEST_BUDGET_MIB:
            raise ApiError(
                ErrorCode.INVALID_REQUEST,
                f"A budget must be at least {LOWEST_BUDGET_MIB:,} MiB.",
                param=f"budget_mib.{pool}"[:64],
            )


def _call_id() -> str:
    return uuid.uuid4().hex


def _forecast(reply: Reply) -> dict[str, object]:
    """What the operator needs to choose another budget. Shown in MiB, rounded up."""
    projected: Mapping[str, int] = reply.projected
    return {
        "generation": reply.generation,
        "projected_mib": {pool: -(-size // MIB) for pool, size in projected.items()},
        "blockers": list(reply.blockers),
    }


def register(app: FastAPI) -> None:
    engine_app.ui.controls.register(app)

    @app.patch("/api/requests/{request_id}")
    async def change_class(
        request_id: str, request: Request, context: Context, operator: Operator
    ) -> dict[str, str]:
        change = await read(request, ClassChange)
        record = context.registry.find(operator, request_id)
        reply = await _send(
            context,
            SetClass(call_id=_call_id(), request_id=record.id, service_class=change.service_class),
        )
        if reply.error is ErrorCode.REQUEST_NOT_FOUND:
            # The gateway knows it, so it has ended or its tokens are still being counted.
            raise ApiError(ErrorCode.INVALID_STATE, "The request is not waiting in the queue.")
        _check(reply)
        context.registry.set_class(record.id, change.service_class)
        return {"id": record.id, "service_class": change.service_class.value}

    async def switch(
        context: GatewayContext, command: PauseGroup | ResumeGroup
    ) -> dict[str, object]:
        _check(await _send(context, command))
        return {"id": command.group_id, "paused": isinstance(command, PauseGroup)}

    @app.post("/api/groups/{group}/pause")
    async def pause(
        group: str, request: Request, context: Context, _: Operator
    ) -> dict[str, object]:
        known, version = group_id(group), group_version(request)
        return await switch(
            context, PauseGroup(call_id=_call_id(), group_id=known, version=version)
        )

    @app.post("/api/groups/{group}/resume")
    async def resume(
        group: str, request: Request, context: Context, _: Operator
    ) -> dict[str, object]:
        known, version = group_id(group), group_version(request)
        return await switch(
            context, ResumeGroup(call_id=_call_id(), group_id=known, version=version)
        )

    @app.put("/api/settings")
    async def settings(request: Request, context: Context, _: Operator) -> JSONResponse:
        change = await read(request, BudgetChange)
        _check_lowest(change.budget_mib)
        budgets = {pool: size * MIB for pool, size in change.budget_mib.items()}
        kind = ApplyBudget if change.mode == "apply" else PreviewBudget
        reply = await _send(
            context, kind(call_id=_call_id(), budgets=budgets, generation=change.generation)
        )
        if reply.error is None:
            applied = change.mode == "apply"
            return JSONResponse({"applied": applied, "message": reply.message, **_forecast(reply)})
        error = ApiError(reply.error, reply.message)
        envelope = error.envelope(getattr(request.state, "request_id", None))
        if reply.error in (ErrorCode.UNSAFE_BUDGET, ErrorCode.STALE_VERSION):
            envelope["details"] = _forecast(reply)
        return JSONResponse(envelope, status_code=error.status)
