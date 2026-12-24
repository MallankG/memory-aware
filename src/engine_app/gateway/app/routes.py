"""GET /readyz: whether a request would be accepted now, at least into the queue."""

from fastapi import FastAPI

from engine_app.contracts.enums import WorkerState
from engine_app.contracts.errors import ApiError, ErrorCode
from engine_app.gateway.deps import Context

_NOT_READY = {
    WorkerState.STARTING: (ErrorCode.LOADING, "The model is starting."),
    WorkerState.LOADING: (ErrorCode.LOADING, "The model is loading."),
    WorkerState.CRITICAL: (ErrorCode.CRITICAL_PRESSURE, "Memory is critically low."),
    WorkerState.DRAINING: (ErrorCode.DRAINING, "The service is stopping."),
    WorkerState.FAILED: (ErrorCode.DEVICE_UNAVAILABLE, "The model is not running."),
}


def register(app: FastAPI) -> None:
    @app.get("/readyz")
    async def readyz(context: Context) -> dict[str, str]:
        state = context.worker.state
        if not state.accepts_requests:
            code, message = _NOT_READY[state]
            raise ApiError(code, message, retry_after_s=1)
        return {"status": state.value}
