"""GET /api/requests, GET and DELETE /api/requests/{id}, GET /api/status."""

from fastapi import FastAPI
from fastapi.responses import JSONResponse

from engine_app.gateway.deps import Caller, Context, Operator

from .registry import Registry
from .views import request_view, status_view
from .worker_calls import Canceler, StatusReader


def register(app: FastAPI) -> None:
    reader, canceler = StatusReader(), Canceler()

    @app.get("/api/requests")
    async def list_requests(caller: Caller, context: Context) -> JSONResponse:
        now = context.clock.monotonic()
        newest_first = reversed(context.registry.list(caller))
        return JSONResponse({"requests": [request_view(r, caller, now) for r in newest_first]})

    @app.get("/api/requests/{request_id}")
    async def get_request(request_id: str, caller: Caller, context: Context) -> JSONResponse:
        record = context.registry.find(caller, request_id)
        return JSONResponse(request_view(record, caller, context.clock.monotonic()))

    @app.delete("/api/requests/{request_id}")
    async def cancel_request(request_id: str, caller: Caller, context: Context) -> JSONResponse:
        record = context.registry.find(caller, request_id)
        if not record.state.is_final:
            await canceler.cancel(context, caller, record)
            record = context.registry.find(caller, request_id)
        return JSONResponse(
            request_view(record, caller, context.clock.monotonic()),
            status_code=200 if record.state.is_final else 202,
        )

    @app.get("/api/status")
    async def status(caller: Operator, context: Context) -> JSONResponse:
        report, age_s = await reader.read(context)
        registry = context.registry
        decisions = registry.decisions() if isinstance(registry, Registry) else ()
        return JSONResponse(
            status_view(report, age_s, registry.list(caller), decisions, context.clock.monotonic())
        )
