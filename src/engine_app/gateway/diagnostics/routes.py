"""GET /api/diagnostics for the operator: one JSON file to attach to a bug report."""

import asyncio
import json

from fastapi import FastAPI, Response

from engine_app.gateway.deps import Context, Operator
from engine_app.gateway.diagnostics.export import build, provided_settings
from engine_app.gateway.diagnostics.machine import machine, versions
from engine_app.gateway.metrics.recorder import observe


def register(app: FastAPI) -> None:
    observer = observe(app)

    @app.get("/api/diagnostics")
    async def diagnostics(who: Operator, context: Context) -> Response:
        reading, installed, hardware = await asyncio.gather(
            observer.status.read(), asyncio.to_thread(versions), asyncio.to_thread(machine)
        )
        export = build(
            context, observer.recorder, reading, provided_settings(app), installed, hardware
        )
        return Response(
            json.dumps(export, indent=2, allow_nan=False),
            media_type="application/json",
            headers={
                "Cache-Control": "no-store",
                "Content-Disposition": 'attachment; filename="engine-diagnostics.json"',
            },
        )
