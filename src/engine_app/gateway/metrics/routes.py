"""GET /metrics for the operator, in the Prometheus text format."""

from fastapi import FastAPI, Response
from prometheus_client import CONTENT_TYPE_PLAIN_0_0_4, generate_latest

from engine_app.gateway.deps import Context, Operator
from engine_app.gateway.metrics.gauges import snapshot
from engine_app.gateway.metrics.recorder import observe


def register(app: FastAPI) -> None:
    observer = observe(app)

    @app.get("/metrics")
    async def metrics(who: Operator, context: Context) -> Response:
        """Always 200, so the counters stay readable when the worker is not."""
        reading = await observer.status.read()
        now = snapshot(context.worker, reading, context.clock.monotonic())
        return Response(
            generate_latest(observer.recorder.registry) + generate_latest(now),
            media_type=CONTENT_TYPE_PLAIN_0_0_4,
            headers={"Cache-Control": "no-store"},
        )
