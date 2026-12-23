"""GET /healthz: the gateway process is alive. Says nothing about the model."""

from fastapi import FastAPI


def register(app: FastAPI) -> None:
    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}
