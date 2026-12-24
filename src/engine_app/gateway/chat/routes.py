"""POST /v1/chat/completions and GET /v1/models."""

from typing import Annotated

from fastapi import Depends, FastAPI, Request, Response

from engine_app.gateway.chat.exchange import Exchange
from engine_app.gateway.chat.intake import Intake
from engine_app.gateway.deps import Caller, Context


async def name_request(request: Request) -> str:
    name: str = request.state.request_id
    return name


RequestName = Annotated[str, Depends(name_request)]


def register(app: FastAPI) -> None:
    intake = Intake()

    @app.post("/v1/chat/completions")
    async def chat_completions(
        name: RequestName, caller: Caller, context: Context, request: Request
    ) -> Response:
        # The exchange reads the body itself, after the checks that do not need it.
        return Exchange(context, intake, caller, name, request.headers)

    @app.get("/v1/models")
    async def models(caller: Caller, context: Context) -> dict[str, object]:
        return {
            "object": "list",
            "data": [
                {"id": alias, "object": "model", "created": 0, "owned_by": "local"}
                for alias in context.worker.models
            ],
        }
