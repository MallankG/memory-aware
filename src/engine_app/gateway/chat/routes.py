"""POST /v1/chat/completions and GET /v1/models."""

from typing import Annotated
from uuid import uuid4

from fastapi import Depends, FastAPI, Request, Response

from engine_app.gateway.chat.exchange import Exchange
from engine_app.gateway.chat.intake import Intake
from engine_app.gateway.chat.validation import REQUEST_ID
from engine_app.gateway.deps import Caller, Context


async def name_request(request: Request) -> str:
    """Choose the ID for every reply, including one that refuses the key."""
    sent = request.headers.get("x-request-id", "")
    name: str = sent if REQUEST_ID.fullmatch(sent) else f"req_{uuid4().hex}"
    request.state.request_id = name
    return name


RequestName = Annotated[str, Depends(name_request)]


def register(app: FastAPI) -> None:
    intake = Intake()

    # RequestName comes before Caller, so a refused key also gets an ID.
    @app.post("/v1/chat/completions")
    async def chat_completions(
        name: RequestName, caller: Caller, context: Context, request: Request
    ) -> Response:
        # The exchange reads the body itself, after the checks that do not need it.
        return Exchange(context, intake, caller, name, request.headers)

    @app.get("/v1/models")
    async def models(
        name: RequestName, caller: Caller, context: Context, response: Response
    ) -> dict[str, object]:
        response.headers["X-Request-ID"] = name
        return {
            "object": "list",
            "data": [
                {"id": alias, "object": "model", "created": 0, "owned_by": "local"}
                for alias in context.worker.models
            ],
        }
