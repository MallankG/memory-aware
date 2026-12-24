"""A small service for testing the harness: `create_app` with the fake context in uvicorn.

Run as `python stand_in.py PORT`. Routes that another package has not delivered yet are replaced
by the shortest version that a client understands. Real routes always win.
"""

import json
import signal
import sys
from collections.abc import AsyncIterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI
from fastapi.responses import JSONResponse, StreamingResponse

from engine_app.contracts.enums import ServiceClass
from engine_app.contracts.messages import Delta, Failed, Finished, Submit
from engine_app.contracts.requests import ChatMessage, ModelRef
from engine_app.gateway.deps import Caller, Context
from engine_app.gateway.factory import create_app
from engine_app.gateway.fake import fake_context
from engine_app.platforms.common.system_clock import SystemClock
from engine_app.worker.fake import Script

ALIAS = "coder"
BREAK = "please fail"


def script(request: Submit) -> Script:
    return Script(fail_after=2 if BREAK in request.messages[-1].content else None)


def add_missing_routes(app: FastAPI) -> None:
    present = {getattr(route, "path", None) for route in app.routes}

    async def ready() -> dict[str, str]:
        return {"status": "ready"}

    async def models(caller: Caller) -> dict[str, Any]:
        return {"object": "list", "data": [{"id": ALIAS, "object": "model", "created": 0}]}

    async def chat(body: dict[str, Any], caller: Caller, context: Context) -> Any:
        submit = Submit(
            request_id="req_1",
            client_id=caller.client_id,
            service_class=ServiceClass.NORMAL,
            messages=tuple(ChatMessage(m["role"], m["content"]) for m in body["messages"]),
            max_output_tokens=16,
        )
        base = {"id": "req_1", "created": 0, "model": ALIAS}

        async def events() -> AsyncIterator[str]:
            def chunk(delta: dict[str, str], finish: str | None) -> str:
                choice = {"index": 0, "delta": delta, "finish_reason": finish}
                part = {**base, "object": "chat.completion.chunk", "choices": [choice]}
                return f"data: {json.dumps(part)}\n\n"

            async for event in context.worker.submit(submit):
                match event:
                    case Delta():
                        yield chunk({"content": event.text}, None)
                    case Finished():
                        yield chunk({}, event.finish_reason)
                        yield "data: [DONE]\n\n"
                    case Failed():
                        error = {"code": event.code, "message": event.message}
                        yield f"data: {json.dumps({'error': error})}\n\n"
                    case _:
                        yield ": waiting\n\n"

        if body.get("stream"):
            return StreamingResponse(events(), media_type="text/event-stream")
        seen = [event async for event in context.worker.submit(submit)]
        text = "".join(event.text for event in seen if isinstance(event, Delta))
        message = {"role": "assistant", "content": text}
        choice = {"index": 0, "message": message, "finish_reason": "stop"}
        return JSONResponse({**base, "object": "chat.completion", "choices": [choice]})

    if "/readyz" not in present:
        app.get("/readyz")(ready)
    if "/v1/models" not in present:
        app.get("/v1/models")(models)
    if "/v1/chat/completions" not in present:
        app.post("/v1/chat/completions")(chat)


def main() -> int:
    port = int(sys.argv[1])
    context = fake_context(SystemClock(), ModelRef(ALIAS, "fake", Path("x"), "0"), script)
    app = create_app(replace(context, port=port))
    add_missing_routes(app)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="info"))
    # Uvicorn raises the stop signal again after its shutdown. Without a handler that would end
    # this process as killed instead of with exit code 0.
    signals = [signal.SIGINT, signal.SIGTERM]
    if sys.platform == "win32":
        signals.append(signal.SIGBREAK)
    for number in signals:
        signal.signal(number, lambda *_: None)
    server.run()
    print("stopped cleanly", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
