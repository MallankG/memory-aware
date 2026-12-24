"""The whole gateway on fakes, in its own process, so that all its output can be searched.

python -m gateway.auth.marker_gateway ROOT safe|uvicorn
Prints its port. The routes under /test stand in for the chat API and fail in every way.
"""

import asyncio
import gc
import json
import logging
import socket
import sys
from collections.abc import AsyncIterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import uvicorn
from config.private_platform import PrivatePlatform
from fastapi import Request
from fastapi.responses import StreamingResponse

from engine_app.config.logs import log_config
from engine_app.contracts.messages import Delta, Submit
from engine_app.contracts.requests import ChatMessage, ModelRef
from engine_app.gateway.auth.authenticator import KeyAuthenticator
from engine_app.gateway.auth.store import KeyStore
from engine_app.gateway.deps import Caller, Context
from engine_app.gateway.factory import create_app
from engine_app.gateway.fake import fake_context
from engine_app.platforms.common.system_clock import SystemClock
from engine_app.worker.fake import Script

logger = logging.getLogger("test.routes")


def main(root: str, logs: str) -> None:
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen()
    port = listener.getsockname()[1]
    # The reply repeats the prompt, so one marker covers both.
    context = fake_context(
        SystemClock(),
        ModelRef("coder", "fake", Path("x"), "0"),
        lambda request: Script(pieces=(request.messages[0].content,)),
    )
    keys = KeyAuthenticator(KeyStore(PrivatePlatform(Path(root))))
    app = create_app(replace(context, authenticator=keys, port=port))

    @app.post("/test/chat")
    async def chat(request: Request, who: Caller, context: Context) -> StreamingResponse:
        body = json.loads(await request.body())
        text, fail = body["text"], body.get("fail")
        logger.debug("a request of %d characters", len(text))
        if fail == "before":
            raise ValueError(f"cannot use {text} from {request.headers['authorization']}")
        if fail == "logged":
            try:
                raise ValueError(text)
            except ValueError:
                logger.exception("handled")
        if fail == "task":

            async def lost() -> None:
                raise ValueError(text)

            task: Any = asyncio.create_task(lost())
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            del task
            gc.collect()  # Now asyncio reports the exception nobody read.
        record = context.registry.open(who, None, "coder")
        message = Submit(
            request_id=record.id,
            client_id=who.client_id,
            service_class=who.service_class,
            messages=(ChatMessage("user", text),),
            max_output_tokens=8,
        )
        logger.debug("%r %r", message, who)

        async def reply() -> AsyncIterator[str]:
            async for event in context.worker.submit(message):
                if isinstance(event, Delta):
                    yield event.text
                    if fail == "during":
                        raise ValueError(text)

        return StreamingResponse(reply())

    @app.post("/test/stop")
    async def stop() -> None:
        server.should_exit = True

    options: dict[str, Any] = {"log_config": log_config("debug")} if logs == "safe" else {}
    server = uvicorn.Server(uvicorn.Config(app, log_level="debug", **options))
    print(port, flush=True)
    server.run(sockets=[listener])


if __name__ == "__main__":
    main(*sys.argv[1:])
