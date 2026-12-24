"""Checks around every route: only local callers, and no private text in errors."""

import logging

from fastapi import FastAPI
from starlette.datastructures import Headers
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from engine_app.config.logs import describe_error
from engine_app.contracts.errors import ApiError, ErrorCode
from engine_app.contracts.gateway import GatewayContext
from engine_app.gateway.factory import error_response

logger = logging.getLogger(__name__)

_NAMES = ("localhost", "127.0.0.1", "[::1]")


async def _refuse(error: ApiError, scope: Scope, receive: Receive, send: Send) -> None:
    request_id = scope.get("state", {}).get("request_id")
    await error_response(error, request_id)(scope, receive, send)


class LocalOnly:
    """Refuses requests that a web page or a rebound DNS name could have caused (SEC-1).

    Programs send no Origin and pass. Bodies and streams are not touched.
    """

    def __init__(self, app: ASGIApp, port: int) -> None:
        self._app = app
        self._port = port
        self._hosts = {f"{name}:{port}" for name in _NAMES}
        if port == 80:  # Clients leave out the standard port.
            self._hosts.update(_NAMES)
        self._origins = {f"http://{host}" for host in self._hosts}

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        problem = None if scope["type"] == "lifespan" else self._problem(Headers(scope=scope))
        if problem is None:
            await self._app(scope, receive, send)
        elif scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008})
        else:
            await _refuse(problem, scope, receive, send)

    def _problem(self, headers: Headers) -> ApiError | None:
        hosts = headers.getlist("host")
        if len(hosts) != 1 or hosts[0].lower() not in self._hosts:
            return ApiError(
                ErrorCode.INVALID_REQUEST,
                f"This Host is not allowed. Use http://127.0.0.1:{self._port}.",
                param="Host",
            )
        if any(origin.lower() not in self._origins for origin in headers.getlist("origin")):
            return ApiError(
                ErrorCode.INVALID_REQUEST,
                "Web pages from other origins may not use this service.",
                param="Origin",
            )
        return None


class PrivateErrors:
    """Answers unexpected exceptions here, before the server logs their text (SEC-4)."""

    def __init__(self, app: ASGIApp) -> None:
        self._app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return
        started = False

        async def watch(message: Message) -> None:
            nonlocal started
            started = started or message["type"] == "http.response.start"
            await send(message)

        try:
            await self._app(scope, receive, watch)
            return
        except Exception as error:
            logger.error("A route failed: %s", describe_error(error))
        if started:
            # Outside the handler, so this is not chained to the original. The server then
            # closes the connection, and the client sees that the answer is cut off.
            raise RuntimeError("a route failed after its answer had started")
        failure = ApiError(ErrorCode.ENGINE_ERROR, "The service failed unexpectedly.")
        await _refuse(failure, scope, receive, send)


def register(app: FastAPI) -> None:
    context: GatewayContext = app.state.context
    app.add_middleware(PrivateErrors)
    app.add_middleware(LocalOnly, port=context.port)
