"""Builds the HTTP application from discovered routes."""

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

from engine_app.contracts.errors import ApiError, ErrorCode
from engine_app.contracts.gateway import GatewayContext
from engine_app.discovery import route_registrars, ui_registrars

from .request_id import RequestIds


def error_response(error: ApiError, request_id: str | None = None) -> JSONResponse:
    headers = {}
    if error.status == 429 or error.retry_after_s is not None:
        headers["Retry-After"] = str(error.retry_after_s or 1)
    if error.status == 401:
        headers["WWW-Authenticate"] = "Bearer"
    if request_id is not None:
        headers["X-Request-ID"] = request_id
    return JSONResponse(error.envelope(request_id), status_code=error.status, headers=headers)


async def _handle(request: Request, error: Exception) -> JSONResponse:
    assert isinstance(error, ApiError)
    return error_response(error, getattr(request.state, "request_id", None))


async def _handle_unrouted(request: Request, error: Exception) -> JSONResponse:
    """An unknown address or a wrong method. No error code has these statuses."""
    assert isinstance(error, HTTPException)
    message = "There is nothing at this address."
    if error.status_code == 405:
        message = "This address does not accept this method."
    body = ApiError(ErrorCode.INVALID_REQUEST, message).envelope(request.state.request_id)
    return JSONResponse(body, status_code=error.status_code, headers=error.headers)


def create_app(context: GatewayContext) -> FastAPI:
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.state.context = context
    app.add_exception_handler(ApiError, _handle)
    app.add_exception_handler(HTTPException, _handle_unrouted)
    for register in [*route_registrars(), *ui_registrars()]:
        register(app)
    app.add_middleware(RequestIds)  # Last, so it is around everything.
    return app
