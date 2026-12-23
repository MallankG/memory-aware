"""FastAPI dependencies shared by all routes."""

from typing import Annotated

from fastapi import Depends, Request

from engine_app.contracts.errors import ApiError, ErrorCode
from engine_app.contracts.gateway import GatewayContext, Principal


def get_context(request: Request) -> GatewayContext:
    context: GatewayContext = request.app.state.context
    return context


Context = Annotated[GatewayContext, Depends(get_context)]


def require_caller(request: Request, context: Context) -> Principal:
    """Any valid key, client or operator."""
    scheme, _, token = request.headers.get("authorization", "").partition(" ")
    return context.authenticator.authenticate(token.strip() if scheme.lower() == "bearer" else None)


Caller = Annotated[Principal, Depends(require_caller)]


def require_operator(caller: Caller) -> Principal:
    if not caller.is_operator:
        raise ApiError(ErrorCode.INSUFFICIENT_SCOPE, "This needs the operator key.")
    return caller


Operator = Annotated[Principal, Depends(require_operator)]
