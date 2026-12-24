"""Reads what an operator sends. Every mistake becomes an ApiError in the usual envelope."""

import re
from typing import Annotated, Literal

from fastapi import Request
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from engine_app.contracts.enums import ServiceClass
from engine_app.contracts.errors import ApiError, ErrorCode

MAX_BODY_BYTES = 16 * 1024
_NUMBER = re.compile(r"[0-9]{1,15}")
_VERSION = re.compile(r'"([0-9]{1,15})"|([0-9]{1,15})')


class _Body(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ClassChange(_Body):
    service_class: ServiceClass


class BudgetChange(_Body):
    mode: Literal["preview", "apply"]
    """Always named, so that nobody applies a budget by leaving something out."""
    generation: int = Field(strict=True, ge=0)
    budget_mib: dict[str, Annotated[int, Field(strict=True, ge=1, le=2**40)]]
    """Whole MiB per pool ID. A pool that is not named keeps its budget."""


async def read[T: BaseModel](request: Request, model: type[T]) -> T:
    body = bytearray()
    async for part in request.stream():
        body += part
        if len(body) > MAX_BODY_BYTES:
            raise ApiError(ErrorCode.BODY_TOO_LARGE, "The request body is too large.")
    try:
        return model.model_validate_json(bytes(body))
    except ValidationError as error:
        # Name the field, never the value.
        first = error.errors(include_url=False, include_input=False, include_context=False)[0]
        field = ".".join(map(str, first["loc"]))[:64] or None
        if first["type"] == "extra_forbidden":
            message = f"The field {field} is not supported."
            raise ApiError(ErrorCode.UNSUPPORTED_FIELD, message, param=field) from None
        message = f"The field {field} is missing or not valid." if field else "Send a JSON object."
        raise ApiError(ErrorCode.INVALID_REQUEST, message, param=field) from None


def group_id(text: str) -> int:
    if not _NUMBER.fullmatch(text):
        raise ApiError(ErrorCode.REQUEST_NOT_FOUND, "There is no such group.")
    return int(text)


def group_version(request: Request) -> int:
    """The version in If-Match, with or without quotes. "*" would defeat the check."""
    found = _VERSION.fullmatch(request.headers.get("if-match", "").strip())
    if found is None:
        raise ApiError(
            ErrorCode.INVALID_REQUEST,
            "Send the version of the group from the status in the If-Match header.",
            param="If-Match",
        )
    return int(found[1] or found[2])
