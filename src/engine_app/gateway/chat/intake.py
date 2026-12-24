"""Reads request bodies within the intake limits."""

import asyncio
import json
from collections.abc import Coroutine
from typing import Any, NoReturn

from starlette.datastructures import Headers
from starlette.types import Receive

from engine_app.contracts.errors import ApiError, ErrorCode
from engine_app.contracts.platform import Clock
from engine_app.contracts.requests import IntakeLimits

BODY_TIMEOUT_S = 30.0
"""A stalled upload may not keep its place forever."""


class ClientGone(Exception):
    """The client closed the connection."""


class Slot:
    """One place for a body that the worker has not tokenized yet."""

    def __init__(self, intake: "Intake") -> None:
        self._intake: Intake | None = intake

    def release(self) -> None:
        if self._intake is not None:
            self._intake.waiting -= 1
            self._intake = None


class Intake:
    def __init__(self) -> None:
        self.waiting = 0

    def enter(self, limits: IntakeLimits) -> Slot:
        if self.waiting >= limits.waiting_bodies:
            raise ApiError(
                ErrorCode.INTAKE_FULL, "Too many requests are being read. Try again shortly."
            )
        self.waiting += 1
        return Slot(self)


async def finish(*tasks: asyncio.Task[Any]) -> None:
    """Cancel tasks and wait until their cleanup is done."""
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


async def _within[T](clock: Clock, seconds: float, work: Coroutine[Any, Any, T]) -> T:
    task = asyncio.create_task(work)
    timer = asyncio.create_task(clock.sleep(seconds))
    try:
        await asyncio.wait({task, timer}, return_when=asyncio.FIRST_COMPLETED)
        if not task.done():
            raise TimeoutError
        return task.result()
    finally:
        await finish(task, timer)


def _too_large(limit: int) -> ApiError:
    return ApiError(ErrorCode.BODY_TOO_LARGE, f"The body may have at most {limit} bytes.")


def check_declared_size(headers: Headers, limit: int) -> None:
    """Refuse early when the client admits the size. read_body does not trust this value."""
    declared = headers.get("content-length", "")
    # The digit count comes first, because int() refuses very long numbers.
    if declared.isdecimal() and (len(declared) > 18 or int(declared) > limit):
        raise _too_large(limit)


async def _read(receive: Receive, limit: int) -> bytes:
    body = bytearray()
    while True:
        message = await receive()
        if message["type"] == "http.disconnect":
            raise ClientGone
        chunk = message.get("body", b"")
        if len(body) + len(chunk) > limit:
            raise _too_large(limit)
        body += chunk
        if not message.get("more_body", False):
            return bytes(body)


async def read_body(receive: Receive, limit: int, clock: Clock) -> bytes:
    try:
        return await _within(clock, BODY_TIMEOUT_S, _read(receive, limit))
    except TimeoutError:
        raise ApiError(ErrorCode.INVALID_REQUEST, "The body did not arrive in time.") from None


class _Refused(ValueError):
    """Its text is safe to show."""


def _object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    found = dict(pairs)
    if len(found) != len(pairs):
        raise _Refused("The body has an object with a repeated field.")
    return found


def _constant(_: str) -> NoReturn:
    raise _Refused("The body has a number that JSON does not allow.")


def parse_json(body: bytes) -> object:
    """Strict JSON. Errors never quote the body."""
    try:
        parsed: object = json.loads(
            body.decode("utf-8"), object_pairs_hook=_object, parse_constant=_constant
        )
        return parsed
    except _Refused as error:
        message = str(error)
    except RecursionError:
        message = "The body is nested too deeply."
    except ValueError:  # Bad UTF-8, bad JSON, or an integer with thousands of digits.
        message = "The body is not valid JSON in UTF-8."
    raise ApiError(ErrorCode.INVALID_REQUEST, message)
