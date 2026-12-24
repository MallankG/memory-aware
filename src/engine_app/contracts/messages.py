"""Messages between gateway and worker, and their framing.

A frame is a 4-byte big-endian length followed by that many bytes of UTF-8 JSON.
"""

import struct
from collections.abc import Iterator
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from .backend import GroupId, ModelInfo
from .enums import FinishReason, ReasonCode, ServiceClass, WorkerState
from .errors import ErrorCode, ProtocolError
from .requests import ChatMessage, Limits, ModelRef, RequestId, Sampling, Usage
from .status import StatusReport

PROTOCOL_VERSION = 1
MAX_FRAME_BYTES = 16 * 1024 * 1024
_HEADER = struct.Struct(">I")


class _Message(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")
    protocol_version: int = PROTOCOL_VERSION


class _Control(_Message):
    """A command answered by exactly one Reply or Status with the same call_id."""

    call_id: str


class Hello(_Message):
    type: Literal["hello"] = "hello"


class Load(_Message):
    type: Literal["load"] = "load"
    model: ModelRef
    budgets: dict[str, int] | None = None
    """Bytes per pool, or None for automatic."""
    limits: Limits = Limits()
    first_generation: int = Field(default=1, ge=1)
    first_group_id: GroupId = Field(default=1, ge=1)
    """Where this process starts to count. A process that replaces another gets higher numbers
    than the old one can have reached, so an old edit never matches. See docs/adr/0028."""
    victim_order: int = Field(default=0, ge=0, le=4)
    """Half seconds to wait at critical pressure before the first victim.

    Workers that share memory get different numbers, so that one event does not cancel work
    in all of them. docs/adr/0026 says when the wait ends early.
    """


class Submit(_Message):
    type: Literal["submit"] = "submit"
    request_id: RequestId
    client_id: str
    service_class: ServiceClass
    messages: tuple[ChatMessage, ...] = Field(repr=False)
    max_output_tokens: int = Field(ge=1)
    sampling: Sampling = Sampling()
    stop: tuple[str, ...] = Field(default=(), repr=False)


class Cancel(_Message):
    """Harmless for a finished or unknown request."""

    type: Literal["cancel"] = "cancel"
    request_id: RequestId
    reason: ReasonCode = ReasonCode.CANCELED_CLIENT


class SetClass(_Control):
    type: Literal["set_class"] = "set_class"
    request_id: RequestId
    service_class: ServiceClass


class PauseGroup(_Control):
    type: Literal["pause_group"] = "pause_group"
    group_id: GroupId
    version: int


class ResumeGroup(_Control):
    type: Literal["resume_group"] = "resume_group"
    group_id: GroupId
    version: int


class PreviewBudget(_Control):
    type: Literal["preview_budget"] = "preview_budget"
    budgets: dict[str, int]
    generation: int


class ApplyBudget(_Control):
    type: Literal["apply_budget"] = "apply_budget"
    budgets: dict[str, int]
    generation: int


class GetStatus(_Control):
    type: Literal["get_status"] = "get_status"


class Drain(_Message):
    type: Literal["drain"] = "drain"
    grace_s: float = Field(ge=0)


class Ready(_Message):
    """Sent once, after a successful Load."""

    type: Literal["ready"] = "ready"
    model: ModelInfo


class State(_Message):
    type: Literal["state"] = "state"
    state: WorkerState
    reason: str = ""


class Queued(_Message):
    """Sent on entry to the queue and again when the wait reason changes."""

    type: Literal["queued"] = "queued"
    request_id: RequestId
    prompt_tokens: int
    reason: ReasonCode | None = None


class Admitted(_Message):
    type: Literal["admitted"] = "admitted"
    request_id: RequestId
    prompt_tokens: int
    reason: ReasonCode


class Delta(_Message):
    type: Literal["delta"] = "delta"
    request_id: RequestId
    text: str = Field(repr=False)
    completion_tokens: int
    """Total generated so far."""


class Finished(_Message):
    type: Literal["finished"] = "finished"
    request_id: RequestId
    finish_reason: FinishReason
    usage: Usage


class Failed(_Message):
    type: Literal["failed"] = "failed"
    request_id: RequestId
    code: ErrorCode
    message: str
    reason: ReasonCode | None = None
    param: str | None = None


class Status(_Message):
    type: Literal["status"] = "status"
    call_id: str
    report: StatusReport


class Reply(_Message):
    type: Literal["reply"] = "reply"
    call_id: str
    error: ErrorCode | None = None
    message: str = ""
    projected: dict[str, int] = Field(default_factory=dict)
    blockers: tuple[RequestId, ...] = ()
    generation: int | None = None


class Heartbeat(_Message):
    type: Literal["heartbeat"] = "heartbeat"


type ToWorker = Annotated[
    Hello
    | Load
    | Submit
    | Cancel
    | SetClass
    | PauseGroup
    | ResumeGroup
    | PreviewBudget
    | ApplyBudget
    | GetStatus
    | Drain,
    Field(discriminator="type"),
]
type RequestEvent = Queued | Admitted | Delta | Finished | Failed
"""Finished and Failed are final. Exactly one of them ends every Submit."""
type ToGateway = Annotated[
    Hello
    | Ready
    | State
    | Queued
    | Admitted
    | Delta
    | Finished
    | Failed
    | Status
    | Reply
    | Heartbeat,
    Field(discriminator="type"),
]
type Control = SetClass | PauseGroup | ResumeGroup | PreviewBudget | ApplyBudget

_TO_WORKER: TypeAdapter[ToWorker] = TypeAdapter(ToWorker)
_TO_GATEWAY: TypeAdapter[ToGateway] = TypeAdapter(ToGateway)


def encode(message: ToWorker | ToGateway) -> bytes:
    body = message.model_dump_json().encode()
    if len(body) > MAX_FRAME_BYTES:
        raise ProtocolError("message is too large")
    return _HEADER.pack(len(body)) + body


def _decode[T](adapter: TypeAdapter[T], body: bytes) -> T:
    try:
        return adapter.validate_json(body)
    except ValidationError as error:
        # Error locations are safe to show. Input values are not.
        where = sorted({".".join(map(str, e["loc"])) or e["type"] for e in error.errors()})
        raise ProtocolError(f"invalid message: {', '.join(where)}") from None


def decode_for_worker(body: bytes) -> ToWorker:
    return _decode(_TO_WORKER, body)


def decode_for_gateway(body: bytes) -> ToGateway:
    return _decode(_TO_GATEWAY, body)


def check_version(message: ToWorker | ToGateway) -> None:
    if message.protocol_version != PROTOCOL_VERSION:
        raise ProtocolError(
            f"protocol version {message.protocol_version} does not match {PROTOCOL_VERSION}"
        )


class FrameReader:
    """Turns arbitrary byte chunks into message bodies."""

    def __init__(self) -> None:
        self._buffer = bytearray()

    def feed(self, data: bytes) -> Iterator[bytes]:
        self._buffer += data
        while len(self._buffer) >= _HEADER.size:
            (length,) = _HEADER.unpack_from(self._buffer)
            if length > MAX_FRAME_BYTES:
                raise ProtocolError("message is too large")
            end = _HEADER.size + length
            if len(self._buffer) < end:
                return
            body = bytes(self._buffer[_HEADER.size : end])
            del self._buffer[:end]
            yield body
