"""Interfaces between parts of the gateway, so they can be built separately."""

from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol

from .enums import ReasonCode, RequestState, ServiceClass, WorkerState
from .messages import Control, Reply, RequestEvent, Submit
from .platform import Clock
from .requests import IntakeLimits, ModelProfile, RequestId
from .status import StatusReport


@dataclass(frozen=True, slots=True)
class Principal:
    """Who is calling."""

    client_id: str
    service_class: ServiceClass
    is_operator: bool = False


class Authenticator(Protocol):
    def authenticate(self, token: str | None) -> Principal:
        """Raise ApiError(INVALID_KEY) unless the bearer token is valid now."""
        ...

    def is_active(self, client_id: str) -> bool:
        """False once every key of this client is revoked.

        The gateway asks regularly and cancels the work of clients that are not active.
        """
        ...


class WorkerClient(Protocol):
    @property
    def state(self) -> WorkerState: ...

    @property
    def models(self) -> Sequence[str]:
        """Aliases this service runs, also while their worker loads, restarts or is stopped.

        Empty only before the first configuration is known.
        """
        ...

    def submit(self, request: Submit) -> AsyncIterator[RequestEvent]:
        """Events for one request, ending with Finished or Failed.

        Closing the iterator early cancels the request. A lost worker yields Failed.
        """
        ...

    async def cancel(self, request_id: RequestId, reason: ReasonCode) -> None: ...

    async def status(self) -> StatusReport: ...

    async def control(self, command: Control) -> Reply: ...


@dataclass(frozen=True, slots=True)
class RequestRecord:
    """One request as its owner may see it. Times are monotonic seconds."""

    id: RequestId
    public_id: str
    """The ID the client sent, or the internal ID if it sent none."""
    client_id: str
    model: str
    service_class: ServiceClass
    state: RequestState
    received_at: float
    reason: ReasonCode | None = None
    prompt_tokens: int | None = None
    completion_tokens: int = 0
    queued_at: float | None = None
    admitted_at: float | None = None
    first_text_at: float | None = None
    ended_at: float | None = None


class RequestRegistry(Protocol):
    """Current requests and a limited history. Holds no prompt or reply text."""

    def open(self, principal: Principal, public_id: str | None, model: str) -> RequestRecord:
        """Raise ApiError(DUPLICATE_REQUEST_ID) if this client still has the ID on record."""
        ...

    def record(self, request_id: RequestId, event: RequestEvent) -> RequestRecord:
        """Apply an event. The first final event wins and later ones change nothing."""
        ...

    def set_class(self, request_id: RequestId, service_class: ServiceClass) -> RequestRecord:
        """Note a new class, only after the engine has accepted it.

        An ended request keeps the class it ended with.
        """
        ...

    def find(self, principal: Principal, any_id: str) -> RequestRecord:
        """Clients look up their public ID, operators the internal ID.

        Raise ApiError(REQUEST_NOT_FOUND) for anything the caller may not see.
        """
        ...

    def list(self, principal: Principal) -> Sequence[RequestRecord]: ...


@dataclass(frozen=True, slots=True)
class GatewayContext:
    """Everything a route needs. Reach it through engine_app.gateway.deps."""

    authenticator: Authenticator
    worker: WorkerClient
    registry: RequestRegistry
    clock: Clock
    port: int
    profiles: Mapping[str, ModelProfile] = field(default_factory=dict)
    """By loaded alias. An alias without an entry uses the ModelProfile defaults."""
    intake: IntakeLimits = field(default_factory=IntakeLimits)
