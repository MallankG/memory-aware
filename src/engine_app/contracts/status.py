"""Shape of GET /api/status. The status page and the worker both depend on it."""

from dataclasses import dataclass, field
from typing import Literal

from .backend import GroupId
from .enums import PressureLevel, ReasonCode, RequestState, ServiceClass, WorkerState
from .memory import Bytes, PoolId, PoolKind
from .requests import RequestId


@dataclass(frozen=True, slots=True)
class PoolStatus:
    id: PoolId
    kind: PoolKind
    total: int
    budget: int
    baseline: int
    in_use: int | None
    """Measured. None when the sensor is unavailable."""
    reserved: int
    """Forecast, not a measurement."""
    available: int | None


@dataclass(frozen=True, slots=True)
class RequestStatus:
    id: RequestId
    client_id: str
    service_class: ServiceClass
    state: RequestState
    reason: ReasonCode | None
    group_id: GroupId | None
    prompt_tokens: int
    generated_tokens: int
    max_output_tokens: int
    projected: Bytes = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class GroupStatus:
    id: GroupId
    service_class: ServiceClass
    version: int
    paused: bool
    request_ids: tuple[RequestId, ...]
    reserved: Bytes
    padding_percent: float


@dataclass(frozen=True, slots=True)
class StatusReport:
    state: WorkerState
    state_reason: str
    model: str | None
    generation: int
    pressure: PressureLevel
    pressure_source: Literal["native", "estimated"]
    missing_sensors: tuple[str, ...] = ()
    pools: tuple[PoolStatus, ...] = ()
    groups: tuple[GroupStatus, ...] = ()
    requests: tuple[RequestStatus, ...] = ()
