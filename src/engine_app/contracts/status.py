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
    projected_peak: int | None = None
    """Forecast of the most the pool will use while the running requests finish.

    None means not known, never zero.
    """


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
class WorkerStatus:
    """One of several workers."""

    model: str
    """The alias."""
    state: WorkerState
    state_reason: str = ""
    share: Bytes = field(default_factory=dict)
    """The most it may use of each pool. Empty once its process has certainly ended."""


@dataclass(frozen=True, slots=True)
class StatusReport:
    """The state of one worker, or of the whole service if `workers` is not empty.

    Without `workers`, every field describes the only worker. With `workers`, no field
    describes one chosen model:
    - `state` is the best state of all workers, because one is enough to accept requests
    - `state_reason` names the model before each reason
    - `model` lists every loaded alias, separated by ", "
    - `generation` counts changes of the shared budget
    - `pressure` is the worst level of the loaded workers. `pressure_source` is "native"
      only if it is for all of them
    - `missing_sensors` holds what any of them is missing
    - `pools`, `groups` and `requests` cover all workers. In a pool, `total`, `budget` and
      `available` describe the shared memory once, and the other sizes are sums. Every size
      of a "cells" pool is a sum, because each worker has its own cells
    """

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
    workers: tuple[WorkerStatus, ...] = ()
