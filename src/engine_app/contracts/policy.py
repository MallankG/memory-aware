"""Input and output of the scheduling policy. No text and no token IDs belong here."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal, Protocol

from .backend import GroupId
from .enums import PressureLevel, ReasonCode, ServiceClass
from .memory import Bytes, GroupShape, MemoryModel, PoolFacts, PoolId, RowShape
from .platform import PressureMarks
from .requests import Limits, RequestId


@dataclass(frozen=True, slots=True)
class WaitingRequest:
    id: RequestId
    client_id: str
    service_class: ServiceClass
    shape: RowShape
    arrival: int
    """Increases with every request. Never changes, even if the class does."""
    expires_at: float
    bypasses: int = 0


@dataclass(frozen=True, slots=True)
class ActiveRow:
    id: RequestId
    shape: RowShape
    admitted: int
    """Increases with every admission. Used to find the newest row."""
    prompt_done: int = 0
    generated: int = 0


@dataclass(frozen=True, slots=True)
class GroupState:
    id: GroupId
    service_class: ServiceClass
    rows: tuple[ActiveRow, ...]
    last_dispatch: int = 0
    """Dispatch counter value when this group last ran."""
    paused: bool = False
    version: int = 0

    @property
    def shape(self) -> GroupShape:
        return GroupShape(tuple(row.shape for row in self.rows))


@dataclass(frozen=True, slots=True)
class PressureState:
    level: PressureLevel = PressureLevel.NORMAL
    admissions: Literal["open", "one", "closed"] = "open"
    """The value "one" allows a single trial admission during recovery."""
    since: float = 0.0
    healthy_readings: int = 0


@dataclass(frozen=True, slots=True)
class PressureInput:
    """Everything needed to update PressureState after one reading."""

    now: float
    reading_at: float
    available_percent: Mapping[PoolId, int]
    """Rounded down. Empty when core readings are missing."""
    native_level: PressureLevel | None
    """None when the platform only estimates pressure."""
    native_at: float | None
    within_budget: bool
    allocation_failed: bool = False
    trial_admitted: bool = False


@dataclass(frozen=True, slots=True)
class Snapshot:
    now: float
    generation: int
    """Configuration generation."""
    memory: Mapping[PoolId, PoolFacts]
    waiting: tuple[WaitingRequest, ...] = ()
    groups: tuple[GroupState, ...] = ()
    pressure: PressureState = field(default_factory=PressureState)
    cycle_position: int = 0
    next_group_id: GroupId = 1


@dataclass(frozen=True, slots=True)
class Admission:
    request_id: RequestId
    group_id: GroupId
    new_group: bool


@dataclass(frozen=True, slots=True)
class Dispatch:
    group_id: GroupId
    chunk_tokens: int


@dataclass(frozen=True, slots=True)
class Decision:
    """Why one waiting request was treated as it was."""

    request_id: RequestId
    reason: ReasonCode
    projected: Bytes = field(default_factory=dict)
    """Projected peak of the best plan considered."""


@dataclass(frozen=True, slots=True)
class Plan:
    """Apply in field order: expire, cancel, admit, then dispatch."""

    expired: tuple[RequestId, ...] = ()
    victims: tuple[RequestId, ...] = ()
    """At most one per plan, so memory can be measured again."""
    admissions: tuple[Admission, ...] = ()
    dispatch: Dispatch | None = None
    decisions: tuple[Decision, ...] = ()
    bypassed: tuple[RequestId, ...] = ()
    """One entry per younger request admitted ahead. An ID may repeat."""
    cycle_position: int = 0


class Policy(Protocol):
    """Implemented by module-level functions in engine_app.policy."""

    def decide(self, snapshot: Snapshot, limits: Limits, memory: MemoryModel) -> Plan: ...

    def check_alone(
        self,
        shape: RowShape,
        facts: Mapping[PoolId, PoolFacts],
        limits: Limits,
        memory: MemoryModel,
    ) -> Bytes | None:
        """None if the request fits an idle engine, else the minimum budget it needs."""
        ...

    def update_pressure(
        self, state: PressureState, reading: PressureInput, marks: PressureMarks
    ) -> PressureState: ...
