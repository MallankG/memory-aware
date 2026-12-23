"""What the G1 evaluator needs to know about a benchmark, independent of any file format.

Times are whole microseconds since the start of the run. Sizes are whole bytes. Whole numbers
keep every comparison with a threshold exact.
"""

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum

from engine_app.contracts.enums import RequestState, ServiceClass


class System(StrEnum):
    ENGINE = "engine"
    FIFO = "fifo"
    """The first-in-first-out control."""
    MLX_LM = "mlx_lm"
    """Unmodified MLX-LM."""


class Trace(StrEnum):
    MIXED = "mixed"
    UNIFORM = "uniform"
    PADDING_HEAVY = "padding_heavy"


class RunStatus(StrEnum):
    COMPLETED = "completed"
    """The replay reached its end. Single requests may still have failed."""
    FAILED = "failed"
    """The system under test stopped the run, for example by crashing."""
    ABORTED = "aborted"
    """Something else stopped the run, for example a power cut or the operator."""


@dataclass(frozen=True, slots=True)
class RequestRecord:
    id: str
    service_class: ServiceClass
    review: bool
    """True for the long review whose completion time G1 compares."""
    arrival_us: int
    """When the trace scheduled the request, not when it was accepted."""
    prompt_tokens: int
    max_output_tokens: int
    outcome: RequestState
    first_text_us: int | None
    end_us: int
    output_tokens: int

    @property
    def completed(self) -> bool:
        return self.outcome is RequestState.COMPLETED

    @property
    def plan(self) -> tuple[str, str, bool, int, int, int]:
        """The part fixed by the trace. It must be the same for every system in a pair."""
        return (
            self.id,
            self.service_class.value,
            self.review,
            self.arrival_us,
            self.prompt_tokens,
            self.max_output_tokens,
        )


@dataclass(frozen=True, slots=True)
class Environment:
    machine: str
    memory_bytes: int
    os: str
    power_mode: str
    versions: tuple[tuple[str, str], ...]
    """Sorted name and version pairs."""


@dataclass(frozen=True, slots=True)
class Run:
    source: str
    """Where the record came from, for messages."""
    trace: Trace
    pair: int
    system: System
    status: RunStatus
    status_reason: str
    started_at: datetime
    environment: Environment
    model: str
    budget_bytes: int | None
    planned_requests: int
    peak_gpu_bytes: int | None
    allocation_failures: int | None
    requests: tuple[RequestRecord, ...]


@dataclass(frozen=True, slots=True)
class Manifest:
    """Decisions the owner makes before any run."""

    reference_machine: str
    default_model: str
    first_text_limit_us: int
    limit_confirmed_by: str | None
    limit_confirmed_at: datetime | None


@dataclass(frozen=True, slots=True)
class ResultSet:
    manifest: Manifest | None
    runs: tuple[Run, ...]
    problems: tuple[str, ...] = ()
    """Anything that could not be read. One problem keeps every criterion incomplete."""
