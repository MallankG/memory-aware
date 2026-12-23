"""Closed vocabularies shared by every module."""

from enum import StrEnum


class ServiceClass(StrEnum):
    INTERACTIVE = "interactive"
    NORMAL = "normal"
    BACKGROUND = "background"

    @property
    def rank(self) -> int:
        """Higher means more urgent."""
        return {"background": 0, "normal": 1, "interactive": 2}[self.value]


class PressureLevel(StrEnum):
    NORMAL = "normal"
    CONSTRAINED = "constrained"
    CRITICAL = "critical"
    UNKNOWN = "unknown"


class RequestState(StrEnum):
    VALIDATING = "validating"
    QUEUED = "queued"
    PREFILL = "prefill"
    DECODE = "decode"
    PAUSED = "paused"
    COMPLETED = "completed"
    CANCELED = "canceled"
    FAILED = "failed"
    EXPIRED = "expired"
    REJECTED = "rejected"

    @property
    def is_final(self) -> bool:
        return not STATE_TRANSITIONS[self]


_S = RequestState
STATE_TRANSITIONS: dict[RequestState, frozenset[RequestState]] = {
    _S.VALIDATING: frozenset({_S.QUEUED, _S.REJECTED, _S.CANCELED, _S.FAILED}),
    _S.QUEUED: frozenset({_S.PREFILL, _S.CANCELED, _S.EXPIRED, _S.FAILED}),
    _S.PREFILL: frozenset({_S.DECODE, _S.PAUSED, _S.COMPLETED, _S.CANCELED, _S.FAILED}),
    _S.DECODE: frozenset({_S.PAUSED, _S.COMPLETED, _S.CANCELED, _S.FAILED}),
    _S.PAUSED: frozenset({_S.PREFILL, _S.DECODE, _S.CANCELED, _S.FAILED}),
    _S.COMPLETED: frozenset(),
    _S.CANCELED: frozenset(),
    _S.FAILED: frozenset(),
    _S.EXPIRED: frozenset(),
    _S.REJECTED: frozenset(),
}


class WorkerState(StrEnum):
    STARTING = "starting"
    LOADING = "loading"
    READY = "ready"
    CONSTRAINED = "constrained"
    CRITICAL = "critical"
    DRAINING = "draining"
    FAILED = "failed"

    @property
    def accepts_requests(self) -> bool:
        """True when new work may at least enter the queue."""
        return self in (WorkerState.READY, WorkerState.CONSTRAINED)


class FinishReason(StrEnum):
    STOP = "stop"
    LENGTH = "length"


class ReasonCode(StrEnum):
    ADMITTED_JOIN = "admitted_join"
    ADMITTED_NEW_GROUP = "admitted_new_group"
    WAIT_MEMORY = "wait_memory"
    WAIT_INTERACTIVE_RESERVE = "wait_interactive_reserve"
    WAIT_GROUP_SLOT = "wait_group_slot"
    WAIT_ROW_SLOT = "wait_row_slot"
    WAIT_PADDING = "wait_padding"
    WAIT_PRESSURE = "wait_pressure"
    WAIT_PROTECTED_REQUEST = "wait_protected_request"
    WAIT_EXCLUSIVE = "wait_exclusive"
    REJECT_CONTEXT = "reject_context"
    REJECT_BUDGET = "reject_budget"
    REJECT_QUEUE_FULL = "reject_queue_full"
    EXPIRED = "expired"
    CANCELED_CLIENT = "canceled_client"
    CANCELED_OPERATOR = "canceled_operator"
    CANCELED_PRESSURE = "canceled_pressure"
    CANCELED_SLOW_CONSUMER = "canceled_slow_consumer"
    CANCELED_SHUTDOWN = "canceled_shutdown"
    FAILED_DEVICE = "failed_device"
    FAILED_WORKER = "failed_worker"
