"""JSON shapes of the operator routes. All times are seconds, rounded to milliseconds."""

import json
from collections.abc import Sequence

from engine_app.contracts.codec import to_json
from engine_app.contracts.enums import RequestState, ServiceClass
from engine_app.contracts.gateway import Principal, RequestRecord
from engine_app.contracts.status import StatusReport

from .reasons import EXPLANATIONS
from .registry import DecisionNote


def request_view(record: RequestRecord, caller: Principal, now: float) -> dict[str, object]:
    """One request. `id` is the ID that this caller uses in the address."""
    return {
        "id": record.id if caller.is_operator else record.public_id,
        "public_id": record.public_id,
        "client_id": record.client_id,
        "model": record.model,
        "service_class": record.service_class.value,
        "state": record.state.value,
        "reason": record.reason.value if record.reason else None,
        "reason_text": EXPLANATIONS[record.reason] if record.reason else None,
        "prompt_tokens": record.prompt_tokens,
        "completion_tokens": record.completion_tokens,
        "timings": timings(record, now),
    }


def timings(record: RequestRecord, now: float) -> dict[str, float | None]:
    end = now if record.ended_at is None else record.ended_at
    return {
        "queue_wait_s": _seconds(
            record.queued_at, end if record.admitted_at is None else record.admitted_at
        ),
        "prefill_s": _seconds(record.admitted_at, record.first_text_at),
        "time_to_first_text_s": _seconds(record.received_at, record.first_text_at),
        "total_s": _seconds(record.received_at, end),
    }


def _seconds(start: float | None, end: float | None) -> float | None:
    return None if start is None or end is None else round(end - start, 3)


def status_view(
    report: StatusReport,
    report_age_s: float | None,
    records: Sequence[RequestRecord],
    decisions: Sequence[DecisionNote],
    now: float,
) -> dict[str, object]:
    view: dict[str, object] = json.loads(to_json(report))
    return view | {
        "report_age_s": None if report_age_s is None else round(report_age_s, 3),
        "queue": _queue(records, now),
        "decisions": [
            {
                "age_s": _seconds(note.at, now),
                "request_id": note.request_id,
                "client_id": note.client_id,
                "state": note.state.value,
                "reason": note.reason.value,
            }
            for note in decisions
        ],
        "reasons": {code.value: text for code, text in EXPLANATIONS.items()},
    }


def _queue(records: Sequence[RequestRecord], now: float) -> dict[str, object]:
    waiting = sorted(
        (r for r in records if r.state is RequestState.QUEUED), key=lambda r: r.queued_at or 0.0
    )
    return {
        "waiting": len(waiting),
        "waiting_prompt_tokens": sum(r.prompt_tokens or 0 for r in waiting),
        "waiting_by_class": {
            c.value: sum(r.service_class is c for r in waiting) for c in ServiceClass
        },
        "requests": [
            {
                "id": r.id,
                "client_id": r.client_id,
                "service_class": r.service_class.value,
                "reason": r.reason.value if r.reason else None,
                "prompt_tokens": r.prompt_tokens,
                "queue_wait_s": _seconds(r.queued_at, now),
            }
            for r in waiting
        ],
    }
