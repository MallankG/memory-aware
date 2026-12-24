"""Builds the export field by field.

Every field is named here, and every value is a number, a boolean or a word from a closed
set. Nothing is copied and then cleaned, so a new field in a contract stays out until
someone adds it on purpose.
"""

from collections.abc import Iterable, Mapping
from datetime import UTC, datetime

from fastapi import FastAPI
from prometheus_client import Counter

from engine_app.contracts.enums import (
    PressureLevel,
    ReasonCode,
    RequestState,
    ServiceClass,
    WorkerState,
)
from engine_app.contracts.gateway import GatewayContext
from engine_app.contracts.requests import IntakeLimits, Limits, Settings
from engine_app.contracts.status import GroupStatus, PoolStatus, RequestStatus, StatusReport
from engine_app.gateway.metrics.gauges import restarts
from engine_app.gateway.metrics.labels import (
    OTHER,
    PRESSURE_SOURCES,
    SENSORS,
    known,
    number,
    one_of,
    optional,
    pool_labels,
)
from engine_app.gateway.metrics.recorder import Noted, Recorder
from engine_app.gateway.metrics.status import Reading

FORMAT = 1
MAX_ROWS = 100
"""Most entries in one list of the export. The totals beside them are complete."""

LIMITS = (
    "max_active",
    "max_groups",
    "queue_requests",
    "queue_requests_per_client",
    "queue_prompt_tokens",
    "max_padding_percent",
    "comfort_percent",
    "protect_after_bypasses",
    "reserve_prompt_tokens",
    "reserve_output_tokens",
    "chunk_tokens",
    "constrained_chunk_tokens",
)
INTAKE = ("body_bytes", "waiting_bodies", "tokenization_jobs", "stream_events", "stream_bytes")

LEFT_OUT = (
    "prompts, replies and stop strings",
    "keys and key hashes",
    "client names",
    "request IDs and group IDs",
    "model aliases, file locations and revisions",
    "pool names, replaced by the kind of pool",
    "error and state messages, replaced by codes",
    "host name, user name, folders and environment values",
    "unknown values, shown as 'other'",
)


def provide_settings(app: FastAPI, settings: Settings) -> None:
    """Called by the serve command, because GatewayContext does not carry the settings.

    Without this call the export says that the settings are not available.
    """
    app.state.diagnostics_settings = settings


def provided_settings(app: FastAPI) -> Settings | None:
    found = getattr(app.state, "diagnostics_settings", None)
    return found if isinstance(found, Settings) else None


def build(
    context: GatewayContext,
    recorder: Recorder,
    reading: Reading | None,
    settings: Settings | None,
    versions: Mapping[str, object],
    machine: Mapping[str, object],
) -> dict[str, object]:
    now = context.clock.monotonic()
    report = None if reading is None else reading.report
    return {
        "format": FORMAT,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "left_out": list(LEFT_OUT),
        "not_available": _not_available(context, reading, settings),
        "versions": dict(versions),
        "machine": dict(machine),
        "settings": {
            "port": number(context.port),
            "intake": _numbers(context.intake, INTAKE),
            "service": None if settings is None else _settings(settings, report),
        },
        "worker": {
            "state": known(WorkerState, context.worker.state),
            "restarts": restarts(context.worker),
            "models": len(context.worker.models),
        },
        "status": None if reading is None else _status(reading, now),
        "decisions": {
            "started": _totals(recorder.admitted),
            "waiting": _totals(recorder.delayed),
            "ended": _totals(recorder.ended),
            "recent": [
                {
                    "age_s": _age(now, item.at),
                    "class": item.service_class,
                    "what": item.what,
                    "reason": item.reason,
                }
                for item in recorder.decisions
            ],
        },
        "errors": {
            "answered": _totals(recorder.api_error_count),
            "recent_answered": [
                {"age_s": _age(now, item.at), "code": item.code} for item in recorder.api_errors
            ],
            "recent_requests": [_request_error(now, item) for item in recorder.errors],
        },
    }


def _not_available(
    context: GatewayContext, reading: Reading | None, settings: Settings | None
) -> list[str]:
    missing = ["graphics processor name"]
    if reading is None:
        missing.append("worker status")
    if settings is None:
        missing.append("service settings")
    if restarts(context.worker) is None:
        missing.append("worker restarts")
    return missing


def _numbers(source: Limits | IntakeLimits, fields: Iterable[str]) -> dict[str, object]:
    return {name: number(getattr(source, name)) for name in fields}


def _settings(settings: Settings, report: StatusReport | None) -> dict[str, object]:
    labels = pool_labels(() if report is None else report.pools)
    budgets = settings.budget_mib
    timeouts = settings.limits.queue_timeout_s
    return {
        # A list, because names typed into the settings file can share the label "other".
        "budget_mib": "auto"
        if budgets is None
        else [
            {"pool": labels.get(pool, OTHER), "mib": number(size)}
            for pool, size in list(budgets.items())[:MAX_ROWS]
        ],
        "limits": _numbers(settings.limits, LIMITS),
        "queue_timeout_s": {name.value: number(timeouts.get(name)) for name in ServiceClass},
        "shutdown_grace_s": number(settings.shutdown_grace_s),
    }


def _status(reading: Reading, now: float) -> dict[str, object]:
    report = reading.report
    labels = pool_labels(report.pools)
    # Group IDs stay out. The position in the list connects a request with its group.
    groups = report.groups[:MAX_ROWS]
    position = {group.id: index for index, group in enumerate(groups)}
    return {
        "age_s": _age(now, reading.at),
        "state": known(WorkerState, report.state),
        "generation": number(report.generation),
        "pressure": known(PressureLevel, report.pressure),
        "pressure_source": one_of(PRESSURE_SOURCES, report.pressure_source),
        "missing_sensors": sorted({one_of(SENSORS, name) for name in report.missing_sensors}),
        "pools": [_pool(pool, labels) for pool in report.pools[:MAX_ROWS]],
        # Without the aliases. The order is that of the service.
        "workers": [
            {"state": known(WorkerState, item.state), "share": _sizes(item.share, labels)}
            for item in report.workers[:MAX_ROWS]
        ],
        "groups_total": len(report.groups),
        "groups": [_group(group, labels) for group in groups],
        "requests_total": len(report.requests),
        "requests": [_request(request, labels, position) for request in report.requests[:MAX_ROWS]],
    }


def _pool(pool: PoolStatus, labels: Mapping[str, str]) -> dict[str, object]:
    return {
        "pool": labels[pool.id],
        "total": number(pool.total),
        "budget": number(pool.budget),
        "baseline": number(pool.baseline),
        "in_use": number(pool.in_use),
        "reserved": number(pool.reserved),
        "available": number(pool.available),
        "projected_peak": number(pool.projected_peak),
    }


def _group(group: GroupStatus, labels: Mapping[str, str]) -> dict[str, object]:
    return {
        "class": known(ServiceClass, group.service_class),
        "paused": group.paused is True,
        "rows": len(group.request_ids),
        "padding_percent": number(group.padding_percent),
        "reserved": _sizes(group.reserved, labels),
    }


def _request(
    request: RequestStatus, labels: Mapping[str, str], position: Mapping[int, int]
) -> dict[str, object]:
    group = request.group_id
    return {
        "class": known(ServiceClass, request.service_class),
        "state": known(RequestState, request.state),
        "reason": optional(ReasonCode, request.reason),
        "group": None if group is None else position.get(group),
        "prompt_tokens": number(request.prompt_tokens),
        "generated_tokens": number(request.generated_tokens),
        "max_output_tokens": number(request.max_output_tokens),
        "projected": _sizes(request.projected, labels),
    }


def _sizes(sizes: Mapping[str, int], labels: Mapping[str, str]) -> list[dict[str, object]]:
    return [
        {"pool": labels.get(pool, OTHER), "bytes": number(size)}
        for pool, size in list(sizes.items())[:MAX_ROWS]
    ]


def _totals(counter: Counter) -> list[dict[str, object]]:
    """The counts behind GET /metrics, so the two never disagree."""
    return [
        {**sample.labels, "count": number(sample.value)}
        for family in counter.collect()
        for sample in family.samples
        if sample.name.endswith("_total")
    ]


def _request_error(now: float, item: Noted) -> dict[str, object]:
    return {
        "age_s": _age(now, item.at),
        "class": item.service_class,
        "outcome": item.what,
        "reason": item.reason,
        "code": item.code,
    }


def _age(now: float, then: float) -> float:
    return round(max(0.0, now - then), 1)
