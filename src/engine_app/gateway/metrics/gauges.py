"""Turns the state of the worker into gauges, new for every scrape."""

from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping
from typing import Protocol, runtime_checkable

from prometheus_client import CollectorRegistry
from prometheus_client.core import GaugeMetricFamily, Metric

from engine_app.contracts.enums import PressureLevel, RequestState, ServiceClass, WorkerState
from engine_app.contracts.gateway import WorkerClient
from engine_app.contracts.status import PoolStatus, StatusReport
from engine_app.gateway.metrics.labels import (
    OTHER,
    PRESSURE_SOURCES,
    SENSORS,
    every,
    known,
    model_labels,
    number,
    one_of,
    pool_labels,
)
from engine_app.gateway.metrics.status import Reading

type _Counts = dict[tuple[str, ...], int]
type _Values = dict[tuple[str, ...], int | float | None]
"""One entry per label set. None leaves the series out."""

_ACTIVE = ("validating", "queued", "prefill", "decode", "paused", OTHER)


@runtime_checkable
class CountsRestarts(Protocol):
    """Optional part of a worker client. The contract has no restart count.

    Only the supervisor sees every restart. Watching the state from here would miss any
    that happens between two scrapes.
    """

    @property
    def restarts(self) -> int: ...


def restarts(worker: WorkerClient) -> int | float | None:
    return number(worker.restarts) if isinstance(worker, CountsRestarts) else None


class _Once:
    """A collector for one scrape."""

    def __init__(self, families: list[Metric]) -> None:
        self._families = families

    def collect(self) -> Iterable[Metric]:
        return self._families


def snapshot(worker: WorkerClient, reading: Reading | None, now: float) -> CollectorRegistry:
    families = [
        _one_hot(
            "engine_worker_state",
            "State of the worker, or the best state of several.",
            "state",
            WorkerState,
            worker.state,
        ),
        _model_states(worker, reading),
        _plain(
            "engine_status_available",
            "1 if the worker gave a recent status. If 0, the gauges that need one are absent.",
            0 if reading is None else 1,
        ),
    ]
    if (count := restarts(worker)) is not None:
        # Kept by the supervisor in this process, so it only grows.
        restarted = Metric("engine_worker_restarts", "Restarts of the worker.", "counter")
        restarted.add_sample("engine_worker_restarts_total", {}, count)
        families.append(restarted)
    if reading is not None:
        age = max(0.0, now - reading.at)
        families.append(_plain("engine_status_age_seconds", "Age of the worker status.", age))
        families += _from_report(reading.report)
    registry = CollectorRegistry()
    registry.register(_Once(families))
    return registry


def _model_states(worker: WorkerClient, reading: Reading | None) -> Metric:
    """Which model has a problem. With several, only a recent report can tell."""
    labels = model_labels(worker.models)
    found: list[tuple[str, object]] = []
    if reading is not None and reading.report.workers:
        found = [(item.model, item.state) for item in reading.report.workers]
    elif len(worker.models) == 1:
        found = [(worker.models[0], worker.state)]
    states = every(WorkerState)
    counts: _Counts = {}
    for alias, state in found:
        model = labels.get(alias, OTHER)
        for name in states:
            counts.setdefault((model, name), 0)
        counts[model, one_of(states, state)] += 1
    return _family("engine_model_state", "Workers by model and state.", ("model", "state"), counts)


def _from_report(report: StatusReport) -> list[Metric]:
    missing = {one_of(SENSORS, sensor) for sensor in report.missing_sensors}
    source = one_of(PRESSURE_SOURCES, report.pressure_source)
    return [
        _one_hot("engine_pressure", "Memory pressure.", "level", PressureLevel, report.pressure),
        _family(
            "engine_pressure_source",
            "Where the pressure level comes from.",
            ("source",),
            {(name,): int(name == source) for name in (*PRESSURE_SOURCES, OTHER)},
        ),
        _family(
            "engine_sensor_missing",
            "1 if a memory or pressure reading is missing.",
            ("sensor",),
            {(name,): int(name in missing) for name in (*SENSORS, OTHER)},
        ),
        *_work(report),
        *_pools(report),
    ]


def _work(report: StatusReport) -> list[Metric]:
    classes = every(ServiceClass)
    requests: _Counts = {(name, state): 0 for name in classes for state in _ACTIVE}
    for request in report.requests:
        state = one_of(_ACTIVE, known(RequestState, request.state))
        requests[known(ServiceClass, request.service_class), state] += 1
    groups: _Counts = {(name, paused): 0 for name in classes for paused in ("no", "yes")}
    rows: _Counts = {(name,): 0 for name in classes}
    padding: _Values = {(name,): 0 for name in classes}
    for group in report.groups:
        name = known(ServiceClass, group.service_class)
        groups[name, "yes" if group.paused else "no"] += 1
        rows[name,] += len(group.request_ids)
        padding[name,] = max(padding[name,] or 0, number(group.padding_percent) or 0)
    return [
        _family(
            "engine_requests",
            "Open requests. The queue depth is state queued.",
            ("class", "state"),
            requests,
        ),
        _family("engine_groups", "Active groups.", ("class", "paused"), groups),
        _family("engine_rows", "Rows in active groups.", ("class",), rows),
        _family(
            "engine_padding_percent",
            "Padding of the group with the most padding.",
            ("class",),
            padding,
        ),
    ]


def _pools(report: StatusReport) -> list[Metric]:
    labels = pool_labels(report.pools)

    def family(name: str, text: str, values: Iterable[tuple[str, object]]) -> Metric:
        return _family(f"engine_pool_{name}_bytes", text, ("pool",), _sum(values))

    def of(field: Callable[[PoolStatus], object]) -> list[tuple[str, object]]:
        return [(labels[pool.id], field(pool)) for pool in report.pools]

    waiting: _Values = {}
    for request in report.requests:
        if request.state is RequestState.QUEUED:
            for pool_id, size in request.projected.items():
                key = (labels.get(pool_id, OTHER),)
                waiting[key] = max(waiting.get(key) or 0, number(size) or 0)
    return [
        family("total", "Size of the pool.", of(lambda p: p.total)),
        family("budget", "What the service may use.", of(lambda p: p.budget)),
        family("baseline", "Used by the loaded model at rest.", of(lambda p: p.baseline)),
        family("used", "Measured use. Absent without a sensor.", of(lambda p: p.in_use)),
        family("reserved", "Cache promised to active requests.", of(lambda p: p.reserved)),
        family("available", "Free memory. Absent without a sensor.", of(lambda p: p.available)),
        family(
            "projected_peak",
            "Highest use while the running requests finish. Absent if not known.",
            of(lambda p: p.projected_peak),
        ),
        _family(
            "engine_pool_waiting_peak_bytes",
            "Highest projected peak of the best plan for any waiting request.",
            ("pool",),
            waiting,
        ),
    ]


def _sum(values: Iterable[tuple[str, object]]) -> _Values:
    """Pools that share a label are added. One missing value makes the sum unknown."""
    grouped: dict[str, list[int | float | None]] = defaultdict(list)
    for label, value in values:
        grouped[label].append(number(value))
    return {
        (label,): None if None in items else sum(item or 0 for item in items)
        for label, items in grouped.items()
    }


def _plain(name: str, text: str, value: float) -> Metric:
    return _family(name, text, (), {(): value})


def _one_hot(
    name: str, text: str, label: str, kind: type[PressureLevel] | type[WorkerState], value: object
) -> Metric:
    """One series per possible value, and 1 for the current one."""
    current = known(kind, value)
    return _family(name, text, (label,), {(item,): int(item == current) for item in every(kind)})


def _family(
    name: str,
    text: str,
    labels: tuple[str, ...],
    values: Mapping[tuple[str, ...], int | float | None],
) -> Metric:
    family = GaugeMetricFamily(name, text, labels=labels)
    for key, value in values.items():
        if value is not None:
            family.add_metric(key, value)
    return family
