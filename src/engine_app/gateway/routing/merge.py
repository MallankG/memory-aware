"""One status report from the reports of several workers."""

from collections.abc import Mapping, Sequence
from dataclasses import replace

from engine_app.contracts.backend import GroupId
from engine_app.contracts.enums import PressureLevel, WorkerState
from engine_app.contracts.memory import Bytes
from engine_app.contracts.status import PoolStatus, StatusReport

_BEST_FIRST = (
    WorkerState.READY,
    WorkerState.CONSTRAINED,
    WorkerState.CRITICAL,
    WorkerState.LOADING,
    WorkerState.STARTING,
    WorkerState.DRAINING,
    WorkerState.FAILED,
)
_WORST_FIRST = (
    PressureLevel.CRITICAL,
    PressureLevel.UNKNOWN,
    PressureLevel.CONSTRAINED,
    PressureLevel.NORMAL,
)
_STATE_TEXT = {
    WorkerState.CONSTRAINED: "Memory is low.",
    WorkerState.CRITICAL: "Memory is critically low.",
    WorkerState.LOADING: "Loading.",
    WorkerState.STARTING: "Starting.",
    WorkerState.DRAINING: "Stopping or stopped.",
    WorkerState.FAILED: "Not working.",
}

NO_ANSWER = "worker_status"
"""Listed under missing sensors when a running worker did not report."""

_GROUPS_PER_PROCESS = 10**9


def merged_state(states: Sequence[WorkerState]) -> WorkerState:
    """The best state, because the service can accept requests if any worker can."""
    return min(states, key=_BEST_FIRST.index)


class GroupNumbers:
    """Turns the group IDs of each worker into IDs that are unique in the whole service.

    Every worker process counts from 1. Each process therefore gets a block of numbers, and a
    restart gets a new block, so an old number can never reach a new group. The numbers stay
    small enough to be exact in JavaScript for nine million processes.
    """

    def __init__(self) -> None:
        self._blocks: dict[str, tuple[tuple[int, int], int]] = {}
        self._used = 0

    def public(self, alias: str, incarnation: tuple[int, int], group: GroupId) -> GroupId:
        known = self._blocks.get(alias)
        if known is None or known[0] != incarnation:
            known = self._blocks[alias] = (incarnation, self._used)
            self._used += 1
        return known[1] * _GROUPS_PER_PROCESS + group

    def find(self, public: GroupId) -> tuple[str, tuple[int, int], GroupId] | None:
        """The worker, its process and its own ID. None if that process is gone."""
        block, group = divmod(public, _GROUPS_PER_PROCESS)
        for alias, (incarnation, number) in self._blocks.items():
            if number == block:
                return alias, incarnation, group
        return None

    def renumber(
        self, alias: str, incarnation: tuple[int, int], report: StatusReport
    ) -> StatusReport:
        def public(group: GroupId) -> GroupId:
            return self.public(alias, incarnation, group)

        return replace(
            report,
            groups=tuple(replace(g, id=public(g.id)) for g in report.groups),
            requests=tuple(
                r if r.group_id is None else replace(r, group_id=public(r.group_id))
                for r in report.requests
            ),
        )


def merge_reports(
    states: Mapping[str, WorkerState],
    reports: Mapping[str, StatusReport | None],
    budgets: Bytes,
    generation: int,
) -> StatusReport:
    """`reports` has an entry for every worker that may hold memory, None without an answer."""
    answered = {alias: report for alias, report in reports.items() if report is not None}
    loaded = [report for report in answered.values() if report.model is not None]
    reasons = []
    for alias, state in states.items():
        report = answered.get(alias)
        same = report is not None and report.state is state
        text = (report.state_reason if report and same else "") or _STATE_TEXT.get(state, "")
        if text:
            reasons.append(f"{alias}: {text}" if len(states) > 1 else text)
    missing = {sensor for report in loaded for sensor in report.missing_sensors}
    if len(answered) < len(reports):
        missing.add(NO_ANSWER)
    native = bool(loaded) and all(report.pressure_source == "native" for report in loaded)
    return StatusReport(
        state=merged_state(tuple(states.values())),
        state_reason=" ".join(reasons),
        model=", ".join(report.model for report in loaded if report.model) or None,
        generation=generation,
        pressure=min((r.pressure for r in loaded), key=_WORST_FIRST.index)
        if loaded
        else PressureLevel.UNKNOWN,
        pressure_source="native" if native else "estimated",
        missing_sensors=tuple(sorted(missing)),
        pools=_merge_pools(tuple(reports.values()), budgets),
        groups=tuple(group for report in answered.values() for group in report.groups),
        requests=tuple(request for report in answered.values() for request in report.requests),
    )


def _merge_pools(reports: Sequence[StatusReport | None], budgets: Bytes) -> tuple[PoolStatus, ...]:
    found: dict[str, list[PoolStatus]] = {}
    for report in reports:
        for pool in report.pools if report else ():
            found.setdefault(pool.id, []).append(pool)
    return tuple(_merge_pool(parts, len(reports), budgets) for parts in found.values())


def _merge_pool(parts: Sequence[PoolStatus], workers: int, budgets: Bytes) -> PoolStatus:
    first = parts[0]
    measured = [part.in_use for part in parts if part.in_use is not None]
    available = [part.available for part in parts if part.available is not None]
    if first.kind == "cells":
        # Each worker allocated its own cells, so they add up like separate stock.
        return replace(
            first,
            total=sum(part.total for part in parts),
            budget=sum(part.budget for part in parts),
            baseline=sum(part.baseline for part in parts),
            in_use=sum(measured) if len(measured) == len(parts) else None,
            reserved=sum(part.reserved for part in parts),
            available=sum(available) if len(available) == len(parts) else None,
        )
    return replace(
        first,
        # Every worker looks at the same memory. They read it at slightly different times.
        total=min(part.total for part in parts),
        available=min(available, default=None),
        budget=budgets.get(first.id, sum(part.budget for part in parts)),
        baseline=sum(part.baseline for part in parts),
        # A sum without one worker would look like a measurement of all.
        in_use=sum(measured) if len(measured) == workers else None,
        reserved=sum(part.reserved for part in parts),
    )
