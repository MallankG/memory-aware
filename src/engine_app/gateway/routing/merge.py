"""One status report from the reports of several workers."""

from collections.abc import Mapping, Sequence
from dataclasses import replace

from engine_app.contracts.backend import GroupId
from engine_app.contracts.enums import PressureLevel, WorkerState
from engine_app.contracts.memory import Bytes
from engine_app.contracts.status import PoolStatus, StatusReport, WorkerStatus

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

    A block holds the IDs from 1 to 1,000,000,000. The supervisor starts a process at
    1 + n * 1,000,000 with n below 1,000 (docs/adr/0028), so the last range ends exactly at the
    end of the block.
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
        block, group = divmod(public - 1, _GROUPS_PER_PROCESS)
        for alias, (incarnation, number) in self._blocks.items():
            if number == block:
                return alias, incarnation, group + 1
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
    shares: Mapping[str, Bytes],
    budgets: Bytes,
    generation: int,
) -> StatusReport:
    """`reports` has an entry for every worker, or None if it did not answer.

    Only those with a share can hold memory.
    """
    answered = {alias: report for alias, report in reports.items() if report is not None}
    # Without a loaded model there are no pools, and the pressure is not known yet.
    loaded = [r for r in answered.values() if r.model is not None and r.pools]
    reasons = {}
    for alias, state in states.items():
        report = answered.get(alias)
        same = report is not None and report.state is state
        text = (report.state_reason if report and same else "") or _STATE_TEXT.get(state, "")
        reasons[alias] = text
    missing = {sensor for report in loaded for sensor in report.missing_sensors}
    if len(answered) < len(reports):
        missing.add(NO_ANSWER)
    native = bool(loaded) and all(report.pressure_source == "native" for report in loaded)
    return StatusReport(
        state=merged_state(tuple(states.values())),
        state_reason=" ".join(f"{alias}: {text}" for alias, text in reasons.items() if text),
        model=", ".join(report.model for report in loaded if report.model) or None,
        generation=generation,
        pressure=min((r.pressure for r in loaded), key=_WORST_FIRST.index)
        if loaded
        else PressureLevel.UNKNOWN,
        pressure_source="native" if native else "estimated",
        missing_sensors=tuple(sorted(missing)),
        pools=_merge_pools([r for a, r in reports.items() if shares.get(a)], budgets),
        groups=tuple(group for report in answered.values() for group in report.groups),
        requests=tuple(request for report in answered.values() for request in report.requests),
        workers=tuple(
            WorkerStatus(alias, state, reasons[alias], dict(shares.get(alias, {})))
            for alias, state in states.items()
        ),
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
    peaks = [part.projected_peak for part in parts if part.projected_peak is not None]
    # A sum without one worker would look like the figure of all.
    peak = sum(peaks) if len(peaks) == workers else None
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
            projected_peak=sum(peaks) if len(peaks) == len(parts) else None,
        )
    return replace(
        first,
        # Every worker looks at the same memory. They read it at slightly different times.
        total=min(part.total for part in parts),
        available=min(available, default=None),
        budget=budgets.get(first.id, sum(part.budget for part in parts)),
        baseline=sum(part.baseline for part in parts),
        in_use=sum(measured) if len(measured) == workers else None,
        reserved=sum(part.reserved for part in parts),
        projected_peak=peak,
    )
