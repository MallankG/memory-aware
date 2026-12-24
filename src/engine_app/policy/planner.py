"""Builds one plan. See PRD section 8."""

import threading
from bisect import bisect_left, insort
from collections.abc import Iterable, Sequence
from math import inf
from operator import attrgetter

from engine_app.contracts.backend import GroupId
from engine_app.contracts.enums import PressureLevel, ReasonCode, ServiceClass
from engine_app.contracts.memory import Bytes, GroupShape, MemoryModel, RowShape
from engine_app.contracts.policy import (
    ActiveRow,
    Admission,
    Decision,
    Dispatch,
    GroupState,
    Plan,
    Snapshot,
    WaitingRequest,
)
from engine_app.contracts.requests import Limits, RequestId

from .ledger import NOTHING, Ledger, Option, Refusal
from .pricing import Idle, Row, prices_for, quick

_I, _N, _B = ServiceClass.INTERACTIVE, ServiceClass.NORMAL, ServiceClass.BACKGROUND
CYCLE = (_I, _N, _I, _B, _I, _N, _I)
_age = attrgetter("arrival", "id")


def decide(snapshot: Snapshot, limits: Limits, memory: MemoryModel) -> Plan:
    now = snapshot.now
    waiting = snapshot.waiting
    expired = [w for w in waiting if w.expires_at <= now]
    if expired:
        expired.sort(key=_age)
        waiting = tuple(w for w in waiting if w.expires_at > now)
    decisions = [Decision(w.id, ReasonCode.EXPIRED) for w in expired]
    expired_ids = tuple(w.id for w in expired)
    position = snapshot.cycle_position % len(CYCLE)
    level = snapshot.pressure.level

    if level in (PressureLevel.CRITICAL, PressureLevel.UNKNOWN):
        victim = (
            _choose_victim(snapshot.groups, memory) if level is PressureLevel.CRITICAL else None
        )
        return Plan(
            expired=expired_ids,
            victims=(victim,) if victim is not None else (),
            decisions=(
                *decisions,
                *(Decision(w.id, ReasonCode.WAIT_PRESSURE) for w in sorted(waiting, key=_age)),
            ),
            cycle_position=position,
        )

    small = min(limits.chunk_tokens, limits.constrained_chunk_tokens)
    chunks = (small,) if level is PressureLevel.CONSTRAINED else (limits.chunk_tokens, small)
    prices = prices_for(memory, limits, chunks[0])
    ledger = Ledger(snapshot.groups, snapshot.next_group_id, snapshot.memory, prices)
    line = _line_of(waiting, prices.idle(snapshot.memory))
    queue = _Queue(line, _class_order(position), ledger, limits)
    queue.run(_allowed_admissions(snapshot))
    dispatch, position = _choose_dispatch(ledger, position, chunks)
    return Plan(
        expired=expired_ids,
        admissions=tuple(queue.admissions),
        dispatch=dispatch,
        decisions=(*decisions, *queue.decisions),
        bypassed=queue.bypassed(),
        cycle_position=position,
    )


def _class_order(position: int) -> list[ServiceClass]:
    """Classes in the order of their first turn from this position."""
    turns = CYCLE[position:] + CYCLE[:position]
    return sorted(ServiceClass, key=turns.index)


def _allowed_admissions(snapshot: Snapshot) -> int:
    pressure = snapshot.pressure
    if pressure.admissions == "one":
        return 1
    if pressure.admissions == "open" and pressure.level is PressureLevel.NORMAL:
        return len(snapshot.waiting)
    return 0


class _Line:
    """The waiting requests, oldest first, each with the row that sets its price.

    Most steps change nothing here, so the next plan uses the same one.
    """

    def __init__(self, waiting: tuple[WaitingRequest, ...], idle: Idle) -> None:
        self.waiting = waiting
        self.idle = idle
        self.by_age = [
            (w, idle.row(w.service_class, w.shape)) for w in sorted(waiting, key=_age)
        ]
        self.by_class = {
            c: [item for item in self.by_age if item[0].service_class is c] for c in ServiceClass
        }
        self.decisions: dict[RequestId, Decision] = {}
        """The last ones. A request that is told the same again gets the same object."""


class _Last(threading.local):
    line: _Line | None = None


_last = _Last()


def _line_of(waiting: tuple[WaitingRequest, ...], idle: Idle) -> _Line:
    last = _last.line
    if last is not None and last.idle is idle and last.waiting == waiting:
        return last
    line = _Line(waiting, idle)
    if last is not None:
        line.decisions = last.decisions
    _last.line = line
    return line


type _Item = tuple[WaitingRequest, Row]


class _Queue:
    """Considers waiting requests one at a time and records what happened to each."""

    def __init__(
        self, line: _Line, classes: Sequence[ServiceClass], ledger: Ledger, limits: Limits
    ) -> None:
        self._line = line
        self._classes = classes
        self._ledger = ledger
        self._limits = limits
        self._started: dict[RequestId, WaitingRequest] = {}
        self._started_ages: list[tuple[int, RequestId]] = []
        self.admissions: list[Admission] = []
        self.decisions: list[Decision] = []

    def run(self, allowed: int) -> None:
        self._go_through([item for c in self._classes for item in self._line.by_class[c]], allowed)
        self._line.decisions = {d.request_id: d for d in self.decisions}

    def _go_through(self, pending: list[_Item], allowed: int) -> None:
        while pending:
            if len(self.admissions) >= allowed:
                for request, _ in pending:
                    self._decide(request.id, ReasonCode.WAIT_PRESSURE, NOTHING)
                return
            # Who is protected, and every answer, stay the same until a request starts.
            protected = self._find_protected()
            answers = _Answers(self._ledger, protected)
            started = False
            if protected is not None and _take(protected, pending):
                started = self._consider((protected,), answers)
            while pending and not started:
                if self._ledger.groups:
                    rest = iter(pending)
                    started = self._consider(rest, answers)
                    pending = list(rest)
                else:
                    item = self._next(pending)
                    _take(item, pending)
                    started = self._consider((item,), answers)

    def _next(self, pending: list[_Item]) -> _Item:
        """On an idle engine, work that would use the reserve lets interactive work go first."""
        first = pending[0]
        if first[1].interactive:
            return first
        interactive = next((item for item in pending if item[1].interactive), None)
        if interactive is None or self._ledger.is_servable(first[1]):
            return first
        return interactive

    def _consider(self, items: Iterable[_Item], answers: "_Answers") -> bool:
        """Take requests until one starts. Return whether one did."""
        last, decisions = self._line.decisions, self.decisions
        older, younger = answers.older, answers.younger
        arrival, id = answers.limit
        for request, row in items:
            is_older = request.arrival < arrival or (
                request.arrival == arrival and request.id <= id
            )
            answer = (older if is_older else younger).get(row) or answers.find(row, is_older)
            if isinstance(answer, Option):
                self._admit(request, answer)
                return True
            # As _decide, but written out, because this is the most frequent work of all.
            said = last.get(request.id)
            if said is None or said.reason is not answer.reason or said.projected != answer.peak:
                said = Decision(request.id, answer.reason, answer.peak)
            decisions.append(said)
        return False

    def _decide(self, id: RequestId, reason: ReasonCode, peak: Bytes) -> None:
        said = self._line.decisions.get(id)
        if said is None or said.reason is not reason or said.projected != peak:
            said = Decision(id, reason, peak)
        self.decisions.append(said)

    def _admit(self, request: WaitingRequest, option: Option) -> None:
        is_new = option.target is None
        group_id = self._ledger.commit(option, request.service_class, request.shape)
        self._started[request.id] = request
        insort(self._started_ages, _age(request))
        self.admissions.append(Admission(request.id, group_id, is_new))
        reason = ReasonCode.ADMITTED_NEW_GROUP if is_new else ReasonCode.ADMITTED_JOIN
        self._decide(request.id, reason, option.peak)

    def _find_protected(self) -> _Item | None:
        """The oldest request skipped too often, if it can ever start beside the reserve."""
        ages, limit = self._started_ages, self._limits.protect_after_bypasses
        most = len(ages)
        for item in [item for item in self._line.by_age if item[0].bypasses + most >= limit]:
            request, row = item
            younger = most - bisect_left(ages, _age(request))
            if (
                request.bypasses + younger >= limit
                and request.id not in self._started
                and row.servable
            ):
                return item
        return None

    def bypassed(self) -> tuple[RequestId, ...]:
        """For each admission, the older requests that still wait. A request that was passed but
        also started in this plan has nothing left to count."""
        if not self._started:
            return ()
        left = [w for w, _ in self._line.by_age if w.id not in self._started]
        ids, ages = [w.id for w in left], [_age(w) for w in left]
        result: list[RequestId] = []
        for request in self._started.values():
            result += ids[: bisect_left(ages, _age(request))]
        return tuple(result)


def _take(item: _Item, pending: list[_Item]) -> bool:
    """Take an item out of the list. False if it is not there any more."""
    for index, other in enumerate(pending):
        if other is item:
            del pending[index]
            return True
    return False


class _Answers:
    """What requests are told while no other one starts. Equal ones get the same answer."""

    def __init__(self, ledger: Ledger, protected: _Item | None) -> None:
        self._ledger = ledger
        self._protected = protected
        self.limit: tuple[float, RequestId] = _age(protected[0]) if protected else (inf, "")
        """Requests above it are younger than the protected one."""
        self.older: dict[Row, Option | Refusal] = {}
        self.younger: dict[Row, Option | Refusal] = {}

    def find(self, row: Row, is_older: bool) -> Option | Refusal:
        answer = self._find(row, not is_older)
        (self.older if is_older else self.younger)[row] = answer
        return answer

    def _find(self, row: Row, younger: bool) -> Option | Refusal:
        if (
            self._ledger.groups
            and not row.interactive
            and not row.servable
            and row.alone is not None
        ):
            return Refusal(ReasonCode.WAIT_EXCLUSIVE, row.alone)
        # Interactive work has its own reserve, except from an older interactive request.
        if younger and (
            not row.interactive or (self._protected is not None and self._protected[1].interactive)
        ):
            return Refusal(ReasonCode.WAIT_PROTECTED_REQUEST, NOTHING)
        return self._ledger.place(row, confined=younger)


def _choose_dispatch(
    ledger: Ledger, position: int, chunks: Sequence[int]
) -> tuple[Dispatch | None, int]:
    """The next group and the cycle position after its turn."""
    ready = [g for g in ledger.groups.values() if g.shapes and not g.paused]
    ready.sort(key=lambda g: (g.last_dispatch, g.id))
    for offset in range(len(CYCLE)):
        turn = (position + offset) % len(CYCLE)
        for group in ready:
            if group.service_class is not CYCLE[turn]:
                continue
            for chunk in chunks:
                if ledger.step_fits(group, chunk):
                    return Dispatch(group.id, chunk), (turn + 1) % len(CYCLE)
    return None, position


def _choose_victim(groups: Sequence[GroupState], memory: MemoryModel) -> RequestId | None:
    active = [(group, row) for group in groups for row in group.rows]
    if not active:
        return None
    lowest = min(group.service_class.rank for group, _ in active)

    fast = quick(memory)
    found: dict[tuple[GroupId, RowShape], int] = {}

    def recovered(group: GroupState, row: ActiveRow) -> int:
        if fast is None:
            return _recovered(group, row, memory)
        # Taking away either of two rows with the same price frees the same.
        key = group.id, fast.same_price(row.shape)
        if key not in found:
            found[key] = _recovered(group, row, memory)
        return found[key]

    def preference(item: tuple[GroupState, ActiveRow]) -> tuple[int, int, RequestId]:
        group, row = item
        return recovered(group, row), row.admitted, row.id

    candidates = [(g, r) for g, r in active if g.service_class.rank == lowest]
    return max(candidates, key=preference)[1].id


def _recovered(group: GroupState, row: ActiveRow, memory: MemoryModel) -> int:
    """Bytes freed over all pools. A short row beside a long one frees more than its own size."""
    held = sum(memory.reserved(group.shape).values())
    rest = tuple(r.shape for r in group.rows if r.id != row.id)
    return held - (sum(memory.reserved(GroupShape(rest)).values()) if rest else 0)
