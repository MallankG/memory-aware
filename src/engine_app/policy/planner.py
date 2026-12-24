"""Builds one plan. See PRD section 8."""

from bisect import bisect_left, insort
from collections.abc import Iterable, Sequence
from operator import attrgetter

from engine_app.contracts.backend import GroupId
from engine_app.contracts.enums import PressureLevel, ReasonCode, ServiceClass
from engine_app.contracts.memory import GroupShape, MemoryModel, RowShape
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

from .ledger import Ledger, Option, Refusal
from .pricing import Idle, Row, prices_for, quick

_I, _N, _B = ServiceClass.INTERACTIVE, ServiceClass.NORMAL, ServiceClass.BACKGROUND
CYCLE = (_I, _N, _I, _B, _I, _N, _I)
_age = attrgetter("arrival", "id")


def decide(snapshot: Snapshot, limits: Limits, memory: MemoryModel) -> Plan:
    by_age = sorted(snapshot.waiting, key=_age)
    now = snapshot.now
    expired = [w for w in by_age if w.expires_at <= now]
    live = [w for w in by_age if w.expires_at > now] if expired else by_age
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
            decisions=(*decisions, *(Decision(w.id, ReasonCode.WAIT_PRESSURE) for w in live)),
            cycle_position=position,
        )

    small = min(limits.chunk_tokens, limits.constrained_chunk_tokens)
    chunks = (small,) if level is PressureLevel.CONSTRAINED else (limits.chunk_tokens, small)
    prices = prices_for(memory, limits, chunks[0])
    ledger = Ledger(snapshot.groups, snapshot.next_group_id, snapshot.memory, prices)
    queue = _Queue(live, _class_order(position), ledger, prices.idle(snapshot.memory), limits)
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


class _Queue:
    """Considers waiting requests one at a time and records what happened to each."""

    def __init__(
        self,
        by_age: list[WaitingRequest],
        classes: Sequence[ServiceClass],
        ledger: Ledger,
        idle: Idle,
        limits: Limits,
    ) -> None:
        self._by_age = by_age
        self._classes = classes
        self._ledger = ledger
        self._idle = idle
        self._limits = limits
        self._started: dict[RequestId, WaitingRequest] = {}
        self._started_ages: list[tuple[int, RequestId]] = []
        self.admissions: list[Admission] = []
        self.decisions: list[Decision] = []

    def run(self, allowed: int) -> None:
        pending = {w.id: w for c in self._classes for w in self._by_age if w.service_class is c}
        while pending:
            if len(self.admissions) >= allowed:
                self.decisions += [
                    Decision(w.id, ReasonCode.WAIT_PRESSURE) for w in pending.values()
                ]
                return
            # Who is protected, and every answer, stay the same until a request starts.
            protected = self._find_protected()
            answers = _Answers(self._ledger, self._idle, protected)
            started = False
            while pending and not started:
                if self._ledger.groups and (protected is None or protected.id not in pending):
                    rest = iter(pending.values())
                    started = self._consider(rest, answers)
                    pending = {w.id: w for w in rest}
                else:
                    request = self._next(pending, protected)
                    del pending[request.id]
                    started = self._consider((request,), answers)

    def _next(
        self, pending: dict[RequestId, WaitingRequest], protected: WaitingRequest | None
    ) -> WaitingRequest:
        if protected is not None and protected.id in pending:
            return protected
        first = next(iter(pending.values()))
        if first.service_class is _I:
            return first
        # On an idle engine, work that would use the reserve lets interactive work go first.
        interactive = next((w for w in pending.values() if w.service_class is _I), None)
        if interactive is None or self._ledger.is_servable(self._row(first)):
            return first
        return interactive

    def _consider(self, requests: Iterable[WaitingRequest], answers: "_Answers") -> bool:
        """Take requests until one starts. Return whether one did."""
        row_of, answer_to, decisions = self._idle.row, answers.to, self.decisions
        for request in requests:
            answer = answer_to(request, row_of(request.service_class, request.shape))
            if isinstance(answer, Option):
                self._admit(request, answer)
                return True
            decisions.append(Decision(request.id, answer.reason, answer.peak))
        return False

    def _admit(self, request: WaitingRequest, option: Option) -> None:
        is_new = option.target is None
        group_id = self._ledger.commit(option, request.service_class, request.shape)
        self._started[request.id] = request
        insort(self._started_ages, _age(request))
        self.admissions.append(Admission(request.id, group_id, is_new))
        reason = ReasonCode.ADMITTED_NEW_GROUP if is_new else ReasonCode.ADMITTED_JOIN
        self.decisions.append(Decision(request.id, reason, option.peak))

    def _find_protected(self) -> WaitingRequest | None:
        """The oldest request skipped too often, if it can ever start beside the reserve."""
        ages, limit = self._started_ages, self._limits.protect_after_bypasses
        most = len(ages)
        for w in [w for w in self._by_age if w.bypasses + most >= limit]:
            younger = most - bisect_left(ages, _age(w))
            if (
                w.bypasses + younger >= limit
                and w.id not in self._started
                and self._row(w).servable
            ):
                return w
        return None

    def _row(self, request: WaitingRequest) -> Row:
        return self._idle.row(request.service_class, request.shape)

    def bypassed(self) -> tuple[RequestId, ...]:
        """For each admission, the older requests that still wait. A request that was passed but
        also started in this plan has nothing left to count."""
        if not self._started:
            return ()
        left = [w for w in self._by_age if w.id not in self._started]
        ids, ages = [w.id for w in left], [_age(w) for w in left]
        result: list[RequestId] = []
        for request in self._started.values():
            result += ids[: bisect_left(ages, _age(request))]
        return tuple(result)


class _Answers:
    """What requests are told while no other one starts. Equal ones get the same answer."""

    def __init__(self, ledger: Ledger, idle: Idle, protected: WaitingRequest | None) -> None:
        self._ledger = ledger
        self._protected = protected
        self._limit = _age(protected) if protected else None
        self._found: dict[tuple[bool, Row], Option | Refusal] = {}

    def to(self, request: WaitingRequest, row: Row) -> Option | Refusal:
        younger = self._limit is not None and (request.arrival, request.id) > self._limit
        key = younger, row
        answer = self._found.get(key)
        if answer is None:
            answer = self._found[key] = self._find(row, younger)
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
            not row.interactive
            or (self._protected is not None and self._protected.service_class is _I)
        ):
            return Refusal(ReasonCode.WAIT_PROTECTED_REQUEST)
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
