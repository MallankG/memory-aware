"""Builds one plan. See PRD section 8."""

from collections.abc import Sequence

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

_I, _N, _B = ServiceClass.INTERACTIVE, ServiceClass.NORMAL, ServiceClass.BACKGROUND
CYCLE = (_I, _N, _I, _B, _I, _N, _I)


def decide(snapshot: Snapshot, limits: Limits, memory: MemoryModel) -> Plan:
    by_age = sorted(snapshot.waiting, key=_age)
    expired = [w for w in by_age if w.expires_at <= snapshot.now]
    live = [w for w in by_age if w.expires_at > snapshot.now]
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
    ledger = Ledger(
        snapshot.groups, snapshot.next_group_id, snapshot.memory, limits, memory, chunks[0]
    )
    order = _class_order(position)
    queue = _Queue(sorted(live, key=lambda w: (order[w.service_class], _age(w))), ledger, limits)
    queue.run(_allowed_admissions(snapshot))
    dispatch, position = _choose_dispatch(ledger, position, chunks)
    return Plan(
        expired=expired_ids,
        admissions=tuple(queue.admissions),
        dispatch=dispatch,
        decisions=(*decisions, *queue.decisions),
        # A request that was passed but also started in this plan has nothing left to count.
        bypassed=tuple(i for i in queue.bypassed if i in queue.waiting),
        cycle_position=position,
    )


def _age(request: WaitingRequest) -> tuple[int, RequestId]:
    return request.arrival, request.id


def _class_order(position: int) -> dict[ServiceClass, int]:
    """Classes ranked by their first turn from this position."""
    turns = CYCLE[position:] + CYCLE[:position]
    return {service_class: turns.index(service_class) for service_class in ServiceClass}


def _allowed_admissions(snapshot: Snapshot) -> int:
    pressure = snapshot.pressure
    if pressure.admissions == "one":
        return 1
    if pressure.admissions == "open" and pressure.level is PressureLevel.NORMAL:
        return len(snapshot.waiting)
    return 0


class _Queue:
    """Considers waiting requests one at a time and records what happened to each."""

    def __init__(self, ordered: list[WaitingRequest], ledger: Ledger, limits: Limits) -> None:
        self._pending = {w.id: w for w in ordered}
        self._ledger = ledger
        self._idle = ledger.when_idle()
        self._limits = limits
        self._bypasses = {w.id: w.bypasses for w in ordered}
        self._servable: dict[tuple[bool, RowShape], bool] = {}
        self.waiting = {w.id: w for w in ordered}
        self.admissions: list[Admission] = []
        self.decisions: list[Decision] = []
        self.bypassed: list[RequestId] = []

    def run(self, allowed: int) -> None:
        protected = self._find_protected()
        while self._pending:
            if len(self.admissions) >= allowed:
                self.decisions += [
                    Decision(w.id, ReasonCode.WAIT_PRESSURE) for w in self._pending.values()
                ]
                return
            request = self._next(protected)
            del self._pending[request.id]
            outcome = self._consider(request, protected)
            if isinstance(outcome, Refusal):
                self.decisions.append(Decision(request.id, outcome.reason, outcome.peak))
            else:
                self._admit(request, outcome)
                protected = self._find_protected()

    def _next(self, protected: WaitingRequest | None) -> WaitingRequest:
        if protected is not None and protected.id in self._pending:
            return protected
        first = next(iter(self._pending.values()))
        if self._ledger.groups or first.service_class is _I:
            return first
        # On an idle engine, work that would use the reserve lets interactive work go first.
        interactive = next((w for w in self._pending.values() if w.service_class is _I), None)
        if interactive is None or self._ledger.is_servable(first.service_class, first.shape):
            return first
        return interactive

    def _consider(
        self, request: WaitingRequest, protected: WaitingRequest | None
    ) -> Option | Refusal:
        interactive = request.service_class is _I
        if self._ledger.groups and not interactive and not self._is_servable(request):
            alone = self._idle.price(request.service_class, request.shape)
            if alone is not None and alone.fits:
                return Refusal(ReasonCode.WAIT_EXCLUSIVE, alone.peak)

        confined = False
        if protected is not None and _age(request) > _age(protected):
            # Interactive work has its own reserve, except from an older interactive request.
            if not interactive or protected.service_class is _I:
                return Refusal(ReasonCode.WAIT_PROTECTED_REQUEST)
            confined = True
        return self._ledger.place(request.service_class, request.shape, confined)

    def _admit(self, request: WaitingRequest, option: Option) -> None:
        self._ledger.commit(option)
        del self.waiting[request.id]
        self.admissions.append(Admission(request.id, option.group.id, option.is_new))
        reason = ReasonCode.ADMITTED_NEW_GROUP if option.is_new else ReasonCode.ADMITTED_JOIN
        self.decisions.append(Decision(request.id, reason, option.peak))
        for older in sorted(self.waiting.values(), key=_age):
            if _age(older) < _age(request):
                self._bypasses[older.id] += 1
                self.bypassed.append(older.id)

    def _find_protected(self) -> WaitingRequest | None:
        """The oldest request skipped too often, if it can ever start beside the reserve."""
        skipped = (
            w
            for w in self.waiting.values()
            if self._bypasses[w.id] >= self._limits.protect_after_bypasses
        )
        return next((w for w in sorted(skipped, key=_age) if self._is_servable(w)), None)

    def _is_servable(self, request: WaitingRequest) -> bool:
        key = (request.service_class is _I, request.shape)
        if key not in self._servable:
            self._servable[key] = self._idle.is_servable(request.service_class, request.shape)
        return self._servable[key]


def _choose_dispatch(
    ledger: Ledger, position: int, chunks: Sequence[int]
) -> tuple[Dispatch | None, int]:
    """The next group and the cycle position after its turn."""
    ready = [g for g in ledger.groups.values() if g.shape.rows and not g.paused]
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

    def preference(item: tuple[GroupState, ActiveRow]) -> tuple[int, int, RequestId]:
        group, row = item
        return _recovered(group, row, memory), row.admitted, row.id

    candidates = [(g, r) for g, r in active if g.service_class.rank == lowest]
    return max(candidates, key=preference)[1].id


def _recovered(group: GroupState, row: ActiveRow, memory: MemoryModel) -> int:
    """Bytes freed over all pools. A short row beside a long one frees more than its own size."""
    held = sum(memory.reserved(group.shape).values())
    rest = tuple(r.shape for r in group.rows if r.id != row.id)
    return held - (sum(memory.reserved(GroupShape(rest)).values()) if rest else 0)
