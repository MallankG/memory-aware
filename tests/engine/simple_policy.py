"""TEST ONLY. A deliberately small policy, so the engine can be tested before WP-02 merges.

It is not the policy of PRD section 8: it has no interactive reserve, no comfort rule, no
weighted turns and no protection from starvation. It is a module on purpose, because
engine_app.policy will be passed to the engine in the same way.
"""

from collections.abc import Mapping
from dataclasses import replace
from fractions import Fraction

from engine_app.contracts.enums import PressureLevel, ReasonCode
from engine_app.contracts.memory import (
    Bytes,
    GroupShape,
    MemoryModel,
    Operation,
    PoolFacts,
    PoolId,
    RowShape,
)
from engine_app.contracts.platform import PressureMarks
from engine_app.contracts.policy import (
    Admission,
    Decision,
    Dispatch,
    GroupState,
    Plan,
    PressureInput,
    PressureState,
    Snapshot,
    WaitingRequest,
)
from engine_app.contracts.requests import Limits


def _projected(
    facts: Mapping[PoolId, PoolFacts], shapes: list[GroupShape], limits: Limits, memory: MemoryModel
) -> Bytes:
    held: dict[PoolId, int] = {}
    temporary: dict[PoolId, int] = {}
    for shape in shapes:
        for pool, size in memory.reserved(shape).items():
            held[pool] = held.get(pool, 0) + size
        for pool, size in memory.transient(
            Operation("prefill", shape, shape, limits.chunk_tokens)
        ).items():
            temporary[pool] = max(temporary.get(pool, 0), size)
    return memory.projected_peak(facts, held, temporary)


def _fits(facts: Mapping[PoolId, PoolFacts], projected: Bytes) -> bool:
    return all(projected[pool] <= fact.budget for pool, fact in facts.items())


def _place(
    request: WaitingRequest,
    snapshot: Snapshot,
    shapes: dict[int, GroupShape],
    groups: dict[int, GroupState],
    next_id: int,
    limits: Limits,
    memory: MemoryModel,
) -> tuple[Admission | None, ReasonCode, Bytes]:
    if sum(len(shape.rows) for shape in shapes.values()) >= limits.max_active:
        return None, ReasonCode.WAIT_ROW_SLOT, {}
    options = [
        (group_id, GroupShape((*shape.rows, request.shape)), False)
        for group_id, shape in shapes.items()
        if group_id in groups
        and groups[group_id].service_class is request.service_class
        and not groups[group_id].paused
    ]
    options = [o for o in options if memory.padding_share(o[1]) <= Fraction(1, 4)]
    if len(shapes) < limits.max_groups:
        options.append((next_id, GroupShape((request.shape,)), True))
    if not options:
        return None, ReasonCode.WAIT_GROUP_SLOT, {}
    projected: Bytes = {}
    for group_id, shape, new in options:
        projected = _projected(
            snapshot.memory, list({**shapes, group_id: shape}.values()), limits, memory
        )
        if _fits(snapshot.memory, projected):
            reason = ReasonCode.ADMITTED_NEW_GROUP if new else ReasonCode.ADMITTED_JOIN
            return Admission(request.id, group_id, new), reason, projected
    return None, ReasonCode.WAIT_MEMORY, projected


def decide(snapshot: Snapshot, limits: Limits, memory: MemoryModel) -> Plan:
    expired = tuple(r.id for r in snapshot.waiting if r.expires_at <= snapshot.now)
    waiting = [r for r in snapshot.waiting if r.id not in expired]
    level = snapshot.pressure.level

    victims: tuple[str, ...] = ()
    if level is PressureLevel.CRITICAL and snapshot.groups:
        _, _, victim = min(
            (group.service_class.rank, -row.admitted, row.id)
            for group in snapshot.groups
            for row in group.rows
        )
        victims = (victim,)

    shapes = {group.id: group.shape for group in snapshot.groups}
    groups = {group.id: group for group in snapshot.groups}
    next_id = snapshot.next_group_id
    admissions: list[Admission] = []
    decisions: list[Decision] = []
    room = {"open": len(waiting), "one": 1, "closed": 0}[snapshot.pressure.admissions]
    for request in waiting:
        if room == 0:
            decisions.append(Decision(request.id, ReasonCode.WAIT_PRESSURE))
            continue
        admission, reason, projected = _place(
            request, snapshot, shapes, groups, next_id, limits, memory
        )
        decisions.append(Decision(request.id, reason, projected))
        if admission is None:
            continue
        admissions.append(admission)
        room -= 1
        if admission.new_group:
            groups[next_id] = GroupState(next_id, request.service_class, ())
            shapes[next_id] = GroupShape()
            next_id += 1
        rows = shapes[admission.group_id].rows
        shapes[admission.group_id] = GroupShape((*rows, request.shape))

    dispatch = None
    ready = [group for group in groups.values() if not group.paused]
    if ready and level is not PressureLevel.UNKNOWN:
        turn = min(ready, key=lambda group: (group.last_dispatch, group.id))
        normal = level is PressureLevel.NORMAL
        chunk = limits.chunk_tokens if normal else limits.constrained_chunk_tokens
        dispatch = Dispatch(turn.id, chunk)
    return Plan(
        expired=expired,
        victims=victims,
        admissions=tuple(admissions),
        dispatch=dispatch,
        decisions=tuple(decisions),
        cycle_position=(snapshot.cycle_position + (dispatch is not None)) % 7,
    )


def check_alone(
    shape: RowShape, facts: Mapping[PoolId, PoolFacts], limits: Limits, memory: MemoryModel
) -> Bytes | None:
    projected = _projected(facts, [GroupShape((shape,))], limits, memory)
    return None if _fits(facts, projected) else projected


def update_pressure(
    state: PressureState, reading: PressureInput, marks: PressureMarks
) -> PressureState:
    if not reading.available_percent:
        return PressureState(PressureLevel.UNKNOWN, "closed", reading.now)
    lowest = min(reading.available_percent.values())
    stale = reading.native_at is not None and reading.now - reading.native_at > 2
    level = PressureLevel.NORMAL
    if (
        reading.native_level is PressureLevel.CRITICAL
        or lowest < marks.critical
        or reading.allocation_failed
    ):
        level = PressureLevel.CRITICAL
    elif (
        reading.native_level is PressureLevel.CONSTRAINED
        or lowest < marks.low
        or not reading.within_budget
        or stale
    ):
        level = PressureLevel.CONSTRAINED
    if level is not PressureLevel.NORMAL:
        since = state.since if state.level is level else reading.now
        return PressureState(level, "closed", since)
    if state.level is PressureLevel.NORMAL and state.admissions == "open":
        return state
    # Leaving pressure: five healthy readings, then one trial, then open.
    if state.admissions == "one":
        return replace(state, admissions="open") if reading.trial_admitted else state
    healthy = state.healthy_readings + 1
    if healthy < 5:
        return PressureState(PressureLevel.CONSTRAINED, "closed", state.since, healthy)
    return PressureState(PressureLevel.NORMAL, "one", reading.now)
