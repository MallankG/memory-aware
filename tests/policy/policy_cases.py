"""Builders shared by the policy tests. The numbers follow the worked example in the PRD."""

from collections.abc import Mapping
from dataclasses import dataclass, replace

from engine_app.backends.fake.memory_model import FakeMemoryModel
from engine_app.contracts.enums import ReasonCode, ServiceClass
from engine_app.contracts.memory import (
    KIB,
    MIB,
    UNIFIED,
    Bytes,
    CacheGeometry,
    Operation,
    OperationKind,
    PoolFacts,
    RowShape,
    UncalibratedShape,
)
from engine_app.contracts.policy import (
    ActiveRow,
    GroupState,
    Plan,
    PressureState,
    Snapshot,
    WaitingRequest,
)
from engine_app.contracts.requests import Limits

I = ServiceClass.INTERACTIVE  # noqa: E741
N = ServiceClass.NORMAL
B = ServiceClass.BACKGROUND
BASELINE = 1792 * MIB
CELLS = f"cells:{UNIFIED}"

MEMORY = FakeMemoryModel(CacheGeometry("dense", 28 * KIB, 256, UNIFIED), transient_bytes=384 * MIB)
CELL_MEMORY = FakeMemoryModel(CacheGeometry("cells", 28 * KIB, 1, CELLS))
LIMITS = Limits()


@dataclass(frozen=True, slots=True)
class PickyMemory(FakeMemoryModel):
    """Can lack calibration, and can charge a price per chunk token."""

    largest: int = 1 << 40
    bytes_per_chunk_token: int = 0
    missing: tuple[OperationKind, ...] = ()

    def transient(self, op: Operation) -> Bytes:
        if (
            op.kind in self.missing
            or max((r.positions for r in op.after.rows), default=0) > self.largest
        ):
            raise UncalibratedShape
        extra = op.chunk_tokens * self.bytes_per_chunk_token
        return {self.geometry.pool: self.transient_bytes + extra}


def pool(budget_mib: int, cache_mib: int = 0) -> Mapping[str, PoolFacts]:
    """The unified pool with the baseline of the worked example and some live cache."""
    return {
        UNIFIED: PoolFacts(budget_mib * MIB, BASELINE, BASELINE + cache_mib * MIB, cache_mib * MIB)
    }


def waiting(
    name: str,
    service_class: ServiceClass = N,
    positions: int = 768,
    arrival: int = 1,
    *,
    expires_at: float = 1e9,
    bypasses: int = 0,
) -> WaitingRequest:
    shape = RowShape(positions - 256, 256)
    return WaitingRequest(name, "c", service_class, shape, arrival, expires_at, bypasses)


def group(
    group_id: int,
    service_class: ServiceClass = N,
    *positions: int,
    last_dispatch: int = 0,
    paused: bool = False,
    prompt_done: int = 0,
) -> GroupState:
    rows = tuple(
        ActiveRow(f"g{group_id}r{i}", RowShape(p - 256, 256), group_id * 10 + i, prompt_done)
        for i, p in enumerate(positions or (768,))
    )
    return GroupState(group_id, service_class, rows, last_dispatch, paused)


def snapshot(
    *requests: WaitingRequest,
    groups: tuple[GroupState, ...] = (),
    budget_mib: int = 8192,
    memory: Mapping[str, PoolFacts] | None = None,
    pressure: PressureState | None = None,
    cycle: int = 0,
) -> Snapshot:
    return Snapshot(
        now=100.0,
        generation=1,
        memory=memory if memory is not None else pool(budget_mib),
        waiting=requests,
        groups=groups,
        pressure=pressure or PressureState(),
        cycle_position=cycle,
        next_group_id=max((g.id for g in groups), default=0) + 1,
    )


def reasons(plan: Plan) -> dict[str, ReasonCode]:
    assert len({d.request_id for d in plan.decisions}) == len(plan.decisions)
    return {d.request_id: d.reason for d in plan.decisions}


def admitted(plan: Plan) -> list[tuple[str, int]]:
    return [(a.request_id, a.group_id) for a in plan.admissions]


def apply(state: Snapshot, plan: Plan, counter: int) -> tuple[GroupState, ...]:
    """Groups after the plan's removals and admissions, before its step."""
    requests = {w.id: w for w in state.waiting}
    groups = {
        g.id: replace(g, rows=tuple(r for r in g.rows if r.id not in plan.victims))
        for g in state.groups
    }
    for i, admission in enumerate(plan.admissions):
        request = requests[admission.request_id]
        if admission.new_group:
            assert admission.group_id not in groups
            groups[admission.group_id] = GroupState(admission.group_id, request.service_class, ())
        target = groups[admission.group_id]
        assert target.service_class is request.service_class
        row = ActiveRow(request.id, request.shape, counter + i)
        groups[target.id] = replace(target, rows=(*target.rows, row))
    return tuple(g for g in groups.values() if g.rows)
