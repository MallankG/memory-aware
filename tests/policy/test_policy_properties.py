"""Randomized checks of whole plans, and a small simulation over many plans."""

from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import replace
from random import Random

from hypothesis import given, settings
from hypothesis import strategies as st
from policy.policy_cases import (
    BASELINE,
    CELL_MEMORY,
    CELLS,
    LIMITS,
    MEMORY,
    B,
    I,
    N,
    apply,
    pool,
    waiting,
)

from engine_app.backends.fake.memory_model import FakeMemoryModel
from engine_app.contracts.codec import from_json, to_json
from engine_app.contracts.enums import PressureLevel, ReasonCode, ServiceClass
from engine_app.contracts.memory import KIB, MIB, UNIFIED, Bytes, GroupShape, PoolFacts, RowShape
from engine_app.contracts.memory import Operation as Op
from engine_app.contracts.policy import (
    ActiveRow,
    GroupState,
    PressureState,
    Snapshot,
    WaitingRequest,
)
from engine_app.contracts.requests import Limits
from engine_app.policy import decide

ANY_CLASS = st.sampled_from(ServiceClass)
SHAPES = st.builds(RowShape, st.integers(1, 9000), st.integers(1, 1024))


@st.composite
def cases(draw: st.DrawFn) -> tuple[Snapshot, Limits, FakeMemoryModel]:
    memory = draw(st.sampled_from([MEMORY, CELL_MEMORY]))
    limits = Limits(
        max_active=draw(st.integers(1, 10)),
        max_groups=draw(st.integers(1, 5)),
        protect_after_bypasses=draw(st.sampled_from([1, 8])),
    )
    baseline = draw(st.integers(0, 2048)) * MIB
    facts = {
        UNIFIED: PoolFacts(
            budget=draw(st.integers(1024, 6000)) * MIB,
            baseline=baseline,
            in_use=baseline + draw(st.integers(0, 300)) * MIB,
            live_cache=draw(st.integers(0, 300)) * MIB,
        )
    }
    if memory is CELL_MEMORY:
        facts[CELLS] = PoolFacts(draw(st.integers(1, 40_000)) * 28 * KIB, 0, 0)
    groups = tuple(
        GroupState(
            id=i + 1,
            service_class=draw(ANY_CLASS),
            rows=tuple(
                ActiveRow(f"g{i}r{j}", draw(SHAPES), 10 * i + j, draw(st.sampled_from([0, 9000])))
                for j in range(draw(st.integers(0, 3)))
            ),
            last_dispatch=draw(st.integers(0, 5)),
            paused=draw(st.booleans()),
        )
        for i in range(draw(st.integers(0, 3)))
    )
    requests = tuple(
        WaitingRequest(
            id=f"w{i}",
            client_id="c",
            service_class=draw(ANY_CLASS),
            shape=draw(SHAPES),
            arrival=draw(st.integers(0, 9)),
            expires_at=draw(st.sampled_from([50.0, 200.0])),
            bypasses=draw(st.sampled_from([0, 7, 8])),
        )
        for i in range(draw(st.integers(0, 6)))
    )
    pressure = draw(
        st.sampled_from(
            [
                PressureState(),
                PressureState(),
                PressureState(PressureLevel.NORMAL, "one"),
                *(PressureState(level, "closed") for level in PressureLevel),
            ]
        )
    )
    state = Snapshot(100.0, 1, facts, requests, groups, pressure, draw(st.integers(0, 6)), 50)
    return state, limits, memory


def held(
    memory: FakeMemoryModel,
    groups: tuple[GroupState, ...],
    keep: Callable[[GroupState], bool] = lambda g: True,
) -> int:
    pool_id = memory.geometry.pool
    return sum(memory.reserved(g.shape)[pool_id] for g in groups if keep(g))


def over_budget(memory: FakeMemoryModel, facts: Mapping[str, PoolFacts], cache: int) -> bool:
    empty = GroupShape()
    transient: Bytes = memory.transient(Op("decode", empty, empty, 1))
    peak = memory.projected_peak(facts, {memory.geometry.pool: cache}, transient)
    return any(peak[p] > fact.budget for p, fact in facts.items())


def interactive(group: GroupState) -> bool:
    return group.service_class is I


@settings(max_examples=300, deadline=None)
@given(cases())
def test_mem_02_no_plan_exceeds_a_budget(case: tuple[Snapshot, Limits, FakeMemoryModel]) -> None:
    state, limits, memory = case
    plan = decide(state, limits, memory)
    groups = apply(state, plan, 1000)
    if plan.admissions or plan.dispatch:
        assert not over_budget(memory, state.memory, held(memory, groups))
    if plan.dispatch:
        target = next(g for g in groups if g.id == plan.dispatch.group_id)
        assert target.rows and not target.paused


@settings(max_examples=300, deadline=None)
@given(cases())
def test_sch_02_no_plan_breaks_a_limit_or_reserve(
    case: tuple[Snapshot, Limits, FakeMemoryModel],
) -> None:
    state, limits, memory = case
    plan = decide(state, limits, memory)
    if not plan.admissions:
        return
    groups = apply(state, plan, 1000)
    assert sum(len(g.rows) for g in groups) <= max(
        limits.max_active, sum(len(g.rows) for g in state.groups)
    )
    if any(a.new_group for a in plan.admissions):
        assert len(groups) <= limits.max_groups

    others = {w.id for w in state.waiting if w.service_class is not I}
    added = [a for a in plan.admissions if a.request_id in others]
    if not added:
        return
    other_groups = [g for g in groups if not interactive(g)]
    assert (
        sum(len(g.rows) for g in other_groups)
        <= limits.max_active - limits.reserved_interactive_rows
    )
    if any(a.new_group for a in added):
        assert len(other_groups) <= limits.max_groups - limits.reserved_interactive_groups
    background = {w.id for w in state.waiting if w.service_class is B}
    if any(a.new_group and a.request_id in background for a in added):
        count = sum(g.service_class is B for g in other_groups)
        assert count <= limits.max_background_groups

    started_idle = not state.groups and added[0] == plan.admissions[0] and len(added) == 1
    if not started_idle:
        # Interactive work admitted after the last other request may use the reserve.
        last = plan.admissions.index(added[-1]) + 1
        then = apply(state, replace(plan, admissions=plan.admissions[:last]), 1000)
        shape = RowShape(limits.reserve_prompt_tokens, limits.reserve_output_tokens)
        reserve = memory.reserved(GroupShape((shape,)))[memory.geometry.pool]
        cache = held(memory, then, lambda g: not interactive(g))
        cache += max(reserve, held(memory, then, interactive))
        assert not over_budget(memory, state.memory, cache)


@settings(max_examples=300, deadline=None)
@given(cases(), st.randoms(use_true_random=False))
def test_sch_08_replay_gives_the_same_plan(
    case: tuple[Snapshot, Limits, FakeMemoryModel], random: Random
) -> None:
    state, limits, memory = case
    expected = to_json(decide(state, limits, memory))
    assert to_json(decide(from_json(Snapshot, to_json(state)), limits, memory)) == expected
    mixed = list(state.waiting)
    random.shuffle(mixed)
    shuffled = replace(state, waiting=tuple(mixed), groups=state.groups[::-1])
    assert to_json(decide(shuffled, limits, memory)) == expected


@settings(max_examples=300, deadline=None)
@given(cases())
def test_sch_01_every_request_has_one_consistent_decision(
    case: tuple[Snapshot, Limits, FakeMemoryModel],
) -> None:
    state, limits, memory = case
    plan = decide(state, limits, memory)
    assert Counter(d.request_id for d in plan.decisions) == Counter(w.id for w in state.waiting)
    started = {
        d.request_id
        for d in plan.decisions
        if d.reason in (ReasonCode.ADMITTED_JOIN, ReasonCode.ADMITTED_NEW_GROUP)
    }
    assert started == {a.request_id for a in plan.admissions}
    assert not started & (set(plan.bypassed) | set(plan.expired))
    assert len(plan.victims) <= 1


class Simulation:
    """Applies plans to simple counters. Memory in use follows the prompt and reply so far."""

    def __init__(self, budget_mib: int) -> None:
        self.budget = budget_mib
        self.state = Snapshot(0.0, 1, pool(budget_mib))
        self.arrivals = 0
        self.steps = 0
        self.started: dict[str, int] = {}
        self.finished: dict[str, int] = {}

    def send(
        self, name: str, service_class: ServiceClass, positions: int, output: int = 32
    ) -> None:
        self.arrivals += 1
        request = replace(
            waiting(name, service_class, arrival=self.arrivals),
            shape=RowShape(positions - output, output),
        )
        self.state = replace(self.state, waiting=(*self.state.waiting, request))

    def step(self) -> None:
        plan = decide(self.state, LIMITS, MEMORY)
        self.steps += 1
        groups = list(apply(self.state, plan, 100 * self.steps))
        new_ids = [a.group_id for a in plan.admissions if a.new_group]
        started = {a.request_id for a in plan.admissions}
        self.started |= dict.fromkeys(started, self.steps)
        assert groups == [] or plan.dispatch is not None, "running work must always advance"
        if plan.dispatch is not None:
            index = next(i for i, g in enumerate(groups) if g.id == plan.dispatch.group_id)
            groups[index] = self._advance(groups[index], plan.dispatch.chunk_tokens)
        skipped = Counter(plan.bypassed)
        live = sum(self._live(g) for g in groups)
        self.state = replace(
            self.state,
            now=self.state.now + 0.1,
            memory={UNIFIED: PoolFacts(self.budget * MIB, BASELINE, BASELINE + live, live)},
            waiting=tuple(
                replace(w, bypasses=w.bypasses + skipped[w.id])
                for w in self.state.waiting
                if w.id not in started
            ),
            groups=tuple(g for g in groups if g.rows),
            cycle_position=plan.cycle_position,
            next_group_id=self.state.next_group_id + len(new_ids),
        )

    def _advance(self, group: GroupState, chunk: int) -> GroupState:
        rows = []
        for row in group.rows:
            done = min(row.shape.prompt_tokens, row.prompt_done + chunk)
            generated = row.generated + (done == row.shape.prompt_tokens)
            if generated >= row.shape.max_output_tokens:
                self.finished[row.id] = self.steps
            else:
                rows.append(replace(row, prompt_done=done, generated=generated))
        return replace(group, rows=tuple(rows), last_dispatch=self.steps)

    def _live(self, group: GroupState) -> int:
        longest = max((r.prompt_done + r.generated for r in group.rows), default=0)
        return len(group.rows) * -(-longest // 256) * 256 * 28 * KIB


def test_sch_05_large_background_job_starts_under_a_steady_stream() -> None:
    # Room for the review and the interactive reserve, but not for normal jobs beside them.
    sim = Simulation(budget_mib=2560 + 231 + 70)
    for i in range(4):
        sim.send(f"n{i}", N, 1024)
    sim.step()
    sim.send("review", B, 8448)
    for i in range(4, 480):
        if i % 4 == 0:
            sim.send(f"n{i}", N, 1024)
        if i % 40 == 0:
            sim.send(f"i{i}", I, 768)
        sim.step()
    assert 1 < sim.started["review"] < 200
    assert "review" in sim.finished
    # Interactive work keeps moving before, during and after the wait for the review.
    delays = [sim.started.get(f"i{i}", 10_000) - (i - 2) for i in range(40, 440, 40)]
    assert max(delays) <= 80


def test_sch_02_review_chat_and_questions_share_the_engine() -> None:
    """The demonstration in PRD section 13."""
    sim = Simulation(budget_mib=8192)
    sim.send("review", B, 8448, output=256)
    sim.send("chat", N, 768, output=256)
    sim.step()
    assert set(sim.started) == {"review", "chat"}
    for i in range(3):
        sim.send(f"q{i}", I, 768)
    sim.step()
    assert set(sim.started) == {"review", "chat", "q0", "q1", "q2"}
    assert len(sim.state.groups) == 3
    while sim.state.groups:
        sim.step()
    assert max(sim.finished[f"q{i}"] for i in range(3)) < sim.finished["review"]
    assert len(sim.finished) == 5
