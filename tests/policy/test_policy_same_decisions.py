"""SCL-2: the fast policy decides exactly what the slow one of WP-02 decided.

The policy remembers prices between plans. So every test here asks it about several states in a
row, in one thread, while budgets, baselines, limits and calibrations change in between.
"""

import json
from dataclasses import replace
from fractions import Fraction
from random import Random

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from policy import reference
from policy.policy_cases import MEMORY, PickyMemory, pool, snapshot, waiting
from policy.test_policy_properties import cases

import engine_app.policy
from bench.load.states import loaded_engine
from engine_app.backends.fake.memory_model import FakeMemoryModel
from engine_app.contracts.codec import to_json
from engine_app.contracts.enums import PressureLevel, RequestState, ServiceClass
from engine_app.contracts.memory import (
    KIB,
    MIB,
    CacheGeometry,
    GroupShape,
    MemoryModel,
    Operation,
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
from engine_app.memory import CalibrationPoint, CalibrationTable, LayoutMemoryModel
from engine_app.memory.calibration import OPERATION_KINDS
from engine_app.policy import decide
from engine_app.policy.pricing import MOST_LAYOUTS, MOST_MODELS, MOST_ROWS, _remembered

CLASSES = tuple(ServiceClass)


def assert_same(state: Snapshot, limits: Limits, memory: MemoryModel) -> None:
    plan, expected = decide(state, limits, memory), reference.decide(state, limits, memory)
    assert plan == expected
    assert to_json(plan) == to_json(expected)


@settings(max_examples=400, deadline=None)
@given(st.lists(cases(), min_size=1, max_size=3))
def test_scl_02_same_plans_with_the_contract_only(
    several: list[tuple[Snapshot, Limits, FakeMemoryModel]],
) -> None:
    """The fake model has none of the shortcuts, so this is the plain path."""
    for state, limits, memory in several:
        assert_same(state, limits, memory)


# The real memory model, with everything random


def some_model(random: Random) -> LayoutMemoryModel:
    layout = random.choice(("dense", "dense", "cells"))
    home = random.choice(("unified", "gpu:0"))
    geometry = CacheGeometry(
        layout,  # type: ignore[arg-type]
        random.choice((1, 28, 56)) * KIB,
        random.choice((1, 100, 256)),
        f"cells:{home}" if layout == "cells" else home,
    )
    # Sizes beside block borders, holes for some row counts, and kinds that were never measured.
    sizes = {random.choice((300, 512, 513, 1024, 2500, 4096, 9000)) for _ in range(5)}
    kinds = [k for k in OPERATION_KINDS if random.random() < 0.97]
    points = tuple(
        CalibrationPoint(kind, rows, chunk, size, random.randrange(600) * MIB)
        for kind in kinds
        for rows in (1, 2, 4, 8)
        for size in sizes
        for chunk in (64, 256)
        if random.random() < 0.9
    )
    return LayoutMemoryModel(
        geometry, CalibrationTable("test", points), home if layout == "cells" else None
    )


def some_facts(random: Random, model: LayoutMemoryModel) -> dict[str, PoolFacts]:
    facts = {}
    names = [model.temporary_pool]
    if model.temporary_pool != "unified":
        names.append("host")
    for name in names:
        baseline = random.randrange(2000) * MIB
        budget = baseline + random.randrange(300, 3500) * MIB
        in_use = baseline + random.randrange(400) * MIB
        facts[name] = PoolFacts(budget, baseline, in_use, random.randrange(300) * MIB)
    if model.geometry.layout == "cells" and random.random() < 0.98:
        cells = random.randrange(1, 40_000) * model.geometry.bytes_per_token
        facts[model.geometry.pool] = PoolFacts(cells, 0, 0)
    items = list(facts.items())
    random.shuffle(items)
    return dict(items)


def some_row(random: Random) -> RowShape:
    prompt = random.choice((random.randrange(1, 700), random.randrange(1, 9000)))
    return RowShape(prompt, random.choice((1, 64, 256, 1024)))


def some_limits(random: Random) -> Limits:
    chunk = random.choice((64, 256))
    return Limits(
        max_active=random.randrange(1, 14),
        max_groups=random.randrange(1, 7),
        max_padding_percent=random.choice((0, 25, 60)),
        comfort_percent=random.choice((50, 85)),
        protect_after_bypasses=random.choice((1, 2, 8, 8)),
        chunk_tokens=chunk,
        reserve_prompt_tokens=random.choice((256, 2048)),
        constrained_chunk_tokens=random.choice((64, chunk)),
    )


def some_state(random: Random, facts: dict[str, PoolFacts]) -> Snapshot:
    groups = tuple(
        GroupState(
            id,
            random.choice(CLASSES),
            tuple(
                ActiveRow(f"g{id}r{n}", some_row(random), random.randrange(99), done, 0)
                for n in range(random.choice((0, 1, 2, 3, 5)))
                for done in (random.choice((0, 9000)),)
            ),
            random.randrange(6),
            random.random() < 0.15,
        )
        for id in random.sample(range(1, 40), random.randrange(6))
    )
    pressed = [PressureState(PressureLevel.NORMAL, "one")]
    pressed += [PressureState(level, "closed") for level in PressureLevel]
    # Few different shapes, so that many requests share an answer.
    shapes = [some_row(random) for _ in range(8)]
    requests = tuple(
        WaitingRequest(
            f"w{n:02}",
            "c",
            random.choice(CLASSES),
            random.choice(shapes) if random.random() < 0.7 else some_row(random),
            random.randrange(30),
            random.choice((50.0, 200.0, 200.0, 200.0, 200.0)),
            random.choice((0, 0, 0, 1, 6, 7, 8)),
        )
        for n in range(random.randrange(25))
    )
    return Snapshot(
        100.0,
        1,
        facts,
        requests,
        groups,
        random.choice(pressed) if random.random() < 0.3 else PressureState(),
        random.randrange(7),
        40,
    )


def next_state(random: Random, state: Snapshot, facts: dict[str, PoolFacts]) -> Snapshot:
    """One step later. Most things stay as they are, so remembered answers are used again."""
    requests, groups = list(state.waiting), list(state.groups)
    match random.randrange(9):
        case 0 if requests:
            requests.pop(random.randrange(len(requests)))
        case 1:
            new = WaitingRequest("new", "c", random.choice(CLASSES), some_row(random), 50, 200.0, 0)
            requests = [r for r in requests if r.id != "new"] + [new]
        case 2 if requests:
            at = random.randrange(len(requests))
            requests[at] = replace(requests[at], bypasses=requests[at].bypasses + 1)
        case 3 if groups:
            at = random.randrange(len(groups))
            groups[at] = replace(groups[at], paused=not groups[at].paused)
        case 4 if groups:
            at = random.randrange(len(groups))
            rows = tuple(replace(row, prompt_done=9000) for row in groups[at].rows[1:])
            groups[at] = replace(groups[at], rows=rows, last_dispatch=random.randrange(6))
        case 5:
            state = replace(state, pressure=PressureState(PressureLevel.NORMAL, "one"))
        case 6:
            state = replace(state, pressure=PressureState(random.choice(list(PressureLevel))))
        case _:
            pass
    return replace(
        state,
        memory=facts,
        waiting=tuple(requests),
        groups=tuple(groups),
        cycle_position=random.randrange(7),
    )


def corrected(random: Random, model: LayoutMemoryModel) -> LayoutMemoryModel:
    """As after a low estimate."""
    raised = tuple(replace(p, peak=p.peak + 50 * MIB) for p in model.calibration.points)
    return replace(model, calibration=replace(model.calibration, points=raised))


@settings(max_examples=600, deadline=None)
@given(st.integers(0, 2**64))
def test_scl_02_same_plans_while_everything_changes(seed: int) -> None:
    random = Random(seed)
    model, limits = some_model(random), some_limits(random)
    facts = some_facts(random, model)
    state = some_state(random, facts)
    for _ in range(10):
        if random.random() < 0.2:
            state = some_state(random, facts)
        state = next_state(random, state, facts)
        assert_same(state, limits, model)
        match random.randrange(8):
            case 0:
                model = corrected(random, model)
            case 1:
                facts = some_facts(random, model)
            case 2:
                name = random.choice(list(facts))
                change = {random.choice(("budget", "baseline", "in_use")): 1500 * MIB}
                facts = {**facts, name: replace(facts[name], **change)}
            case 3:
                limits = some_limits(random)
            case _:
                pass


@pytest.mark.parametrize("seed", range(12))
def test_scl_02_same_plans_at_64_rows_and_1000_requests(seed: int) -> None:
    """The states of the load test itself, before and after buffers are released."""
    engine = loaded_engine(seed).engine
    state = engine._snapshot(engine._in_state(RequestState.QUEUED))
    for released in (False, True):
        memory = engine._facts(released=released)
        assert_same(replace(state, memory=memory), engine._limits, engine._memory)


class BothPolicies:
    """Lets an engine use the fast policy, and stops it if the old one says something else."""

    check_alone = staticmethod(engine_app.policy.check_alone)
    update_pressure = staticmethod(engine_app.policy.update_pressure)
    plans = 0

    def decide(self, state: Snapshot, limits: Limits, memory: MemoryModel) -> Plan:
        plan = engine_app.policy.decide(state, limits, memory)
        assert plan == reference.decide(state, limits, memory)
        self.plans += 1
        return plan


@pytest.mark.parametrize("seed", range(6))
def test_scl_02_a_running_engine_gets_the_same_plans(seed: int) -> None:
    """Requests come, start, end and are canceled, and measured memory corrects prices."""
    policy = BothPolicies()
    loaded = loaded_engine(seed, active=24, waiting=60, policy=policy, calm=True)
    for _ in range(80):
        loaded.tick()  # It fails if the engine stopped, as it does when a plan differs.
    assert policy.plans >= 80


# The shortcuts of the memory model


@settings(max_examples=400, deadline=None)
@given(st.integers(0, 2**64))
def test_scl_02_shortcuts_give_the_prices_of_the_contract(seed: int) -> None:
    random = Random(seed)
    model = some_model(random)
    rows = tuple(some_row(random) for _ in range(random.randrange(5)))
    more = model.extend(GroupShape(rows))
    for _ in range(8):
        row = some_row(random)
        after = GroupShape((*rows, row))
        reserved, padding = model.reserved(after), model.padding_share(after)
        standing = model.same_price(row)
        for like in (row, standing):
            assert more.padding_share(like) == padding
            assert model.reserved(GroupShape((*rows, like))) == reserved
            for kind in OPERATION_KINDS:
                chunk = random.choice((64, 256, 300))
                expected = price(model, Operation(kind, GroupShape(rows), after, chunk))
                try:
                    cache, temporary = more.cost((kind,), like, chunk)
                except UncalibratedShape:
                    assert expected is None
                else:
                    assert {model.temporary_pool: temporary} == expected
                    assert {model.cache_pool: cache} == reserved
        facts = some_facts(random, model)
        transient = {model.temporary_pool: random.randrange(500) * MIB}
        least = {model.cache_pool: random.choice((0, reserved[model.cache_pool]))}
        found = model.peaks(facts, least)(
            [reserved.get(pool, 0) for pool in facts], [transient.get(pool, 0) for pool in facts]
        )
        expected_peak = model.projected_peak(facts, reserved, transient)
        assert dict(zip(facts, found, strict=True)) == expected_peak
        assert isinstance(padding, Fraction)


def price(model: LayoutMemoryModel, op: Operation) -> dict[str, int] | None:
    """Straight from the table, without what the model remembers."""
    try:
        point = model.calibration.find(op)
    except UncalibratedShape:
        return None
    whole = -(-point.peak * 6 // (5 * MIB)) * MIB
    return {model.temporary_pool: max(256 * MIB, whole)}


# What is remembered


def test_scl_02_a_new_model_or_budget_drops_old_prices() -> None:
    request = waiting("w", positions=2048)
    for size in (100, 5000, 100):
        memory = replace(MEMORY, transient_bytes=size * MIB)
        for budget in (8192, 2500, 8192):
            assert_same(snapshot(request, budget_mib=budget), Limits(), memory)


def test_scl_02_what_is_remembered_has_a_limit() -> None:
    """Shapes that never repeat, on a model that cannot say which ones are alike."""
    memory = PickyMemory(MEMORY.geometry, largest=1 << 40)
    for start in range(0, 6 * MOST_ROWS, 512):
        rows = tuple(
            replace(waiting(f"w{i}", arrival=i), shape=RowShape(start + i + 1, 1))
            for i in range(512)
        )
        group = GroupState(
            1, ServiceClass.NORMAL, tuple(ActiveRow(f"r{start}", r.shape, 1) for r in rows[:1])
        )
        decide(replace(snapshot(*rows), groups=(group,), memory=pool(40_000)), Limits(), memory)
    for _ in range(2 * MOST_MODELS):
        decide(snapshot(waiting("w")), Limits(), replace(MEMORY))
    assert len(_remembered.prices) <= MOST_MODELS
    decide(snapshot(waiting("w")), Limits(), memory)
    (prices,) = [p for p in _remembered.prices if p.memory is memory]
    assert len(prices._layouts) <= MOST_LAYOUTS
    for layout in prices._layouts.values():
        assert len(layout._costs) <= MOST_ROWS and len(layout._padding) <= MOST_ROWS
    assert prices._idle is not None
    assert all(len(rows) <= 4 * MOST_ROWS for rows in prices._idle._rows.values())


def test_scl_02_remembered_prices_make_no_difference_to_json() -> None:
    state = snapshot(*(waiting(f"w{i}", arrival=i) for i in range(5)))
    first, second = (json.loads(to_json(decide(state, Limits(), MEMORY))) for _ in range(2))
    assert first == second
