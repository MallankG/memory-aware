from dataclasses import replace

import pytest
from policy.policy_cases import (
    BASELINE,
    CELL_MEMORY,
    CELLS,
    LIMITS,
    MEMORY,
    B,
    I,
    N,
    PickyMemory,
    admitted,
    group,
    pool,
    reasons,
    snapshot,
    waiting,
)

from engine_app.contracts.codec import from_json, to_json
from engine_app.contracts.enums import ReasonCode, ServiceClass
from engine_app.contracts.memory import KIB, MIB, UNIFIED, OperationKind, PoolFacts, RowShape
from engine_app.contracts.policy import ActiveRow, Dispatch, GroupState, Plan, Snapshot
from engine_app.contracts.requests import Limits
from engine_app.policy import check_alone, decide

R = ReasonCode
# W 1792 + T 384 + H 384. What is left of a budget below 3840 MiB is for the cache.
OVERHEAD = 2560
# One reference request is 2560 positions of 28 KiB.
RESERVE = 70


def test_policy_functions_match_the_protocol() -> None:
    from engine_app import policy
    from engine_app.contracts.policy import Policy

    checked: Policy = policy
    assert checked.decide is decide


# SCH-1 order


def test_sch_01_first_come_first_served_within_a_class() -> None:
    plan = decide(
        snapshot(waiting("c", arrival=3), waiting("a", arrival=1), waiting("b", arrival=2)),
        LIMITS,
        MEMORY,
    )
    assert [a.request_id for a in plan.admissions] == ["a", "b", "c"]


def test_sch_01_equal_arrival_is_repeatable() -> None:
    a, b = waiting("a"), waiting("b")
    assert decide(snapshot(a, b), LIMITS, MEMORY) == decide(snapshot(b, a), LIMITS, MEMORY)


def test_sch_01_skips_only_what_cannot_start() -> None:
    # The big one needs 231 MiB of cache, plus the reserve.
    state = snapshot(
        waiting("big", positions=8448, arrival=1),
        waiting("small", arrival=2),
        groups=(group(1, B, 8448),),
        budget_mib=OVERHEAD + 231 + RESERVE + 100,
    )
    plan = decide(state, LIMITS, MEMORY)
    assert reasons(plan) == {"big": R.WAIT_MEMORY, "small": R.ADMITTED_NEW_GROUP}
    assert plan.bypassed == ("big",)


def test_sch_01_classes_follow_the_cycle_position() -> None:
    requests = (waiting("n", N, arrival=1), waiting("b", B, arrival=2), waiting("i", I, arrival=3))
    order = {
        position: [
            d.request_id
            for d in decide(snapshot(*requests, cycle=position), LIMITS, MEMORY).decisions
        ]
        for position in (0, 1, 3)
    }
    assert order == {0: ["i", "n", "b"], 1: ["n", "i", "b"], 3: ["b", "i", "n"]}


def test_sch_01_expired_requests_leave_first() -> None:
    plan = decide(
        snapshot(waiting("old", expires_at=100.0), waiting("new", expires_at=100.1)),
        LIMITS,
        MEMORY,
    )
    assert plan.expired == ("old",)
    assert reasons(plan) == {"old": R.EXPIRED, "new": R.ADMITTED_NEW_GROUP}


# SCH-2 interactive reserve


def test_sch_02_interactive_reserve() -> None:
    """A review and a normal chat are active. Interactive work of the reserve size gets in."""
    state = snapshot(
        waiting("q", I, positions=2560, arrival=9),
        groups=(group(1, B, 8448), group(2, N, 768)),
        budget_mib=OVERHEAD + 231 + 21 + RESERVE,
    )
    assert admitted(decide(state, LIMITS, MEMORY)) == [("q", 3)]


@pytest.mark.parametrize(
    ("spare", "reason"),
    [(RESERVE, R.ADMITTED_NEW_GROUP), (RESERVE - 1, R.WAIT_INTERACTIVE_RESERVE)],
)
def test_sch_02_memory_reserve_boundary(spare: int, reason: ReasonCode) -> None:
    state = snapshot(
        waiting("n"), groups=(group(1, B, 8448),), budget_mib=OVERHEAD + 231 + 21 + spare
    )
    assert reasons(decide(state, LIMITS, MEMORY)) == {"n": reason}


def test_sch_02_running_interactive_work_uses_the_reserve_first() -> None:
    # The running question holds 21 of the 70 reserved MiB, so only 49 more stay free.
    budget = OVERHEAD + 21 + RESERVE
    state = snapshot(waiting("n"), groups=(group(1, I, 768),), budget_mib=budget)
    assert reasons(decide(state, LIMITS, MEMORY)) == {"n": R.ADMITTED_NEW_GROUP}


def test_sch_02_group_reserve() -> None:
    groups = (group(1, B), group(2, N, 8448))
    plan = decide(snapshot(waiting("n"), waiting("i", I, arrival=2), groups=groups), LIMITS, MEMORY)
    assert reasons(plan) == {"i": R.ADMITTED_NEW_GROUP, "n": R.WAIT_PADDING}
    without_join = (group(1, B), group(2, N, paused=True))
    plan = decide(snapshot(waiting("n"), groups=without_join), LIMITS, MEMORY)
    assert reasons(plan) == {"n": R.WAIT_INTERACTIVE_RESERVE}


def test_sch_02_background_leaves_room_for_normal() -> None:
    state = snapshot(waiting("b", B), waiting("n", N), groups=(group(1, B, paused=True),))
    assert reasons(decide(state, LIMITS, MEMORY)) == {
        "b": R.WAIT_GROUP_SLOT,
        "n": R.ADMITTED_NEW_GROUP,
    }


def test_sch_02_row_reserve() -> None:
    seven = group(1, N, *[768] * 7)
    plan = decide(
        snapshot(waiting("n"), waiting("i", I), waiting("i2", I, arrival=2), groups=(seven,)),
        LIMITS,
        MEMORY,
    )
    assert reasons(plan) == {
        "i": R.ADMITTED_NEW_GROUP,
        "i2": R.WAIT_ROW_SLOT,
        "n": R.WAIT_ROW_SLOT,
    }
    plan = decide(snapshot(waiting("n"), groups=(seven,)), LIMITS, MEMORY)
    assert reasons(plan) == {"n": R.WAIT_INTERACTIVE_RESERVE}


def test_sch_02_exclusive_work_starts_only_on_an_idle_engine() -> None:
    budget = OVERHEAD + 231 + RESERVE - 1
    big = waiting("big", B, positions=8448)
    assert reasons(decide(snapshot(big, budget_mib=budget), LIMITS, MEMORY)) == {
        "big": R.ADMITTED_NEW_GROUP
    }
    busy = snapshot(big, groups=(group(1, N),), budget_mib=budget)
    assert reasons(decide(busy, LIMITS, MEMORY)) == {"big": R.WAIT_EXCLUSIVE}
    # Interactive work goes first even when the cycle is at background.
    both = snapshot(big, waiting("i", I, arrival=2), budget_mib=budget, cycle=3)
    assert reasons(decide(both, LIMITS, MEMORY)) == {
        "i": R.ADMITTED_NEW_GROUP,
        "big": R.WAIT_EXCLUSIVE,
    }


# SCH-3 placement


def test_sch_03_joins_while_memory_is_comfortable() -> None:
    state = snapshot(waiting("n", positions=512), groups=(group(1, N, 768),))
    plan = decide(state, LIMITS, MEMORY)
    assert admitted(plan) == [("n", 1)]
    assert reasons(plan) == {"n": R.ADMITTED_JOIN}


def test_sch_03_separates_when_memory_is_tight() -> None:
    state = snapshot(
        waiting("n", positions=512),
        groups=(group(1, N, 768),),
        budget_mib=OVERHEAD + 42 + RESERVE,
    )
    assert admitted(decide(state, LIMITS, MEMORY)) == [("n", 2)]


@pytest.mark.parametrize(("extra", "group_id"), [(0, 1), (-1, 2)])
def test_sch_03_comfort_is_exactly_85_percent(extra: int, group_id: int) -> None:
    # The join peaks at 3400 MiB: W 2574, cache 42, T 384 and a margin of 400.
    baseline = (3400 - 384 - 400 - 42) * MIB
    facts = {UNIFIED: PoolFacts(4000 * MIB + extra, baseline, baseline)}
    state = snapshot(waiting("n", positions=512), groups=(group(1, N, 768),), memory=facts)
    plan = decide(state, LIMITS, MEMORY)
    assert admitted(plan) == [("n", group_id)]
    if group_id == 1:
        assert plan.decisions[0].projected == {UNIFIED: 3400 * MIB}


def test_sch_03_prefers_least_padding_then_lowest_group() -> None:
    groups = (group(1, N, 1024), group(2, N, 768), group(3, N, 768))
    limits = Limits(max_groups=5)
    plan = decide(snapshot(waiting("n"), groups=groups), limits, MEMORY)
    assert admitted(plan) == [("n", 2)]


def test_sch_03_never_joins_another_class_or_a_paused_group() -> None:
    state = snapshot(waiting("n"), groups=(group(1, B), group(2, N, paused=True)))
    assert admitted(decide(state, Limits(max_groups=4), MEMORY)) == [("n", 3)]


def test_sch_03_worked_example_peaks() -> None:
    """The review stays alone. Its three questions share one group. Section 7 gives 2,854 MiB."""
    requests = [waiting("review", N, 8448, 1)] + [waiting(f"q{i}", N, 768, 2 + i) for i in range(3)]
    plan = decide(snapshot(*requests, budget_mib=3072), LIMITS, MEMORY)
    assert admitted(plan) == [("review", 1), ("q0", 2), ("q1", 2), ("q2", 2)]
    assert plan.decisions[-1].projected == {UNIFIED: 2854 * MIB}


# SCH-4 padding


@pytest.mark.parametrize(("percent", "joins"), [(25, True), (24, False)])
def test_sch_04_padding_limit(percent: int, joins: bool) -> None:
    # Rows of 1024 and 512 positions waste exactly 25%.
    state = snapshot(waiting("n", positions=512), groups=(group(1, N, 1024),))
    plan = decide(state, Limits(max_padding_percent=percent), MEMORY)
    assert plan.admissions[0].new_group is not joins


def test_sch_04_next_padding_step_is_refused() -> None:
    # 5120 and 2560 positions waste 25%. One block less wastes 26.25%.
    for positions, new_group in ((2560, False), (2304, True)):
        state = snapshot(waiting("n", positions=positions), groups=(group(1, N, 5120),))
        assert decide(state, LIMITS, MEMORY).admissions[0].new_group is new_group


# SCH-5 starvation


@pytest.mark.parametrize(
    ("bypasses", "reason"), [(7, R.ADMITTED_JOIN), (8, R.WAIT_PROTECTED_REQUEST)]
)
def test_sch_05_protected_request_holds_back_younger_work(
    bypasses: int, reason: ReasonCode
) -> None:
    state = snapshot(
        waiting("old", B, 8448, arrival=1, bypasses=bypasses),
        waiting("young", N, arrival=5),
        groups=(group(1, N), group(2, B)),
    )
    plan = decide(state, LIMITS, MEMORY)
    assert reasons(plan) == {"old": R.WAIT_PADDING, "young": reason}


def test_sch_05_protected_request_is_considered_first() -> None:
    state = snapshot(waiting("i", I, arrival=2), waiting("old", B, arrival=1, bypasses=8))
    assert [d.request_id for d in decide(state, LIMITS, MEMORY).decisions] == ["old", "i"]


def test_sch_05_protection_starts_within_a_plan() -> None:
    state = snapshot(
        waiting("old", B, 8448, arrival=1, bypasses=6),
        *(waiting(f"n{i}", N, arrival=2 + i) for i in range(4)),
        groups=(group(1, B),),
    )
    plan = decide(state, LIMITS, MEMORY)
    assert [a.request_id for a in plan.admissions] == ["n0", "n1"]
    assert plan.bypassed == ("old", "old")
    assert reasons(plan)["n2"] is R.WAIT_PROTECTED_REQUEST


def test_sch_05_older_work_is_not_held_back() -> None:
    state = snapshot(
        waiting("older", N, arrival=1),
        waiting("old", B, 8448, arrival=2, bypasses=8),
        groups=(group(1, B),),
    )
    assert reasons(decide(state, LIMITS, MEMORY))["older"] is R.ADMITTED_NEW_GROUP


def test_sch_05_interactive_keeps_only_its_reserve() -> None:
    old = waiting("old", B, 8448, arrival=1, bypasses=8)
    state = snapshot(
        old,
        waiting("i1", I, arrival=2),
        waiting("i2", I, arrival=3),
        groups=(group(1, B),),
    )
    assert reasons(decide(state, LIMITS, MEMORY)) == {
        "old": R.WAIT_PADDING,
        "i1": R.ADMITTED_NEW_GROUP,
        "i2": R.WAIT_PROTECTED_REQUEST,
    }
    larger = snapshot(old, waiting("i", I, 2816, arrival=2), groups=(group(1, B),))
    assert reasons(decide(larger, LIMITS, MEMORY))["i"] is R.WAIT_PROTECTED_REQUEST


def test_sch_05_protected_interactive_request_holds_back_everyone() -> None:
    state = snapshot(
        waiting("old", I, 8448, arrival=1, bypasses=8),
        waiting("i", I, arrival=2),
        groups=(group(1, B, 8448),),
        budget_mib=OVERHEAD + 231 + 100,
    )
    assert reasons(decide(state, LIMITS, MEMORY)) == {
        "old": R.WAIT_MEMORY,
        "i": R.WAIT_PROTECTED_REQUEST,
    }


@pytest.mark.parametrize("spare", [RESERVE - 1, -1])
def test_sch_05_no_protection_for_exclusive_or_impossible_requests(spare: int) -> None:
    state = snapshot(
        waiting("old", B, 8448, arrival=1, bypasses=50),
        waiting("n", N, arrival=2),
        groups=(group(1, N),),
        budget_mib=OVERHEAD + 231 + spare,
    )
    plan = decide(state, LIMITS, MEMORY)
    assert reasons(plan) == {
        "old": R.WAIT_EXCLUSIVE if spare > 0 else R.WAIT_MEMORY,
        "n": R.ADMITTED_JOIN,
    }


# SCH-6 turns


def turns(count: int, *groups: tuple[int, ServiceClass]) -> list[int]:
    last = dict.fromkeys((g for g, _ in groups), 0)
    position, ran = 0, []
    for step in range(1, count + 1):
        states = tuple(group(g, c, last_dispatch=last[g]) for g, c in groups)
        plan = decide(snapshot(groups=states, cycle=position), LIMITS, MEMORY)
        assert plan.dispatch is not None
        ran.append(plan.dispatch.group_id)
        last[plan.dispatch.group_id] = step
        position = plan.cycle_position
    return ran


def test_sch_06_interactive_and_background_share_four_to_one() -> None:
    assert turns(5, (1, I), (2, B)) == [1, 1, 2, 1, 1]


def test_sch_06_full_cycle() -> None:
    assert turns(7, (1, I), (2, N), (3, B)) == [1, 2, 1, 3, 1, 2, 1]


def test_sch_06_rotates_within_a_class() -> None:
    assert turns(4, (1, N), (2, N)) == [1, 2, 1, 2]


def test_sch_06_nothing_ready_keeps_the_position() -> None:
    plan = decide(snapshot(groups=(group(1, I, paused=True),), cycle=4), LIMITS, MEMORY)
    assert plan == Plan(cycle_position=4)


# SCH-7 chunks and the step check


def test_sch_07_one_chunk_per_plan() -> None:
    plan = decide(snapshot(groups=(group(1, B, 8448),)), LIMITS, MEMORY)
    assert plan.dispatch == Dispatch(1, 256)


def picky(largest: int = 1 << 40, chunk_price: int = 0) -> PickyMemory:
    return PickyMemory(
        MEMORY.geometry,
        transient_bytes=384 * MIB,
        largest=largest,
        bytes_per_chunk_token=chunk_price,
    )


@pytest.mark.parametrize(("budget", "chunk"), [(256, 256), (255, 64), (64, 64), (63, None)])
def test_sch_07_smaller_chunk_when_the_step_does_not_fit(budget: int, chunk: int | None) -> None:
    state = snapshot(groups=(group(1, N, 768),), budget_mib=OVERHEAD + 21 + budget)
    plan = decide(state, LIMITS, picky(chunk_price=MIB))
    assert plan.dispatch == (Dispatch(1, chunk) if chunk else None)


def test_sch_07_another_group_when_no_chunk_fits() -> None:
    state = snapshot(groups=(group(1, I, 8448), group(2, B, 768)))
    plan = decide(state, LIMITS, picky(largest=4096))
    assert plan.dispatch == Dispatch(2, 256)
    assert plan.cycle_position == 4


# SCH-8 replay


def test_sch_08_input_order_does_not_matter() -> None:
    requests = (waiting("a", N, 8448, 1), waiting("b", B, 768, 2), waiting("c", I, 512, 3))
    groups = (group(1, N), group(2, B, 2048))
    facts = {
        UNIFIED: PoolFacts(4096 * MIB, BASELINE, BASELINE),
        "host": PoolFacts(2048 * MIB, 100, 100),
    }
    state = snapshot(*requests, groups=groups, memory=facts)
    shuffled = snapshot(
        *reversed(requests), groups=groups[::-1], memory=dict(reversed(facts.items()))
    )
    plan = decide(state, LIMITS, MEMORY)
    assert to_json(decide(shuffled, LIMITS, MEMORY)) == to_json(plan)
    assert to_json(decide(from_json(Snapshot, to_json(state)), LIMITS, MEMORY)) == to_json(plan)


# Pools and calibration


def test_every_pool_must_fit() -> None:
    facts = {**pool(8192), "host": PoolFacts(500 * MIB, 200 * MIB, 200 * MIB)}
    plan = decide(snapshot(waiting("n"), groups=(group(1, B),), memory=facts), LIMITS, MEMORY)
    assert reasons(plan) == {"n": R.WAIT_MEMORY}
    assert plan.decisions[0].projected["host"] == 584 * MIB
    assert plan.dispatch is None


def test_unmeasured_cache_pool_never_fits() -> None:
    plan = decide(snapshot(waiting("n"), memory={}), LIMITS, MEMORY)
    assert reasons(plan) == {"n": R.WAIT_MEMORY}


@pytest.mark.parametrize(("cells", "count"), [(768 * 2 + 2560, 2), (768 * 2 + 2559, 1)])
def test_cells_pool_is_a_fixed_supply(cells: int, count: int) -> None:
    facts = {**pool(4096), CELLS: PoolFacts(cells * 28 * KIB, 0, 0)}
    state = snapshot(waiting("a"), waiting("b", arrival=2), memory=facts)
    plan = decide(state, LIMITS, CELL_MEMORY)
    assert len(plan.admissions) == count
    assert plan.dispatch == Dispatch(1, 256)


def test_uncalibrated_shape_waits() -> None:
    state = snapshot(waiting("big", positions=8448), waiting("n", arrival=2))
    plan = decide(state, LIMITS, picky(largest=2560))
    assert reasons(plan) == {"big": R.WAIT_MEMORY, "n": R.ADMITTED_NEW_GROUP}


def test_uncalibrated_join_uses_a_new_group() -> None:
    state = snapshot(waiting("n"), groups=(group(1, N),))
    plan = decide(state, LIMITS, replace(picky(), missing=("join",)))
    assert reasons(plan) == {"n": R.ADMITTED_NEW_GROUP}


@pytest.mark.parametrize("kind", ["prefill", "decode"])
def test_request_waits_unless_all_its_steps_are_calibrated(kind: OperationKind) -> None:
    plan = decide(snapshot(waiting("n")), LIMITS, replace(picky(), missing=(kind,)))
    assert reasons(plan) == {"n": R.WAIT_MEMORY}
    assert plan.dispatch is None


@pytest.mark.parametrize(("left", "runs"), [((1, 0), False), ((0, 0), True)])
def test_a_step_is_prefill_while_any_prompt_is_unread(left: tuple[int, ...], runs: bool) -> None:
    rows = tuple(ActiveRow(f"r{i}", RowShape(512, 256), i, 512 - n) for i, n in enumerate(left))
    state = snapshot(groups=(GroupState(1, N, rows),))
    plan = decide(state, LIMITS, replace(picky(), missing=("prefill",)))
    assert (plan.dispatch is not None) is runs


def test_uncalibrated_running_group_does_not_block_others() -> None:
    state = snapshot(waiting("n"), groups=(group(1, B, 8448),))
    plan = decide(state, LIMITS, picky(largest=2560))
    assert admitted(plan) == [("n", 2)]
    assert plan.dispatch == Dispatch(2, 256)


# MEM-5 as a decision


def test_check_alone_accepts_exactly_what_fits() -> None:
    shape = RowShape(8192, 256)
    # Work that is running now does not count against an idle engine.
    assert check_alone(shape, pool(OVERHEAD + 231, 100), LIMITS, MEMORY) is None
    assert check_alone(shape, pool(OVERHEAD + 230), LIMITS, MEMORY) == {
        UNIFIED: (OVERHEAD + 231) * MIB
    }


def test_check_alone_budget_covers_its_own_margin() -> None:
    shape = RowShape(131_072, 256)
    needed = check_alone(shape, pool(4096), LIMITS, MEMORY)
    assert needed is not None
    size = needed[UNIFIED]
    fact = PoolFacts(size, BASELINE, BASELINE)
    assert check_alone(shape, {UNIFIED: fact}, LIMITS, MEMORY) is None
    below = PoolFacts(size - 1, BASELINE, BASELINE)
    assert check_alone(shape, {UNIFIED: below}, LIMITS, MEMORY) is not None


def test_check_alone_uncalibrated() -> None:
    assert check_alone(RowShape(8192, 256), pool(8192), LIMITS, picky(largest=100)) == {}
