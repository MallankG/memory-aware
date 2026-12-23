from dataclasses import replace

import pytest
from hypothesis import given
from hypothesis import strategies as st

from engine_app.contracts.backend import BackendMemory
from engine_app.contracts.memory import (
    HOST,
    KIB,
    MIB,
    UNIFIED,
    CacheGeometry,
    GroupShape,
    MemoryModel,
    Operation,
    OperationKind,
    PoolFacts,
    RowShape,
    UncalibratedShape,
)
from engine_app.memory import (
    CalibrationPoint,
    CalibrationTable,
    LayoutMemoryModel,
    safety_margin,
    synthetic_table,
)

GPU, CELLS = "gpu:0", "cells:gpu:0"
DENSE = CacheGeometry("dense", 28 * KIB, 256, UNIFIED)
CELL = CacheGeometry("cells", 28 * KIB, 1, CELLS)
TABLE = synthetic_table(DENSE, max_rows=4, max_positions=8448, other_groups_bytes=0)
REVIEW, QUESTION = RowShape(8192, 256), RowShape(512, 256)
QUESTIONS = GroupShape((QUESTION,) * 3)
MIXED = GroupShape((REVIEW, *QUESTIONS.rows))


def one_point(kind: OperationKind, peak: int) -> CalibrationTable:
    return CalibrationTable("test", (CalibrationPoint(kind, 4, 256, 8448, peak),))


def dense() -> LayoutMemoryModel:
    return LayoutMemoryModel(DENSE, TABLE)


def cells() -> LayoutMemoryModel:
    return LayoutMemoryModel(CELL, TABLE, device_pool=GPU)


def test_prd_worked_example_to_the_byte() -> None:
    # 320 MiB measured plus 20% is the example's T of 384 MiB.
    model: MemoryModel = LayoutMemoryModel(DENSE, one_point("join", 320 * MIB))
    assert model.reserved(MIXED) == {UNIFIED: 924 * MIB}
    assert model.reserved(GroupShape((REVIEW,))) == {UNIFIED: 231 * MIB}
    assert model.reserved(QUESTIONS) == {UNIFIED: 63 * MIB}
    assert round(float(model.padding_share(MIXED)) * 100, 1) == 68.2

    temporary = model.transient(Operation("join", QUESTIONS, MIXED, 256))
    assert temporary == {UNIFIED: 384 * MIB}
    facts = {UNIFIED: PoolFacts(3072 * MIB, 1792 * MIB, 1792 * MIB)}
    one = model.projected_peak(facts, {UNIFIED: 924 * MIB}, temporary)
    two = model.projected_peak(facts, {UNIFIED: (231 + 63) * MIB}, temporary)
    assert one == {UNIFIED: 3484 * MIB}
    assert two == {UNIFIED: 2854 * MIB}


def test_cells_have_no_padding_and_round_to_their_own_block() -> None:
    assert cells().padding_share(MIXED) == 0
    assert cells().reserved(MIXED) == {CELLS: (8448 + 3 * 768) * 28 * KIB}
    blocks = replace(cells(), geometry=replace(CELL, block_tokens=512))
    assert blocks.reserved(QUESTIONS) == {CELLS: 3 * 1024 * 28 * KIB}


def test_an_empty_group_is_free() -> None:
    for model in (dense(), cells()):
        assert set(model.reserved(GroupShape()).values()) == {0}
        assert model.padding_share(GroupShape()) == 0


def test_cells_charge_temporary_memory_to_the_device() -> None:
    temporary = cells().transient(Operation("decode", QUESTIONS, QUESTIONS, 256))
    assert temporary.keys() == {GPU}
    facts = {
        GPU: PoolFacts(8192 * MIB, 5000 * MIB, 5000 * MIB),
        CELLS: PoolFacts(896 * MIB, 0, 10 * MIB, 10 * MIB),
    }
    peak = cells().projected_peak(facts, {CELLS: 63 * MIB}, temporary)
    assert peak == {GPU: 5000 * MIB + temporary[GPU] + 820 * MIB, CELLS: 63 * MIB}


def test_every_pool_is_priced_separately() -> None:
    model = LayoutMemoryModel(replace(DENSE, pool=GPU), TABLE)
    facts = {
        GPU: PoolFacts(2048 * MIB, 1536 * MIB, 1536 * MIB),
        HOST: PoolFacts(8192 * MIB, 500 * MIB, 500 * MIB),
    }
    temporary = model.transient(Operation("join", GroupShape(), QUESTIONS, 256))
    peak = model.projected_peak(facts, model.reserved(QUESTIONS), temporary)
    assert peak[HOST] == (500 + 820) * MIB <= facts[HOST].budget
    assert peak[GPU] > facts[GPU].budget


def test_live_cache_is_not_counted_twice() -> None:
    fact = PoolFacts(8192 * MIB, 1000 * MIB, 1500 * MIB, live_cache=300 * MIB)
    known = dense().projected_peak({UNIFIED: fact}, {UNIFIED: 400 * MIB}, {})
    unsure = dense().projected_peak(
        {UNIFIED: replace(fact, live_cache=0)}, {UNIFIED: 400 * MIB}, {}
    )
    assert known[UNIFIED] == (1600 + 820) * MIB
    assert unsure[UNIFIED] == (1900 + 820) * MIB


@pytest.mark.parametrize(
    ("budget", "margin"),
    [
        (0, 384 * MIB),
        (3840 * MIB, 384 * MIB),
        (3840 * MIB + 1, 385 * MIB),
        (8192 * MIB, 820 * MIB),
    ],
)
def test_safety_margin(budget: int, margin: int) -> None:
    assert safety_margin(budget) == margin


def test_the_temporary_pool_must_match_the_layout() -> None:
    for wrong in (None, CELLS):
        with pytest.raises(ValueError, match="device_pool"):
            LayoutMemoryModel(CELL, TABLE, device_pool=wrong)
    with pytest.raises(ValueError, match="dense"):
        LayoutMemoryModel(DENSE, TABLE, device_pool=GPU)


@given(
    baseline=st.integers(0, 40_000 * MIB),
    prompt=st.integers(1, 8000),
    reply=st.integers(1, 400),
)
def test_minimum_budget_is_the_smallest_that_fits(baseline: int, prompt: int, reply: int) -> None:
    model, row = dense(), RowShape(prompt, reply)
    alone = GroupShape((row,))
    needed = model.minimum_budget({UNIFIED: PoolFacts(0, baseline, baseline)}, row, 256)[UNIFIED]
    temporary = model.transient(Operation("join", GroupShape(), alone, 256))

    def fits(budget: int) -> bool:
        facts = {UNIFIED: PoolFacts(budget, baseline, baseline)}
        return model.projected_peak(facts, model.reserved(alone), temporary)[UNIFIED] <= budget

    assert needed % MIB == 0
    assert fits(needed)
    assert fits(needed + 7 * MIB)
    assert not fits(needed - MIB)


def test_minimum_budget_for_cells_and_for_unknown_shapes() -> None:
    facts = {GPU: PoolFacts(0, 1000 * MIB, 1000 * MIB), CELLS: PoolFacts(0, 0, 0)}
    needed = cells().minimum_budget(facts, QUESTION, 256)
    assert needed == {GPU: (1000 + 256 + 384) * MIB, CELLS: 21 * MIB}
    with pytest.raises(UncalibratedShape):
        cells().minimum_budget(facts, RowShape(100_000, 1), 256)


# Correction from observation


def reading(active: int, peak: int) -> BackendMemory:
    return BackendMemory({UNIFIED: active}, {}, {UNIFIED: peak}, {})


IDLE = {UNIFIED: PoolFacts(8192 * MIB, 1000 * MIB, 1000 * MIB)}
DECODE = Operation("decode", QUESTIONS, QUESTIONS, 256)


def test_a_low_estimate_is_raised_at_once() -> None:
    model = LayoutMemoryModel(DENSE, one_point("decode", 0))
    reserved = model.reserved(QUESTIONS)
    before, after = reading(1000 * MIB, 1000 * MIB), reading(1010 * MIB, 1500 * MIB)
    seen = model.observe(DECODE, IDLE, reserved, before, after)
    assert seen.corrected
    assert seen.predicted == (1000 + 63 + 256) * MIB
    assert seen.temporary == 490 * MIB
    assert seen.model.transient(DECODE)[UNIFIED] == 588 * MIB
    # The original is unchanged, and a repeat is now covered.
    assert model.transient(DECODE)[UNIFIED] == 256 * MIB
    again = seen.model.observe(DECODE, IDLE, reserved, before, after)
    assert not again.corrected
    assert again.predicted >= again.measured
    assert again.model is seen.model


def test_a_correction_holds_when_less_cache_is_reserved_later() -> None:
    model = LayoutMemoryModel(DENSE, one_point("decode", 0))
    after = reading(1010 * MIB, 3000 * MIB)
    seen = model.observe(DECODE, IDLE, {UNIFIED: 1000 * MIB}, reading(1000 * MIB, 0), after)
    assert seen.corrected
    base = 1010 * MIB
    assert base + seen.model.transient(DECODE)[UNIFIED] >= 3000 * MIB


def test_a_wrong_baseline_is_covered_too() -> None:
    model = LayoutMemoryModel(DENSE, one_point("decode", 0))
    after = reading(2000 * MIB, 2000 * MIB)
    seen = model.observe(DECODE, IDLE, {}, reading(1000 * MIB, 0), after)
    assert seen.corrected
    assert 1000 * MIB + seen.model.transient(DECODE)[UNIFIED] >= 2000 * MIB


def test_an_overestimate_is_recorded_without_lowering_the_price() -> None:
    model = LayoutMemoryModel(DENSE, one_point("decode", 1000 * MIB))
    before, after = reading(1000 * MIB, 0), reading(1000 * MIB, 1100 * MIB)
    seen = model.observe(DECODE, IDLE, {UNIFIED: 63 * MIB}, before, after)
    assert not seen.corrected
    assert seen.overestimate == (63 + 1200 - 100) * MIB
    assert seen.model.transient(DECODE) == model.transient(DECODE)
    point = seen.model.calibration.find(DECODE)
    assert (point.peak, point.observed) == (1000 * MIB, 100 * MIB)


def test_a_correction_leaves_other_kinds_and_smaller_shapes_alone() -> None:
    model = dense()
    after = reading(1000 * MIB, 5000 * MIB)
    seen = model.observe(DECODE, IDLE, model.reserved(QUESTIONS), reading(1000 * MIB, 0), after)
    small = GroupShape((QUESTION,))
    big = GroupShape((REVIEW,) * 4)
    assert seen.model.transient(DECODE)[UNIFIED] == 4800 * MIB
    assert seen.model.transient(Operation("decode", big, big, 256))[UNIFIED] == 4800 * MIB
    for op in (Operation("decode", small, small, 256), Operation("prefill", big, big, 256)):
        assert seen.model.transient(op) == model.transient(op)


def test_reusable_buffers_do_not_hide_a_low_estimate() -> None:
    """Spare buffers raise the prediction, but they can be gone at the next operation."""
    model = LayoutMemoryModel(DENSE, one_point("decode", 0))
    active, spare, temporary = 1000 * MIB, 1024 * MIB, 900 * MIB
    facts = {UNIFIED: PoolFacts(8192 * MIB, active, active + spare)}
    seen = model.observe(DECODE, facts, {}, reading(active, 0), reading(active, active + temporary))
    assert seen.measured < seen.predicted
    assert seen.corrected
    assert seen.model.transient(DECODE)[UNIFIED] >= temporary
