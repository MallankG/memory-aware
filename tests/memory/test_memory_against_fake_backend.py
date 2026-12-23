"""Runs the documented WP-07 sequence and compares every step with its prediction."""

from dataclasses import dataclass, field
from random import Random

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from engine_app.backends.fake.backend import FAKE_MODEL, FakeBackend, FakeConfig
from engine_app.contracts.backend import RowSpec
from engine_app.contracts.errors import AllocationFailed
from engine_app.contracts.memory import (
    MIB,
    UNIFIED,
    GroupShape,
    Operation,
    OperationKind,
    Pool,
    RowShape,
)
from engine_app.memory import (
    LayoutMemoryModel,
    Observation,
    Reservation,
    ReservationLedger,
    memory_in_use,
    pool_facts,
    safety_margin,
    synthetic_table,
)

CHUNK = 256
MAX_ROWS, MAX_GROUPS, MAX_POSITIONS = 4, 3, 2048
BUDGET = 16 * 1024 * MIB
SPIKE = 2048 * MIB
CONFIGS = {
    "dense": FakeConfig(),
    "dense_gpu": FakeConfig(pool="gpu:0"),
    "cells": FakeConfig(layout="cells", pool="gpu:0"),
    "cells_unified": FakeConfig(layout="cells"),
}


@dataclass
class Row:
    handle: Reservation
    prompt_left: int


@dataclass
class Engine:
    config: FakeConfig
    backend: FakeBackend = field(init=False)
    rows: dict[str, Row] = field(default_factory=dict)
    steps: list[tuple[Operation, Observation]] = field(default_factory=list)
    admitted: int = 0

    def __post_init__(self) -> None:
        self.backend = FakeBackend(self.config)
        info = self.backend.load(FAKE_MODEL, {})
        pool = self.config.pool
        self.pools = [Pool(pool, "unified" if pool == UNIFIED else "device", 2 * BUDGET, BUDGET)]
        if info.cells_pool:
            self.pools.append(info.cells_pool)
        other_groups = (MAX_GROUPS - 1) * MAX_ROWS * MAX_POSITIONS * info.geometry.bytes_per_token
        table = synthetic_table(
            info.geometry,
            max_rows=MAX_ROWS,
            max_positions=MAX_POSITIONS,
            other_groups_bytes=other_groups,
        )
        device = pool if info.cells_pool else None
        self.model = LayoutMemoryModel(info.geometry, table, device)
        self.ledger = ReservationLedger(self.model)
        self.baseline = memory_in_use(self.backend.measure())

    def admit(self, group: int, prompt: int, reply: int) -> None:
        held = self.ledger.reservations(group)
        if len(held) >= MAX_ROWS:
            return
        self.admitted += 1
        request_id = f"r{self.admitted}"
        handle = self.ledger.reserve(group, request_id, RowShape(prompt, reply))
        if not held:
            self.backend.create_group(group)
        self.backend.add_row(group, RowSpec(request_id, (self.admitted,) * prompt, reply))
        self.rows[request_id] = Row(handle, prompt)

    def step(self, group: int) -> None:
        shape = self.ledger.shape(group)
        members = [row for row in self.rows.values() if row.handle.group_id == group]
        kind: OperationKind = "prefill" if any(row.prompt_left for row in members) else "decode"
        op = Operation(kind, shape, shape, CHUNK)
        before = self.backend.measure()
        facts = pool_facts(
            self.pools,
            baseline=self.baseline,
            in_use=memory_in_use(before),
            live_cache=before.live_cache,
            ledger=self.ledger,
            live_groups=self.ledger.group_ids,
        )
        reserved = self.ledger.reserved()
        peak = self.model.projected_peak(facts, reserved, self.model.transient(op))
        try:
            result = self.backend.step(group, CHUNK)
        except AllocationFailed:
            for row in members:
                self.ledger.begin_release(row.handle)
            self.backend.destroy_group(group)
            self.backend.synchronize()
            for row in members:
                self.confirm(row)
            return
        self.backend.synchronize()
        after = self.backend.measure()
        seen = self.model.observe(op, facts, reserved, before, after)
        self.model = seen.model
        self.steps.append((op, seen))

        pool, cache_pool = self.config.pool, self.model.geometry.pool
        assert seen.predicted == peak[pool] - safety_margin(BUDGET)
        assert after.live_cache[cache_pool] <= reserved[cache_pool]
        dense_cache = reserved[pool] if cache_pool == pool else 0
        assert after.active[pool] <= self.baseline[pool] + dense_cache

        finished = [self.rows[p.request_id] for p in result.rows if p.finish]
        for progress in result.rows:
            self.rows[progress.request_id].prompt_left -= progress.prompt_consumed
        for row in finished:
            self.ledger.begin_release(row.handle)
            self.confirm(row)
        self.close_if_empty(group)

    def cancel(self, request_id: str) -> None:
        row = self.rows[request_id]
        group = row.handle.group_id
        self.ledger.begin_release(row.handle)
        self.backend.remove_rows(group, [request_id])
        self.backend.synchronize()
        self.confirm(row)
        self.close_if_empty(group)

    def confirm(self, row: Row) -> None:
        assert self.ledger.finish_release(row.handle)
        del self.rows[row.handle.request_id]

    def close_if_empty(self, group: int) -> None:
        if not self.ledger.reservations(group) and group in self.backend._groups:
            self.backend.destroy_group(group)

    def run(self, random: Random, turns: int) -> None:
        for _ in range(turns):
            action = random.random()
            if action < 0.25:
                prompt = random.choice((1, 200, 255, 256, 257, 700, 1700))
                self.admit(random.randint(1, MAX_GROUPS), prompt, random.randint(1, 300))
            elif action < 0.32 and self.rows:
                self.cancel(random.choice(list(self.rows)))
            elif action < 0.4:
                self.backend.release_unused()
            elif self.ledger.group_ids:
                self.step(random.choice(list(self.ledger.group_ids)))
        while self.rows:
            self.cancel(next(iter(self.rows)))
        self.backend.release_unused()
        assert self.ledger.reserved() == {}
        assert memory_in_use(self.backend.measure()) == self.baseline


@pytest.mark.parametrize("name", CONFIGS)
@settings(max_examples=25, deadline=None)
@given(seed=st.integers(0, 2**32))
def test_measured_memory_never_exceeds_the_prediction(name: str, seed: int) -> None:
    random = Random(seed)
    engine = Engine(CONFIGS[name])
    for step in random.sample(range(1, 80), 3):
        engine.backend.faults.fail_on_step[step] = AllocationFailed("simulated")
    engine.run(random, 100)
    for _, seen in engine.steps:
        assert seen.measured <= seen.predicted
        assert not seen.corrected


@pytest.mark.parametrize("name", CONFIGS)
@settings(max_examples=25, deadline=None)
@given(seed=st.integers(0, 2**32))
def test_after_a_spike_similar_and_larger_operations_are_covered(name: str, seed: int) -> None:
    random = Random(seed)
    engine = Engine(CONFIGS[name])
    engine.backend.faults.spike_on_step = dict.fromkeys(range(1, 200, 3), SPIKE)
    engine.run(random, 100)
    corrected: list[Operation] = []
    for op, seen in engine.steps:
        if seen.corrected:
            assert not any(comparable(earlier, op) for earlier in corrected)
            corrected.append(op)
        else:
            assert seen.measured <= seen.predicted


def comparable(earlier: Operation, later: Operation) -> bool:
    """The same kind, at least as large."""

    def longest(shape: GroupShape) -> int:
        return max(row.positions for row in shape.rows)

    return (
        earlier.kind == later.kind
        and len(earlier.after.rows) <= len(later.after.rows)
        and longest(earlier.after) <= longest(later.after)
    )


@pytest.mark.parametrize("name", CONFIGS)
def test_a_repeated_spike_is_covered_the_second_time(name: str) -> None:
    engine = Engine(CONFIGS[name])
    engine.backend.faults.spike_on_step = {2: SPIKE, 3: SPIKE}
    engine.admit(1, 100, 50)
    for _ in range(3):
        engine.step(1)
    first, spiked, repeated = (seen for _, seen in engine.steps)
    assert not first.corrected
    assert spiked.corrected
    assert spiked.measured > spiked.predicted
    assert not repeated.corrected
    assert repeated.predicted >= repeated.measured > spiked.predicted
