"""Seeded overload on the fake backend with failures. Not the WP-05 trace, which comes later."""

import random

import pytest
from engine.harness import Harness

from engine_app.backends.fake.backend import FakeConfig, default_reply
from engine_app.contracts.backend import RowSpec
from engine_app.contracts.enums import PressureLevel, ReasonCode, ServiceClass
from engine_app.contracts.errors import AllocationFailed, BackendError
from engine_app.contracts.memory import MIB, UNIFIED
from engine_app.contracts.messages import Finished
from engine_app.contracts.requests import Limits

REQUESTS = 150


def _check_books(h: Harness) -> None:
    """The ledger matches the groups, and live cache stays inside it."""
    report = h.engine.report()
    expected: dict[str, int] = {}
    for group in report.groups:
        for pool, size in group.reserved.items():
            expected[pool] = expected.get(pool, 0) + size
    assert h.ledger.reserved() == expected
    assert {group.id for group in report.groups} == h.backend.groups == h.ledger.groups()
    memory = h.backend.peek()
    for pool, live in memory.live_cache.items():
        assert live <= expected.get(pool, 0)
    assert memory.active.get(UNIFIED, 0) <= h.budget[UNIFIED]


async def _overload(seed: int, config: FakeConfig) -> Harness:
    rng = random.Random(seed)
    h = Harness(
        config,
        budget={UNIFIED: 2600 * MIB},
        limits=Limits(queue_requests=20, queue_requests_per_client=20),
    )
    for step in rng.sample(range(30, 800), 6):
        h.backend.faults.fail_on_step[step] = rng.choice(
            [AllocationFailed("injected"), BackendError("injected")]
        )
    for step in rng.sample(range(1, 800), 10):
        h.backend.faults.spike_on_step[step] = rng.randrange(100, 400) * MIB
    shapes: dict[str, tuple[int, int]] = {}
    sent = 0
    ticks = 0
    while sent < REQUESTS or h.engine.report().requests:
        ticks += 1
        assert ticks < 50_000, "the engine is stuck"
        if sent < REQUESTS and rng.random() < 0.3:
            name = f"r{sent}"
            shapes[name] = (rng.choice([40, 300, 1500, 6000]), rng.randrange(1, 80))
            h.submit(name, *shapes[name], service=rng.choice(list(ServiceClass)))
            sent += 1
        if rng.random() < 0.02 and shapes:
            h.engine.cancel(rng.choice(list(shapes)))
        if rng.random() < 0.01:
            h.signal(rng.choice([PressureLevel.CONSTRAINED, PressureLevel.CRITICAL]))
        elif rng.random() < 0.2:
            h.signal(PressureLevel.NORMAL)
        await h.ticks(1)
        await h.pass_time(0.02)
        assert not h.engine.closed
        _check_books(h)
    for name, (prompt, output) in shapes.items():
        if isinstance(h.end(name), Finished):
            alone = bytes(default_reply(RowSpec(name, (97,) * prompt, output))).decode()
            assert h.text(name) == alone
    return h


@pytest.mark.parametrize("layout", ["dense", "cells"])
@pytest.mark.parametrize("seed", range(4))
async def test_mem_03_overload_with_failures_returns_to_baseline(seed: int, layout: str) -> None:
    config = FakeConfig() if layout == "dense" else FakeConfig(layout="cells", cells=16_384)
    h = await _overload(seed, config)
    h.assert_baseline()
    ends = [h.end(f"r{index}") for index in range(REQUESTS)]
    assert any(isinstance(end, Finished) for end in ends), "overload must not stop all work"
    # The scenario really did exercise the failure paths.
    reasons = {end.reason for end in ends if not isinstance(end, Finished)}
    assert ReasonCode.FAILED_DEVICE in reasons


async def test_the_same_overload_gives_the_same_events() -> None:
    first = await _overload(1, FakeConfig())
    second = await _overload(1, FakeConfig())
    assert first.events == second.events
    assert first.log == second.log
