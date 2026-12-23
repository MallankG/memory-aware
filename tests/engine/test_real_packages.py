"""The engine with engine_app.policy and engine_app.memory instead of test doubles."""

import random

import pytest
from engine.real import RealHarness

from engine_app.backends.fake.backend import FakeConfig, default_reply
from engine_app.contracts.backend import RowSpec
from engine_app.contracts.enums import PressureLevel, ReasonCode, ServiceClass
from engine_app.contracts.errors import AllocationFailed, BackendError
from engine_app.contracts.memory import MIB, UNIFIED, GroupShape, Operation, Pool, RowShape
from engine_app.contracts.messages import Finished
from engine_app.contracts.requests import Limits
from engine_app.memory import memory_in_use, pool_facts

REQUESTS = 100


async def test_reusable_buffers_count_as_in_use_like_in_the_memory_package() -> None:
    h = RealHarness()
    h.platform.process_bytes = None
    h.submit("a", prompt=3000, output=2)
    h.submit("b", prompt=600, output=200, service=ServiceClass.BACKGROUND)
    while not h.ended("a"):
        await h.ticks(1)
    await h.ticks(1)
    measured = h.backend.peek()
    assert measured.pooled[UNIFIED] > 0
    (status,) = h.engine.report().pools
    assert status.in_use == memory_in_use(measured)[UNIFIED]
    assert h.engine._watch.facts(h.books.reserved()) == pool_facts(
        [Pool(UNIFIED, "unified", h.platform.total, h.budget[UNIFIED])],
        baseline=h.idle,
        in_use=memory_in_use(measured),
        live_cache=measured.live_cache,
        ledger=h.books,
        live_groups=h.backend.groups,
    )


async def test_work_that_waits_only_for_reusable_buffers_gets_them() -> None:
    """The second review needs 1,873 MiB, or 2,069 MiB beside the buffers of the first."""
    h = RealHarness(budget={UNIFIED: 2000 * MIB}, other_groups=0)
    h.submit("first", prompt=7000, output=100)
    await h.until_idle()
    assert h.backend.pooled() > 0 and "release_unused" not in h.log
    h.submit("second", prompt=7000, output=100)
    await h.ticks(1)
    assert h.states() == {"second": "prefill"}
    assert h.log.index("release_unused") < h.log.index("create 2")


async def test_reusable_buffers_are_kept_when_releasing_them_would_not_help() -> None:
    h = RealHarness(limits=Limits(max_active=2))
    h.submit("a", prompt=2000, output=3)
    h.submit("b", prompt=2000, output=90)
    for index in range(4):
        h.submit(f"later-{index}", prompt=2000, output=60)
    await h.until_idle()
    assert "release_unused" not in h.log


async def test_mem_04_a_spike_raises_the_price_the_policy_uses() -> None:
    h = RealHarness(other_groups=0)
    h.backend.faults.spike_on_step[2] = 900 * MIB
    h.submit("a", output=5)
    await h.ticks(3)
    shape = GroupShape((RowShape(10, 5),))
    price = h.model.transient(Operation("decode", shape, shape, 256))[UNIFIED]
    assert price >= 900 * MIB


@pytest.mark.parametrize("layout", ["dense", "cells"])
@pytest.mark.parametrize("seed", range(2))
async def test_mem_03_overload_with_failures_returns_to_baseline(seed: int, layout: str) -> None:
    rng = random.Random(seed)
    cells = layout == "cells"
    h = RealHarness(
        FakeConfig(layout="cells", cells=16_384) if cells else FakeConfig(),
        budget={UNIFIED: (3048 if cells else 2600) * MIB},
        limits=Limits(queue_requests=20, queue_requests_per_client=20),
    )
    for step in rng.sample(range(30, 600), 6):
        h.backend.faults.fail_on_step[step] = rng.choice(
            [AllocationFailed("injected"), BackendError("injected")]
        )
    for step in rng.sample(range(1, 600), 10):
        h.backend.faults.spike_on_step[step] = rng.randrange(100, 400) * MIB
    shapes: dict[str, tuple[int, int]] = {}
    ticks = 0
    while len(shapes) < REQUESTS or h.engine.report().requests:
        ticks += 1
        assert ticks < 30_000, "the engine is stuck"
        if len(shapes) < REQUESTS and rng.random() < 0.3:
            name = f"r{len(shapes)}"
            shapes[name] = (rng.choice([40, 300, 1500, 6000]), rng.randrange(1, 80))
            h.submit(name, *shapes[name], service=rng.choice(list(ServiceClass)))
        if rng.random() < 0.02 and shapes:
            h.engine.cancel(rng.choice(list(shapes)))
        if rng.random() < 0.005:
            h.signal(rng.choice([PressureLevel.CONSTRAINED, PressureLevel.CRITICAL]))
        elif rng.random() < 0.2:
            h.signal(PressureLevel.NORMAL)
        await h.ticks(1)
        await h.pass_time(0.02)
        assert not h.engine.closed
        h.assert_books_balance()
    h.assert_baseline()

    finished = 0
    reasons = set()
    for name, (prompt, output) in shapes.items():
        end = h.end(name)
        if isinstance(end, Finished):
            finished += 1
            alone = bytes(default_reply(RowSpec(name, (97,) * prompt, output))).decode()
            assert h.text(name) == alone
        else:
            reasons.add(end.reason)
    assert finished and ReasonCode.FAILED_DEVICE in reasons
