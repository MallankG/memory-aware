"""Reservations, measurement and pools."""

import pytest
from engine import simple_policy
from engine.harness import Harness

from engine_app.backends.fake.backend import FAKE_MODEL, FakeConfig
from engine_app.contracts.enums import PressureLevel, ReasonCode, WorkerState
from engine_app.contracts.errors import AllocationFailed, BackendError, ErrorCode
from engine_app.contracts.memory import MIB, UNIFIED, GroupShape, MemoryModel, RowShape
from engine_app.contracts.messages import Finished
from engine_app.contracts.policy import Plan, Snapshot
from engine_app.contracts.requests import Limits


async def test_mem_03_reserves_before_and_releases_after_device_work() -> None:
    h = Harness()
    h.submit("a", output=2)
    await h.until_idle()
    calls = [call for call in h.log if call != "release_unused"]
    assert calls == [
        "reserve 1",
        "create 1",
        "add 1",
        "step 1 256",
        "step 1 256",
        "destroy 1",
        "release 1",
    ]


async def test_mem_03_the_reservation_follows_the_rows_of_a_group() -> None:
    h = Harness()
    h.submit("a", prompt=500, output=100)
    h.submit("b", prompt=500, output=12)
    await h.ticks(1)
    both = GroupShape((RowShape(500, 100), RowShape(500, 12)))
    assert h.ledger.reserved() == h.model.reserved(both)
    h.engine.cancel("a")
    await h.ticks(1)
    assert h.ledger.reserved() == h.model.reserved(GroupShape((RowShape(500, 12),)))


async def test_mem_04_a_spike_raises_the_estimate_for_the_next_plan() -> None:
    h = Harness()
    h.backend.faults.spike_on_step[2] = 700 * MIB
    h.submit("a", output=3)
    await h.ticks(1)
    assert h.estimate == 256 * MIB
    await h.ticks(1)
    assert h.estimate == 700 * MIB
    operation, measured = h.seen[-1]
    assert operation.kind == "decode" and measured == {UNIFIED: 700 * MIB}


async def test_mem_04_operations_are_labelled_as_the_policy_prices_them() -> None:
    h = Harness()
    h.submit("a", prompt=600, output=20)
    await h.ticks(4)
    h.submit("b", prompt=500, output=20)
    await h.ticks(1)
    h.engine.cancel("a")
    await h.ticks(1)
    kinds = [operation.kind for operation, _ in h.seen]
    assert kinds == ["prefill"] * 3 + ["decode", "join", "prefill", "remove", "prefill"]
    join = h.seen[4][0]
    assert (len(join.before.rows), len(join.after.rows), join.chunk_tokens) == (1, 2, 256)


async def test_reusable_buffers_are_released_only_when_they_do_not_fit() -> None:
    roomy = Harness()
    tight = Harness(budget={UNIFIED: 2048 * MIB})
    for h in (roomy, tight):
        for index in range(6):
            h.submit(f"r{index}", prompt=8000, output=192)
        await h.until_idle()
        assert set(h.worker_states()) == {WorkerState.LOADING, WorkerState.READY}
    assert "release_unused" not in roomy.log
    assert "release_unused" in tight.log


async def test_process_memory_beyond_the_backend_counts_as_in_use() -> None:
    h = Harness(loaded=False)
    h.platform.process_bytes = 1500 * MIB
    h.engine.load(FAKE_MODEL)
    (pool,) = h.engine.report().pools
    assert pool.baseline == pool.in_use == 1500 * MIB


async def test_mem_02_a_separate_gpu_has_its_own_budget() -> None:
    config = FakeConfig(pool="gpu:0")
    h = Harness(config, budget={UNIFIED: 8192 * MIB, "gpu:0": 2048 * MIB})
    h.submit("huge", prompt=16_000, output=384)
    h.submit("fits", prompt=8_000, output=2)
    await h.until_idle()
    failure = h.failure("huge")
    assert failure.code is ErrorCode.BUDGET_EXCEEDED and "2,048 MiB" in failure.message
    assert isinstance(h.end("fits"), Finished)
    assert [pool.id for pool in h.engine.report().pools] == [UNIFIED, "gpu:0"]
    h.assert_baseline()


async def test_the_cells_layout_limits_by_cells() -> None:
    h = Harness(FakeConfig(layout="cells", cells=1000))
    h.submit("a", prompt=600, output=100)
    h.submit("b", prompt=600, output=100)
    await h.ticks(1)
    assert h.states()["b"] == "queued"
    cells = h.engine.report().pools[-1]
    assert cells.kind == "cells" and cells.baseline == 0
    assert cells.reserved == 700 * h.backend.config.bytes_per_token
    assert cells.in_use == 256 * h.backend.config.bytes_per_token
    await h.until_idle()
    assert isinstance(h.end("b"), Finished)
    h.assert_baseline()


async def test_rows_that_can_never_step_are_handled_as_a_failed_allocation() -> None:
    class Stuck:
        """Finds no step that fits once a row is running."""

        check_alone = staticmethod(simple_policy.check_alone)
        update_pressure = staticmethod(simple_policy.update_pressure)

        def decide(self, snapshot: Snapshot, limits: Limits, memory: MemoryModel) -> Plan:
            plan = simple_policy.decide(snapshot, limits, memory)
            if snapshot.groups and snapshot.pressure.level is not PressureLevel.CRITICAL:
                return Plan()
            return plan

    h = Harness(policy=Stuck())
    h.submit("a", output=50)
    await h.ticks(2)
    assert h.states() == {"a": "decode"}, "one reading is not enough"
    await h.ticks(3)
    assert h.failure("a").reason is ReasonCode.CANCELED_PRESSURE
    h.assert_baseline()


def test_every_pool_needs_a_budget() -> None:
    h = Harness(budget={"gpu:0": 1}, loaded=False)
    with pytest.raises(ValueError, match="budget"):
        h.engine.load(FAKE_MODEL)
    assert h.engine.state is WorkerState.FAILED and h.backend.closed


def test_a_model_that_does_not_fit_fails_the_load() -> None:
    h = Harness(budget={UNIFIED: 512 * MIB}, loaded=False)
    with pytest.raises(AllocationFailed):
        h.engine.load(FAKE_MODEL)
    assert h.worker_states() == [WorkerState.LOADING, WorkerState.FAILED]
    assert h.engine.tick() is None


async def test_the_report_shows_groups_reservations_and_wait_reasons() -> None:
    h = Harness(limits=Limits(max_active=2))
    h.submit("a", prompt=500, output=500)
    h.submit("b", prompt=600, output=100)
    h.submit("c", prompt=600, output=100)
    await h.ticks(1)
    report = h.engine.report()
    (group,) = report.groups
    assert group.request_ids == ("a", "b") and group.padding_percent == 12.5
    assert group.reserved == h.ledger.reserved()
    waiting = report.requests[2]
    assert waiting.reason is ReasonCode.WAIT_ROW_SLOT and waiting.group_id is None
    assert report.missing_sensors == ()


async def test_a_backend_that_cannot_close_does_not_hide_the_endings() -> None:
    h = Harness()

    def broken() -> None:
        raise BackendError("close")

    h.backend.close = broken  # type: ignore[method-assign]
    h.submit("a", output=50)
    await h.ticks(1)
    h.engine.close()
    h.engine.close()
    assert h.failure("a").reason is ReasonCode.CANCELED_SHUTDOWN
    assert h.ledger.rows == []
