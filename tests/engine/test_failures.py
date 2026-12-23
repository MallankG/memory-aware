"""Injected backend failures and plans that make no sense."""

import pytest
from engine import simple_policy
from engine.harness import Harness

from engine_app.contracts.enums import ReasonCode, ServiceClass, WorkerState
from engine_app.contracts.errors import (
    AllocationFailed,
    BackendError,
    CapacityExceeded,
    DeviceLost,
    ErrorCode,
)
from engine_app.contracts.memory import MIB, MemoryModel
from engine_app.contracts.messages import Finished
from engine_app.contracts.policy import Admission, Dispatch, Plan, Snapshot
from engine_app.contracts.requests import Limits
from engine_app.engine import EngineClosed


async def _two_groups() -> Harness:
    """Interactive work in group 1, two background rows in group 2. Group 1 runs next."""
    h = Harness()
    h.submit("i", output=30, service=ServiceClass.INTERACTIVE)
    h.submit("b1", output=30, service=ServiceClass.BACKGROUND)
    h.submit("b2", output=30, service=ServiceClass.BACKGROUND)
    await h.ticks(4)
    assert [group.request_ids for group in h.engine.report().groups] == [("i",), ("b1", "b2")]
    return h


def _finished(h: Harness, name: str) -> bool:
    return isinstance(h.end(name), Finished)


async def test_a_failed_allocation_loses_one_group_only() -> None:
    h = await _two_groups()
    h.backend.faults.fail_on_step[h.backend.steps + 2] = AllocationFailed("full")
    await h.ticks(2)
    for name in ("b1", "b2"):
        failure = h.failure(name)
        assert failure.code is ErrorCode.ENGINE_ERROR
        assert failure.reason is ReasonCode.FAILED_DEVICE
    assert not h.ended("i")
    await h.ticks(1)
    assert h.engine.state is WorkerState.CRITICAL
    await h.until_idle()
    # The lost group already gave memory back, so nobody else was canceled for it.
    assert _finished(h, "i")
    h.assert_baseline()


async def test_the_engine_recovers_and_admits_again_after_a_failed_allocation() -> None:
    h = Harness()
    h.backend.faults.fail_on_step[2] = AllocationFailed("full")
    h.submit("lost", output=9)
    await h.ticks(2)
    h.submit("refused")
    await h.ticks(1)
    assert WorkerState.CRITICAL in h.worker_states()
    assert h.failure("refused").code is ErrorCode.CRITICAL_PRESSURE
    await h.ticks(10)
    assert h.engine.state is WorkerState.READY
    h.submit("next")
    await h.until_idle()
    assert _finished(h, "next")
    h.assert_baseline()


async def test_mem_04_a_failed_allocation_raises_the_estimate() -> None:
    h = Harness()
    h.backend.faults.hard_limit = 1300 * MIB
    h.backend.faults.spike_on_step[1] = 900 * MIB
    h.submit("a")
    await h.ticks(1)
    assert h.failure("a").reason is ReasonCode.FAILED_DEVICE
    assert h.estimate >= 900 * MIB


async def test_another_backend_error_also_loses_one_group_without_pressure() -> None:
    h = await _two_groups()
    h.backend.faults.fail_on_step[h.backend.steps + 1] = BackendError("odd")
    await h.until_idle()
    assert [_finished(h, name) for name in ("i", "b1", "b2")] == [False, True, True]
    assert WorkerState.CRITICAL not in h.worker_states()
    h.assert_baseline()


@pytest.mark.parametrize("call", ["create", "add"])
async def test_a_failure_during_admission_releases_the_reservation(call: str) -> None:
    h = Harness()
    h.backend.faults_on[call] = AllocationFailed("full")
    h.submit("a")
    await h.ticks(1)
    assert h.failure("a").reason is ReasonCode.FAILED_DEVICE
    h.assert_baseline()


async def test_a_failed_join_loses_the_group_it_joined() -> None:
    h = Harness()
    h.submit("a", output=30)
    await h.ticks(2)
    h.submit("b", output=30)
    h.backend.faults_on["add"] = AllocationFailed("full")
    await h.ticks(1)
    assert h.failure("a").reason is ReasonCode.FAILED_DEVICE
    assert h.failure("b").reason is ReasonCode.FAILED_DEVICE
    h.assert_baseline()


@pytest.mark.parametrize("neighbour", [True, False])
async def test_a_refused_row_affects_only_itself(neighbour: bool) -> None:
    h = Harness()
    if neighbour:
        h.submit("a", output=30)
        await h.ticks(2)
    h.backend.faults_on["add"] = CapacityExceeded("rows")
    h.submit("b", output=30)
    await h.ticks(1)
    assert h.failure("b").reason is ReasonCode.FAILED_DEVICE
    await h.until_idle()
    if neighbour:
        assert _finished(h, "a")
    h.assert_baseline()


async def test_a_failure_while_canceling_loses_the_group_but_keeps_the_answer() -> None:
    h = Harness()
    h.submit("a", output=30)
    h.submit("b", output=30)
    await h.ticks(2)
    h.backend.faults_on["remove"] = AllocationFailed("full")
    h.engine.cancel("a")
    await h.ticks(1)
    assert h.failure("a").reason is ReasonCode.CANCELED_CLIENT
    assert h.failure("b").reason is ReasonCode.FAILED_DEVICE
    h.assert_baseline()


@pytest.mark.parametrize(
    ("error", "code", "reason"),
    [
        (DeviceLost("gone"), ErrorCode.DEVICE_UNAVAILABLE, ReasonCode.FAILED_DEVICE),
        (RuntimeError("bug"), ErrorCode.ENGINE_ERROR, ReasonCode.FAILED_WORKER),
    ],
)
async def test_a_lost_device_ends_every_request_and_stops(
    error: Exception, code: ErrorCode, reason: ReasonCode
) -> None:
    h = Harness(limits=Limits(max_active=1))
    h.submit("running", output=30)
    h.submit("waiting")
    await h.ticks(2)
    h.backend.faults.fail_on_step[h.backend.steps + 1] = error  # type: ignore[assignment]
    assert h.engine.tick() is None
    for name in ("running", "waiting"):
        assert (h.failure(name).code, h.failure(name).reason) == (code, reason)
    assert h.engine.state is WorkerState.FAILED
    assert h.engine.tick() is None
    assert h.backend.closed and h.ledger.rows == []
    with pytest.raises(EngineClosed):
        h.submit("late")


async def test_mem_03_a_device_lost_while_a_finished_row_is_removed_releases_it() -> None:
    h = Harness()
    h.submit("a", output=3)
    await h.ticks(1)
    h.backend.faults_on["destroy"] = DeviceLost("gone")
    await h.ticks(10)
    assert h.failure("a").code is ErrorCode.DEVICE_UNAVAILABLE
    assert h.engine.state is WorkerState.FAILED
    assert h.ledger.rows == []


async def test_a_group_that_cannot_be_cleaned_up_stops_the_engine() -> None:
    h = Harness()
    h.submit("a", output=30)
    await h.ticks(1)
    h.backend.faults.fail_on_step[2] = AllocationFailed("full")
    h.backend.faults_on["destroy"] = BackendError("stuck")
    await h.ticks(1)
    assert h.failure("a").reason is ReasonCode.FAILED_DEVICE
    assert h.engine.state is WorkerState.FAILED and h.ledger.rows == []


@pytest.mark.parametrize(
    "plan",
    [
        Plan(expired=("ghost",)),
        Plan(victims=("a",)),
        Plan(admissions=(Admission("ghost", 1, True),)),
        Plan(admissions=(Admission("a", 7, False),)),
        Plan(admissions=(Admission("a", 0, True),)),
        Plan(dispatch=Dispatch(9, 256)),
    ],
)
async def test_an_impossible_plan_stops_visibly(plan: Plan) -> None:
    class Broken:
        check_alone = staticmethod(simple_policy.check_alone)
        update_pressure = staticmethod(simple_policy.update_pressure)

        def decide(self, snapshot: Snapshot, limits: Limits, memory: MemoryModel) -> Plan:
            return plan

    h = Harness(policy=Broken())
    h.submit("a")
    assert h.engine.tick() is None
    assert h.failure("a").reason is ReasonCode.FAILED_WORKER
    assert h.engine.state is WorkerState.FAILED and h.ledger.rows == []
