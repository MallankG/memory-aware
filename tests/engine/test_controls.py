"""Live controls: budgets, the class of a waiting request, and paused groups."""

from dataclasses import dataclass, replace

import pytest
from engine.real import RealHarness
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from engine_app.backends.fake.backend import FakeConfig, default_reply
from engine_app.contracts.backend import ModelInfo, RowSpec
from engine_app.contracts.enums import PressureLevel, ReasonCode, ServiceClass, WorkerState
from engine_app.contracts.errors import AllocationFailed, BackendError, DeviceLost, ErrorCode
from engine_app.contracts.memory import MIB, UNIFIED, PoolId
from engine_app.contracts.messages import (
    ApplyBudget,
    Control,
    Finished,
    PauseGroup,
    PreviewBudget,
    Reply,
    ResumeGroup,
    SetClass,
)
from engine_app.contracts.requests import Limits
from engine_app.contracts.status import GroupStatus, RequestStatus, StatusReport
from engine_app.engine import LearningModel, Ledger
from engine_app.memory import LayoutMemoryModel, ReservationLedger, synthetic_table

INT, NORMAL, BACK = ServiceClass.INTERACTIVE, ServiceClass.NORMAL, ServiceClass.BACKGROUND
GPU = "gpu:0"
CELLS = f"cells:{GPU}"


@dataclass
class ControlHarness(RealHarness):
    """The real packages, with cells also on a separate GPU, and an answer to every control."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.replies: list[Reply] = []
        self.sent = 0

    def _memory(self, info: ModelInfo) -> tuple[LearningModel, Ledger]:
        geometry = info.geometry
        table = synthetic_table(
            geometry, max_rows=8, max_positions=8192, other_groups_bytes=self.other_groups
        )
        device = self.backend.config.pool if geometry.layout == "cells" else None
        model = LayoutMemoryModel(geometry, table, device)
        self.books = ReservationLedger(model)
        return model, self.books

    def _call_id(self) -> str:
        self.sent += 1
        return str(self.sent)

    def post(self, command: Control) -> None:
        self.engine.control(command, self.replies.append)

    async def ask(self, command: Control) -> Reply:
        """The answer, after one tick. A tick also runs a step, if there is one."""
        self.post(command)
        await self.ticks(1)
        assert self.replies[-1].call_id == command.call_id
        return self.replies[-1]

    def pause(self, group: int, version: int) -> PauseGroup:
        return PauseGroup(call_id=self._call_id(), group_id=group, version=version)

    def resume(self, group: int, version: int) -> ResumeGroup:
        return ResumeGroup(call_id=self._call_id(), group_id=group, version=version)

    def set_class(self, name: str, service: ServiceClass) -> SetClass:
        return SetClass(call_id=self._call_id(), request_id=name, service_class=service)

    def preview(self, generation: int = 1, **mib: int) -> PreviewBudget:
        return PreviewBudget(call_id=self._call_id(), budgets=_bytes(mib), generation=generation)

    def apply(self, generation: int = 1, **mib: int) -> ApplyBudget:
        return ApplyBudget(call_id=self._call_id(), budgets=_bytes(mib), generation=generation)

    def group(self) -> GroupStatus:
        (group,) = self.engine.report().groups
        return group

    def request(self, name: str) -> RequestStatus:
        (found,) = (r for r in self.engine.report().requests if r.id == name)
        return found

    def budgets(self) -> dict[PoolId, int]:
        return {p.id: p.budget // MIB for p in self.engine.report().pools if p.kind != "cells"}


def _bytes(mib: dict[str, int]) -> dict[PoolId, int]:
    names = {"gpu": GPU, "cells": CELLS}
    return {names.get(name, name): size * MIB for name, size in mib.items()}


def _settled(report: StatusReport) -> StatusReport:
    """Without the measured memory and the peak that is computed from it.

    A control measures again, which is not a change.
    """
    pools = (replace(p, in_use=None, projected_peak=None) for p in report.pools)
    return replace(report, pools=tuple(pools))


def _alone(prompt: int, output: int) -> str:
    return bytes(default_reply(RowSpec("x", (97,) * prompt, output))).decode()


def _separate_gpu(layout: str = "dense") -> ControlHarness:
    return ControlHarness(
        FakeConfig(layout="cells" if layout == "cells" else "dense", pool=GPU, cells=16_384),
        budget={UNIFIED: 4096 * MIB, GPU: 8192 * MIB},
    )


# Pause and resume


@pytest.mark.parametrize(("ticks", "state"), [(1, "prefill"), (5, "decode")])
async def test_ops_02_a_paused_group_waits_with_its_memory_and_repeats_nothing(
    ticks: int, state: str
) -> None:
    h = ControlHarness()
    h.submit("a", prompt=700, output=12)
    await h.ticks(ticks)
    group, reserved = h.group(), h.books.reserved()
    said = h.text("a")
    assert (await h.ask(h.pause(group.id, group.version))).error is None
    steps = h.backend.steps
    await h.ticks(50)
    assert h.backend.steps == steps and h.text("a") == said
    assert h.group().paused and h.books.reserved() == reserved
    assert h.states() == {"a": "paused"}
    # A paused engine must not be taken for one that ran out of memory.
    assert WorkerState.CRITICAL not in h.worker_states()

    h.post(h.resume(group.id, h.group().version))
    await h.until_idle()
    assert h.replies[-1].error is None
    assert h.text("a") == _alone(700, 12)
    h.assert_baseline()


async def test_ops_02_a_stale_version_changes_nothing() -> None:
    h = ControlHarness()
    h.submit("a", output=60)
    await h.ticks(2)
    seen = h.group()
    h.submit("b", output=60)
    await h.ticks(1)
    assert h.group().version > seen.version
    reply = await h.ask(h.pause(seen.id, seen.version))
    assert reply.error is ErrorCode.STALE_VERSION
    assert not h.group().paused
    now = h.group()
    assert (await h.ask(h.pause(now.id, now.version))).error is None
    assert (await h.ask(h.resume(now.id, now.version))).error is ErrorCode.STALE_VERSION
    assert h.group().paused


async def test_pausing_twice_or_an_unknown_group() -> None:
    h = ControlHarness()
    h.submit("a", output=60)
    await h.ticks(2)
    await h.ask(h.pause(1, h.group().version))
    version = h.group().version
    assert (await h.ask(h.pause(1, version))).error is None
    assert h.group().version == version
    assert (await h.ask(h.pause(7, 1))).error is ErrorCode.REQUEST_NOT_FOUND


async def test_only_the_paused_group_stops() -> None:
    h = ControlHarness()
    h.submit("review", prompt=2000, output=30, service=BACK)
    h.submit("chat", prompt=300, output=30, service=NORMAL)
    await h.ticks(3)
    review = next(g for g in h.engine.report().groups if g.service_class is BACK)
    await h.ask(h.pause(review.id, review.version))
    while not h.ended("chat"):
        await h.ticks(1)
    assert h.states() == {"review": "paused"}
    # The paused group is not joined, so new work of its class does not hang in it.
    h.submit("later", prompt=300, output=5, service=BACK)
    await h.ticks(3)
    assert h.request("later").reason is ReasonCode.WAIT_GROUP_SLOT
    h.post(h.resume(review.id, h.group().version))
    await h.until_idle()
    assert h.text("review") == _alone(2000, 30) and h.text("chat") == _alone(300, 30)


async def test_all_groups_paused_waits_instead_of_spinning() -> None:
    h = ControlHarness()
    h.submit("a", output=60)
    await h.ticks(2)
    await h.ask(h.pause(1, h.group().version))
    waits = []
    for _ in range(5):
        wait = h.engine.tick()
        assert wait is not None
        waits.append(wait)
        await h.pass_time(max(wait, 0.01))
    assert all(wait > 0 for wait in waits)


async def test_a_paused_request_can_be_the_victim() -> None:
    h = ControlHarness()
    h.submit("review", prompt=2000, output=60, service=BACK)
    h.submit("chat", output=200, service=NORMAL)
    await h.ticks(3)
    review = next(g for g in h.engine.report().groups if g.service_class is BACK)
    await h.ask(h.pause(review.id, review.version))
    h.signal(PressureLevel.CRITICAL)
    await h.ticks(1)
    assert h.failure("review").reason is ReasonCode.CANCELED_PRESSURE
    assert not h.ended("chat")
    h.signal(PressureLevel.NORMAL)
    await h.until_idle()
    h.assert_baseline()


async def test_drain_with_a_paused_group() -> None:
    """It may still be resumed. Otherwise it ends with the others when the time is up."""
    h = ControlHarness()
    h.submit("a", output=20)
    h.submit("b", output=20, service=BACK)
    await h.ticks(3)
    for group in h.engine.report().groups:
        await h.ask(h.pause(group.id, group.version))
    h.engine.drain(5.0)
    await h.ticks(1)
    first, second = h.engine.report().groups
    assert (await h.ask(h.pause(first.id, first.version))).error is ErrorCode.INVALID_STATE
    assert (await h.ask(h.resume(first.id, first.version))).error is None
    while not h.engine.closed:
        await h.ticks(1)
    assert isinstance(h.end(first.request_ids[0]), Finished)
    assert h.failure(second.request_ids[0]).reason is ReasonCode.CANCELED_SHUTDOWN
    assert h.books.reserved() == {}


# Class of a waiting request


async def _queued(h: ControlHarness, *names: tuple[str, ServiceClass]) -> None:
    """Requests that wait because the only row is taken."""
    h.submit("busy", output=100)
    await h.ticks(1)
    for name, service in names:
        h.submit(name, output=2, service=service)
    await h.ticks(1)


def _one_row() -> ControlHarness:
    return ControlHarness(limits=Limits(max_active=1, max_groups=1))


def _admission_order(h: ControlHarness) -> list[str]:
    return [e.request_id for e in h.events if e.type == "admitted"]


async def test_ops_02_a_raised_request_keeps_its_place_by_arrival() -> None:
    h = _one_row()
    await _queued(h, ("old", BACK), ("quick", INT), ("other", BACK))
    assert (await h.ask(h.set_class("old", INT))).error is None
    assert h.request("old").service_class is INT
    await h.until_idle()
    assert _admission_order(h) == ["busy", "old", "quick", "other"]


async def test_a_raised_request_does_not_expire_early() -> None:
    h = _one_row()
    await _queued(h, ("old", BACK))
    await h.ask(h.pause(1, h.group().version))
    await h.pass_time(100)  # More than an interactive request may wait.
    assert (await h.ask(h.set_class("old", INT))).error is None
    await h.pass_time(1600)
    await h.ticks(1)
    assert not h.ended("old")
    await h.pass_time(110)
    await h.ticks(1)
    assert h.failure("old").code is ErrorCode.QUEUE_EXPIRED


async def test_a_lowered_request_gets_the_longer_limit() -> None:
    h = _one_row()
    await _queued(h, ("quick", INT))
    await h.ask(h.pause(1, h.group().version))
    await h.pass_time(20)
    await h.ask(h.set_class("quick", BACK))
    await h.pass_time(1000)
    await h.ticks(1)
    assert not h.ended("quick")


async def test_a_request_past_its_limit_is_not_revived() -> None:
    h = _one_row()
    await _queued(h, ("quick", INT))
    await h.ask(h.pause(1, h.group().version))
    await h.pass_time(31)
    assert (await h.ask(h.set_class("quick", BACK))).error is ErrorCode.INVALID_STATE
    assert h.failure("quick").code is ErrorCode.QUEUE_EXPIRED


async def test_only_waiting_requests_change_class() -> None:
    h = ControlHarness()
    h.submit("a", output=60)
    await h.ticks(2)
    assert (await h.ask(h.set_class("a", BACK))).error is ErrorCode.INVALID_STATE
    assert h.request("a").service_class is NORMAL and h.group().service_class is NORMAL
    assert (await h.ask(h.set_class("ghost", BACK))).error is ErrorCode.REQUEST_NOT_FOUND


async def test_a_raised_request_may_use_the_interactive_reserve() -> None:
    h = ControlHarness(limits=Limits(max_active=2))
    h.submit("busy", output=100)
    h.submit("more", output=5)
    await h.ticks(2)
    assert h.request("more").reason is ReasonCode.WAIT_INTERACTIVE_RESERVE
    await h.ask(h.set_class("more", INT))
    assert h.request("more").group_id is not None


# Budget


async def test_ops_01_preview_changes_nothing_and_apply_takes_effect() -> None:
    h = ControlHarness()
    seen = await h.ask(h.preview(unified=4096))
    # Nothing runs, so this is the idle memory and the margin of the new budget.
    assert seen.error is None and seen.generation == 1
    assert seen.projected == {UNIFIED: h.engine.report().pools[0].baseline + 410 * MIB}
    assert h.budgets() == {UNIFIED: 8192} and h.engine.report().generation == 1
    done = await h.ask(h.apply(unified=4096))
    assert done.error is None and done.generation == 2
    assert h.budgets() == {UNIFIED: 4096} and h.engine.report().generation == 2


@pytest.mark.parametrize("kind", ["preview", "apply"])
async def test_ops_01_an_old_generation_is_refused(kind: str) -> None:
    h = ControlHarness()
    await h.ask(h.apply(unified=4096))
    command = h.preview(1, unified=5000) if kind == "preview" else h.apply(1, unified=5000)
    reply = await h.ask(command)
    assert reply.error is ErrorCode.STALE_VERSION and reply.generation == 2
    assert h.budgets() == {UNIFIED: 4096}


async def test_applying_the_same_budget_keeps_the_generation() -> None:
    h = ControlHarness()
    reply = await h.ask(h.apply(unified=8192))
    assert reply.error is None and reply.generation == 1


@pytest.mark.parametrize("paused", [False, True])
async def test_ops_01_an_unsafe_budget_leaves_running_work_untouched(paused: bool) -> None:
    h = ControlHarness()
    h.submit("a", prompt=7000, output=40)
    await h.ticks(3)
    if paused:
        await h.ask(h.pause(1, h.group().version))
    before = h.engine.report()
    h.post(h.apply(unified=1600))
    after: list[StatusReport] = []
    h.engine.request_status(after.append)
    await h.ticks(1)
    reply = h.replies[-1]
    assert reply.error is ErrorCode.UNSAFE_BUDGET and reply.blockers == ("a",)
    assert reply.projected[UNIFIED] > 1600 * MIB
    assert after == [before]
    if paused:
        await h.ask(h.resume(1, h.group().version))
    await h.until_idle()
    assert h.text("a") == _alone(7000, 40)


async def test_the_message_names_the_lowest_safe_budget() -> None:
    h = ControlHarness()
    h.submit("a", prompt=7000, output=400)
    await h.ticks(3)
    reply = await h.ask(h.preview(unified=1600))
    lowest = int(reply.message.split()[4].replace(",", ""))
    assert (await h.ask(h.apply(unified=lowest - 1))).error is ErrorCode.UNSAFE_BUDGET
    assert (await h.ask(h.apply(unified=lowest))).error is None
    # The reserved work can finish inside it, without a failed allocation.
    h.backend.faults.hard_limit = lowest * MIB
    await h.until_idle()
    assert h.text("a") == _alone(7000, 400)
    assert WorkerState.CRITICAL not in h.worker_states()


async def test_apply_checks_again_after_a_preview() -> None:
    h = ControlHarness()
    assert (await h.ask(h.preview(unified=2000))).error is None
    h.submit("a", prompt=7000, output=400)
    await h.ticks(2)
    assert (await h.ask(h.apply(unified=2000))).error is ErrorCode.UNSAFE_BUDGET
    assert h.budgets() == {UNIFIED: 8192}


async def test_reusable_buffers_do_not_make_a_budget_unsafe() -> None:
    h = ControlHarness(other_groups=0)
    h.submit("a", prompt=7000, output=5)
    await h.until_idle()
    spare = h.backend.pooled()
    assert spare > 0
    wanted = (h.idle[UNIFIED] + 384 * MIB) // MIB + 100
    assert (await h.ask(h.preview(unified=wanted))).error is None
    assert h.backend.pooled() == spare
    assert (await h.ask(h.apply(unified=wanted))).error is None
    assert h.backend.pooled() == 0
    assert WorkerState.CONSTRAINED not in h.worker_states()


async def test_a_model_that_does_not_fit_has_no_blockers() -> None:
    h = ControlHarness()
    h.submit("a", output=60)
    await h.ticks(2)
    reply = await h.ask(h.apply(unified=1200))
    assert reply.error is ErrorCode.UNSAFE_BUDGET and reply.blockers == ()
    assert "without running work" in reply.message


async def test_the_highest_budget_is_named() -> None:
    h = ControlHarness()
    reply = await h.ask(h.apply(unified=18_433))  # 75% of 24 GiB is 18,432 MiB.
    assert reply.error is ErrorCode.INVALID_REQUEST
    assert "at most 18,432 MiB" in reply.message
    assert (await h.ask(h.apply(typo=4096))).error is ErrorCode.INVALID_REQUEST
    assert (await h.ask(h.apply())).error is ErrorCode.INVALID_REQUEST
    assert h.budgets() == {UNIFIED: 8192} and h.engine.report().generation == 1


async def test_a_share_of_a_pool_may_be_below_the_lowest_budget_of_a_whole_pool() -> None:
    h = ControlHarness(FakeConfig(weights=200 * MIB))
    assert (await h.ask(h.apply(unified=900))).error is None
    assert h.budgets() == {UNIFIED: 900}
    reply = await h.ask(h.apply(2, unified=300))
    assert reply.error is ErrorCode.UNSAFE_BUDGET and h.budgets() == {UNIFIED: 900}


async def test_mem_05_waiting_requests_that_can_never_fit_end_at_once() -> None:
    h = _one_row()
    h.submit("busy", output=100)
    await h.ticks(1)
    h.submit("small", output=2)
    h.submit("large", prompt=8000, output=100)
    await h.ticks(1)
    seen = await h.ask(h.preview(unified=2100))
    assert seen.error is None and seen.message.endswith("never fit: 1.")
    assert h.states()["large"] == "queued"
    assert (await h.ask(h.apply(unified=2100))).error is None
    failure = h.failure("large")
    assert failure.code is ErrorCode.BUDGET_EXCEEDED
    assert failure.reason is ReasonCode.REJECT_BUDGET
    assert "The budget is 2,100 MiB." in failure.message
    await h.until_idle()
    assert isinstance(h.end("small"), Finished)


async def test_a_larger_budget_lets_waiting_work_start() -> None:
    h = ControlHarness(budget={UNIFIED: 2300 * MIB})
    h.submit("a", prompt=6000, output=300)
    await h.ticks(1)
    h.submit("b", prompt=6000, output=300, service=INT)
    await h.ticks(1)
    assert h.request("b").reason is ReasonCode.WAIT_MEMORY
    assert (await h.ask(h.apply(unified=8192))).error is None
    assert h.request("b").group_id is not None


@pytest.mark.parametrize("layout", ["dense", "cells"])
async def test_every_pool_is_checked_and_nothing_changes_in_part(layout: str) -> None:
    h = _separate_gpu(layout)
    h.submit("a", prompt=7000, output=400)
    await h.ticks(2)
    before = h.budgets()
    # The host has room to spare, but the GPU does not.
    reply = await h.ask(h.apply(unified=2048, gpu=1300))
    assert reply.error is ErrorCode.UNSAFE_BUDGET
    assert reply.message.startswith(f"{GPU} needs") and UNIFIED not in reply.message
    assert h.budgets() == before and h.engine.report().generation == 1
    assert (await h.ask(h.apply(unified=2048))).error is None
    assert h.budgets() == {UNIFIED: 2048, GPU: 8192}


async def test_the_cells_of_a_model_have_no_budget_to_change() -> None:
    h = _separate_gpu("cells")
    h.submit("a", prompt=7000, output=400)
    await h.ticks(2)
    reply = await h.ask(h.apply(cells=2048))
    assert reply.error is ErrorCode.INVALID_REQUEST
    assert CELLS not in reply.message
    reply = await h.ask(h.preview(gpu=7000))
    # Cells already belong to the baseline of the GPU, so the reservation is not added there.
    assert reply.projected[CELLS] == 7400 * 28 * 1024
    status = {p.id: p for p in h.engine.report().pools}
    assert reply.projected[GPU] < status[GPU].baseline + reply.projected[CELLS] + 2000 * MIB


# Endings


async def test_controls_after_the_end_are_answered_at_once() -> None:
    h = ControlHarness()
    h.engine.close()
    h.post(h.apply(unified=4096))
    h.post(h.set_class("a", BACK))
    h.post(h.pause(1, 1))
    assert [r.error for r in h.replies] == [ErrorCode.INVALID_STATE] * 3


async def test_a_lost_device_still_answers_everything_that_was_waiting() -> None:
    h = ControlHarness()
    h.submit("a", output=60)
    await h.ticks(2)
    h.backend.faults_on["destroy"] = DeviceLost("gone")
    h.engine.cancel("a")
    h.submit("b")
    h.post(h.apply(unified=4096))
    await h.ticks(1)
    assert h.engine.closed
    assert h.failure("a").code is ErrorCode.DEVICE_UNAVAILABLE
    assert h.failure("b").code is ErrorCode.DEVICE_UNAVAILABLE
    assert [r.error for r in h.replies] == [ErrorCode.INVALID_STATE]


async def test_a_control_that_loses_the_device_is_answered(monkeypatch: pytest.MonkeyPatch) -> None:
    h = ControlHarness()

    def lost() -> None:
        raise DeviceLost("gone")

    monkeypatch.setattr(h.backend, "synchronize", lost)
    await h.ask(h.apply(unified=4096))
    assert h.engine.closed
    assert [r.error for r in h.replies] == [ErrorCode.DEVICE_UNAVAILABLE]


# Anything at any time

SETUPS = {
    "dense": (FakeConfig(), {UNIFIED: 4096}),
    "cells": (FakeConfig(layout="cells", cells=16_384), {UNIFIED: 5000}),
    "gpu": (FakeConfig(pool=GPU), {UNIFIED: 2048, GPU: 4096}),
    "gpu cells": (FakeConfig(layout="cells", pool=GPU, cells=16_384), {UNIFIED: 2048, GPU: 5000}),
}
ACTIONS = st.one_of(
    st.tuples(
        st.just("submit"),
        st.sampled_from([20, 300, 1500, 6000]),
        st.integers(1, 120),
        st.sampled_from(ServiceClass),
    ),
    st.tuples(st.just("cancel"), st.integers(0, 30)),
    st.tuples(st.just("class"), st.integers(0, 30), st.sampled_from(ServiceClass)),
    st.tuples(st.sampled_from(["pause", "resume"]), st.integers(0, 5), st.integers(0, 4)),
    st.tuples(
        st.sampled_from(["preview", "apply"]),
        st.sampled_from([UNIFIED, "both"]),
        st.integers(1000, 7000),
        st.integers(0, 4),
    ),
    st.tuples(st.just("signal"), st.sampled_from(list(PressureLevel)[:3])),
    st.tuples(st.just("fault"), st.sampled_from([AllocationFailed, BackendError])),
    st.tuples(st.just("ticks"), st.integers(1, 4)),
)


@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    setup=st.sampled_from(sorted(SETUPS)),
    actions=st.lists(ACTIONS, min_size=5, max_size=60),
    drain=st.booleans(),
)
async def test_random_controls_never_break_a_promise(
    setup: str, actions: list[tuple[object, ...]], drain: bool
) -> None:
    config, start = SETUPS[setup]
    h = ControlHarness(config, budget={pool: size * MIB for pool, size in start.items()})
    faults = h.backend.faults
    shapes: dict[str, tuple[int, int]] = {}
    injected = False

    def in_force() -> dict[PoolId, int]:
        return {p.id: p.budget for p in h.engine.report().pools if p.kind != "cells"}

    def some(index: int) -> str:
        """One of the requests so far, whether it still runs or not. Usually a recent one."""
        return f"r{max(0, len(shapes) - 1 - index % 5)}"

    def checked(command: Control) -> None:
        """Send a control between two reports, all at the same step boundary."""
        reports: list[StatusReport] = []
        h.engine.request_status(reports.append)

        def reply(answer: Reply) -> None:
            h.replies.append(answer)
            # From now on the device fails if a step needs more than the new budget.
            faults.hard_limit = in_force()[config.pool]
            after = h.engine.report()
            if answer.error is not None or isinstance(command, PreviewBudget):
                assert _settled(reports[0]) == _settled(after)
            if isinstance(command, ApplyBudget):
                assert reports[0].groups == after.groups
                moved = reports[0].generation != after.generation
                assert moved == (_settled(reports[0]).pools != _settled(after).pools)
                for old, new in zip(reports[0].pools, after.pools, strict=True):
                    if new.budget < old.budget:  # Counted here again, with the lowest margin.
                        assert new.baseline + new.reserved + 384 * MIB <= new.budget

        h.engine.control(command, reply)

    async def tick() -> None:
        await h.ticks(1)
        await h.pass_time(0.02)
        assert not h.engine.closed
        h.budget = in_force()
        h.assert_books_balance()

    faults.hard_limit = in_force()[config.pool]
    for index, service in enumerate((BACK, INT, NORMAL, NORMAL)):
        shapes[f"r{index}"] = (1500, 60)
        h.submit(f"r{index}", 1500, 60, service)
    await tick()
    for action in actions:
        report = h.engine.report()
        match action:
            case ("submit", int(prompt), int(output), ServiceClass() as service):
                name = f"r{len(shapes)}"
                shapes[name] = (prompt, output)
                h.submit(name, prompt, output, service)
            case ("cancel", int(index)):
                h.engine.cancel(some(index))
            case ("class", int(index), ServiceClass() as service):
                checked(h.set_class(some(index), service))
            case ("pause" | "resume" as kind, int(index), int(age)):
                groups = report.groups
                target = groups[index % len(groups)] if groups else None
                make = h.pause if kind == "pause" else h.resume
                # An age of 3 or 4 makes the version stale.
                stale = max(0, age - 2)
                group, version = (target.id, target.version) if target else (index, 0)
                checked(make(group, version - stale))
            case ("preview" | "apply" as kind, str(which), int(mib), int(age)):
                change = {"unified": mib}
                if which == "both" and GPU in start:
                    change["gpu"] = mib
                order = h.preview if kind == "preview" else h.apply
                checked(order(report.generation - max(0, age - 3), **change))
            case ("signal", PressureLevel() as level):
                h.signal(level)
            case ("fault", type() as error):
                faults.fail_on_step[h.backend.steps + 2] = error("injected")
                injected = True
            case ("ticks", int(count)):
                for _ in range(count):
                    await tick()
    await tick()

    # Without an injected fault, no step ever needed more than the budget at that time.
    ends = [e for e in h.events if e.type == "failed"]
    if not injected:
        assert all(e.reason is not ReasonCode.FAILED_DEVICE for e in ends)
        # Nor was a pause or a smaller budget taken for a machine without memory.
        if ("signal", PressureLevel.CRITICAL) not in actions:
            assert all(e.reason is not ReasonCode.CANCELED_PRESSURE for e in ends)

    h.signal(PressureLevel.NORMAL)
    if drain:
        h.engine.drain(1.0)
        while not h.engine.closed:
            await h.ticks(1)
    else:
        for held in h.engine.report().groups:
            h.post(h.resume(held.id, held.version))
        for _ in range(20_000):
            if not h.engine.report().requests:
                break
            await tick()
        h.assert_baseline()
    assert h.books.reservations() == () and h.books.reserved() == {}
    assert len(h.replies) == h.sent
    for name, (prompt, output) in shapes.items():
        end = h.end(name)
        assert _alone(prompt, output).startswith(h.text(name))
        if isinstance(end, Finished):
            assert h.text(name) == _alone(prompt, output)
