"""The supervisor and its worker client, with real child processes."""

import asyncio
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import asynccontextmanager
from pathlib import Path

import psutil
import pytest
from worker.peer import CHILD, MODEL, PATIENCE_S, eventually, submit

from engine_app.contracts import messages as m
from engine_app.contracts.enums import ReasonCode, WorkerState
from engine_app.contracts.errors import ErrorCode
from engine_app.contracts.memory import MIB, UNIFIED, Bytes
from engine_app.contracts.requests import Limits, ModelRef
from engine_app.gateway.app import supervisor as supervisor_module
from engine_app.gateway.app.link import WorkerLink
from engine_app.gateway.app.supervisor import (
    NUMBERS_PER_START,
    SupervisedWorker,
    Supervision,
    WorkerFailed,
    first_number,
    worker_command,
)
from engine_app.platforms.common.system_clock import SystemClock
from engine_app.platforms.fake.clock import FakeClock

LONG = 20_000
"""Reply tokens that take far longer than the test needs."""


def child(name: str) -> tuple[str, ...]:
    return (worker_command()[0], CHILD, name)


@asynccontextmanager
async def supervised(
    command: Sequence[str] | None = None,
    clock: SystemClock | FakeClock | None = None,
    model: ModelRef = MODEL,
    budget: Callable[[], Bytes | None] = lambda: None,
    victim_order: int = 0,
    applied: Callable[[Bytes], None] | None = None,
) -> AsyncIterator[tuple[WorkerLink, SupervisedWorker]]:
    clock = clock or SystemClock()
    link = WorkerLink(model.alias, clock, "estimated", tokenization_jobs=2)
    supervisor = SupervisedWorker(
        model=model,
        limits=Limits(),
        budget=budget,
        link=link,
        clock=clock,
        command=command or worker_command("fake"),
        timing=Supervision(first_backoff_s=0.05, load_attempts=3),
        victim_order=victim_order,
        applied=applied,
    )
    await supervisor.start()
    try:
        yield link, supervisor
    finally:
        supervisor.kill()
        await supervisor.stop(0)


async def collect(link: WorkerLink, request: m.Submit) -> list[m.RequestEvent]:
    return [event async for event in link.submit(request)]


async def stick(link: WorkerLink) -> asyncio.Task[list[m.RequestEvent]]:
    """Start a request on the "stuck" worker and wait until its engine hangs in the step."""
    events: list[m.RequestEvent] = []

    async def follow() -> list[m.RequestEvent]:
        async for event in link.submit(submit("r1")):
            events.append(event)
        return events

    task = asyncio.create_task(follow())
    await eventually(lambda: any(isinstance(event, m.Admitted) for event in events))
    return task


async def finishes(link: WorkerLink, request_id: str) -> None:
    async with asyncio.timeout(PATIENCE_S):
        assert isinstance((await collect(link, submit(request_id)))[-1], m.Finished)


def is_final(event: m.RequestEvent) -> bool:
    return isinstance(event, m.Finished | m.Failed)


async def test_prs_04_a_killed_worker_fails_its_requests_and_then_recovers() -> None:
    async with supervised() as (link, supervisor):
        await supervisor.wait_started()
        await finishes(link, "before")
        streaming = asyncio.Event()

        async def follow(request_id: str) -> list[m.RequestEvent]:
            events = []
            async for event in link.submit(submit(request_id, tokens=LONG)):
                events.append(event)
                if isinstance(event, m.Delta):
                    streaming.set()
            return events

        requests = [asyncio.create_task(follow(f"r{number}")) for number in range(5)]
        async with asyncio.timeout(PATIENCE_S):
            await streaming.wait()
        first = supervisor.pid
        assert first is not None
        psutil.Process(first).kill()
        async with asyncio.timeout(PATIENCE_S):
            replies = await asyncio.gather(*requests)
        for events in replies:
            final = events[-1]
            assert [is_final(event) for event in events].count(True) == 1
            assert isinstance(final, m.Failed)
            assert final.reason is ReasonCode.FAILED_WORKER
            assert final.code is ErrorCode.DEVICE_UNAVAILABLE

        await eventually(lambda: link.state is WorkerState.READY)
        assert supervisor.pid not in (None, first)
        await finishes(link, "after")


async def test_prs_04_a_lost_device_leads_to_a_new_process() -> None:
    async with supervised(child("loses-device")) as (link, supervisor):
        await supervisor.wait_started()
        first = supervisor.pid
        async with asyncio.timeout(PATIENCE_S):
            final = (await collect(link, submit("r1", tokens=500)))[-1]
        assert isinstance(final, m.Failed) and final.code is ErrorCode.DEVICE_UNAVAILABLE
        await eventually(
            lambda: supervisor.pid not in (None, first) and link.state is WorkerState.READY
        )
        await finishes(link, "r2")


@pytest.mark.parametrize(
    ("name", "model", "message"),
    [
        ("real", ModelRef("coder", "real", Path("x"), "0"), "engine calibrate coder"),
        ("broken", MODEL, "could not be loaded"),
        ("other-version", MODEL, "protocol version 2 does not match 1"),
    ],
)
async def test_a_load_that_always_fails_is_not_repeated(
    name: str, model: ModelRef, message: str
) -> None:
    async with supervised(child(name), model=model) as (link, supervisor):
        async with asyncio.timeout(PATIENCE_S):
            with pytest.raises(WorkerFailed, match=message):
                await supervisor.wait_started()
        assert link.state is WorkerState.FAILED and message in link.reason
        assert supervisor.pid is None
        report = await link.status()
        assert report.state is WorkerState.FAILED and message in report.state_reason


@pytest.mark.parametrize("command", [child("crashing"), ("no-such-program",)])
async def test_a_worker_that_never_becomes_ready_is_given_up(command: Sequence[str]) -> None:
    async with supervised(command) as (link, supervisor):
        async with asyncio.timeout(PATIENCE_S):
            with pytest.raises(WorkerFailed, match="stops every time"):
                await supervisor.wait_started()
        (final,) = await collect(link, submit("r1"))
        assert isinstance(final, m.Failed) and final.code is ErrorCode.DEVICE_UNAVAILABLE


async def advance_until(clock: FakeClock, seconds: float, done: Callable[[], bool]) -> float:
    """Move the clock in steps and let the child's messages arrive in between."""
    start = clock.monotonic()

    async def step() -> None:
        await clock.advance(seconds)
        await asyncio.sleep(0.005)

    async with asyncio.timeout(PATIENCE_S):
        while not done():
            await step()
    return clock.monotonic() - start


async def test_a_step_that_never_ends_is_noticed_although_heartbeats_continue() -> None:
    clock = FakeClock()
    async with supervised(child("stuck"), clock) as (link, supervisor):
        await supervisor.wait_started()
        request = await stick(link)
        # Heartbeats need real time, so pretend that every check has just seen one.
        passed = 0.0
        async with asyncio.timeout(PATIENCE_S):
            while not request.done():
                link.heard = True
                await clock.advance(1.0)
                passed += 1.0
                await asyncio.sleep(0)
        assert passed >= Supervision().engine_s
        final = request.result()[-1]
        assert isinstance(final, m.Failed) and final.reason is ReasonCode.FAILED_WORKER


async def test_a_silent_worker_is_replaced() -> None:
    clock = FakeClock()
    async with supervised(clock=clock) as (_, supervisor):
        await supervisor.wait_started()
        process = psutil.Process(supervisor.pid)
        # On Windows, the program in a virtual environment starts the real one as its child.
        for part in (process, *process.children(recursive=True)):
            part.suspend()
        passed = await advance_until(clock, 1.0, lambda: supervisor.pid != process.pid)
        assert passed >= Supervision().silence_s


async def test_loading_may_be_silent_but_not_forever() -> None:
    clock = FakeClock()
    async with supervised(child("slow-to-load"), clock) as (link, supervisor):
        await eventually(lambda: link.state is WorkerState.LOADING)
        first = supervisor.pid
        for _ in range(20):
            await clock.advance(10)
        assert supervisor.pid == first, "silence while loading is no reason to stop it"
        await advance_until(clock, 50, lambda: supervisor.pid != first)


async def test_a_late_status_answer_shows_the_last_values() -> None:
    clock = FakeClock()
    async with supervised(child("stuck"), clock) as (link, supervisor):
        assert supervisor.status_at is None
        await supervisor.wait_started()
        fresh = await link.status()
        measured_at = supervisor.status_at
        assert measured_at is not None and measured_at == clock.monotonic()
        assert fresh.model == "fake" and fresh.pools and "busy" not in fresh.state_reason
        request = await stick(link)
        late = asyncio.create_task(link.status())
        await advance_until(clock, 2.0, late.done)
        assert late.result().pools == fresh.pools
        assert "busy" in late.result().state_reason
        assert supervisor.status_at == measured_at
        assert clock.monotonic() - measured_at >= 2
        assert supervisor.pid is not None and not request.done()
        supervisor.kill()
        await request
        await eventually(lambda: supervisor.status_at is None)


async def test_stopping_lets_running_work_finish_and_refuses_new_work() -> None:
    async with supervised() as (link, supervisor):
        await supervisor.wait_started()
        events = link.submit(submit("active", tokens=300))
        assert isinstance(await anext(events), m.Queued)
        assert isinstance(await anext(events), m.Admitted)
        stopping = asyncio.create_task(supervisor.stop(30))
        await asyncio.sleep(0)
        assert link.state is WorkerState.DRAINING
        (refused,) = await collect(link, submit("late"))
        assert isinstance(refused, m.Failed) and refused.code is ErrorCode.DRAINING
        rest = [event async for event in events]
        assert isinstance(rest[-1], m.Finished)
        async with asyncio.timeout(PATIENCE_S):
            await stopping
        assert supervisor.pid is None


async def test_stopping_ends_work_that_takes_longer_than_the_grace_period() -> None:
    clock = FakeClock()
    async with supervised(child("stuck"), clock) as (link, supervisor):
        await supervisor.wait_started()
        request = await stick(link)
        stopping = asyncio.create_task(supervisor.stop(15))
        passed = await advance_until(clock, 1.0, stopping.done)
        assert passed >= 15
        final = (await request)[-1]
        assert isinstance(final, m.Failed) and final.code is ErrorCode.DRAINING


async def test_a_restart_asks_for_its_budget_again_after_it_was_counted() -> None:
    asked: list[int] = []

    def budget() -> Bytes:
        asked.append(supervisor.starts)
        return {UNIFIED: 4_096 * MIB // len(asked)}

    async with supervised(budget=budget) as (link, supervisor):
        await supervisor.wait_started()
        assert (await supervisor.status()).pools[0].budget == 4_096 * MIB
        assert (supervisor.starts, supervisor.restarts) == (1, 0)
        supervisor.kill()
        await eventually(lambda: supervisor.restarts == 1 and link.state is WorkerState.READY)
        assert (await supervisor.status()).pools[0].budget == 2_048 * MIB
        assert asked == [1, 2]


async def test_every_start_gets_its_own_numbers_and_the_place_of_the_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sent: list[m.Load] = []

    def record(message: m.ToWorker) -> bytes:
        if isinstance(message, m.Load):
            sent.append(message)
        return m.encode(message)

    monkeypatch.setattr(supervisor_module, "encode", record)
    async with supervised(victim_order=2) as (link, supervisor):
        await supervisor.wait_started()
        assert not supervisor.ended
        supervisor.kill()
        await eventually(lambda: supervisor.restarts == 1 and link.state is WorkerState.READY)
    assert supervisor.ended
    found = [(load.first_generation, load.first_group_id, load.victim_order) for load in sent]
    assert found == [(1, 1, 2), (1_000_001, 1_000_001, 2)]
    assert first_number(1000) + NUMBERS_PER_START - 1 == 10**9 and first_number(1001) == 1


async def test_only_an_accepted_budget_is_remembered() -> None:
    accepted: list[Bytes] = []
    async with supervised(applied=accepted.append) as (link, supervisor):
        answers = [m.Reply(call_id="x", error=ErrorCode.UNSAFE_BUDGET), m.Reply(call_id="x")]

        async def control(command: m.Control) -> m.Reply:
            return answers.pop(0)

        link.control = control  # type: ignore[method-assign]
        for size in (1, 2):
            await supervisor.control(
                m.ApplyBudget(call_id="x", budgets={UNIFIED: size}, generation=1)
            )
        answers.append(m.Reply(call_id="x"))
        await supervisor.control(m.PreviewBudget(call_id="x", budgets={UNIFIED: 3}, generation=1))
    assert accepted == [{UNIFIED: 2}]


async def test_the_alias_stays_listed_while_loading_restarting_and_stopped() -> None:
    async with supervised() as (link, supervisor):
        assert supervisor.models == ("fake",) and supervisor.state is WorkerState.STARTING
        await supervisor.wait_started()
        supervisor.kill()
        await eventually(lambda: link.state is not WorkerState.READY)
        assert supervisor.models == ("fake",)
        await supervisor.stop(0)
        assert supervisor.models == ("fake",)


async def test_stopping_raises_while_the_process_may_still_exist(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = FakeClock()
    async with supervised(child("stuck"), clock) as (link, supervisor):
        await supervisor.wait_started()
        request = await stick(link)
        with monkeypatch.context() as patch:
            patch.setattr(supervisor, "kill", lambda: None)
            stopping = asyncio.create_task(supervisor.stop(1))
            await advance_until(clock, 1.0, stopping.done)
            with pytest.raises(WorkerFailed, match="could not be stopped"):
                await stopping
            assert supervisor.pid is not None and supervisor.starts == 1
        again = asyncio.create_task(supervisor.stop(1))
        await advance_until(clock, 1.0, again.done)
        await again
        assert supervisor.pid is None
        await request
