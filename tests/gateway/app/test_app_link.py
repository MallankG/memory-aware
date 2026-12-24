"""The worker client without a process. The test plays the worker."""

import asyncio
from collections.abc import AsyncGenerator

import pytest
from worker.peer import submit

from engine_app.contracts import messages as m
from engine_app.contracts.backend import ModelInfo
from engine_app.contracts.enums import FinishReason, ReasonCode, WorkerState
from engine_app.contracts.errors import ApiError, ErrorCode
from engine_app.contracts.memory import KIB, UNIFIED, CacheGeometry
from engine_app.contracts.requests import Usage
from engine_app.gateway.app.link import WorkerLink
from engine_app.platforms.fake.clock import FakeClock

READY = m.Ready(model=ModelInfo("fake", 1024, CacheGeometry("dense", KIB, 256, UNIFIED)))


class Setup:
    def __init__(self) -> None:
        self.sent: list[m.ToWorker] = []
        self.link = WorkerLink("fake", FakeClock(), "estimated", tokenization_jobs=2)
        self.link.attach(self.sent.append)
        self.link.receive(READY)
        self.link.receive(m.State(state=WorkerState.READY))

    async def open(
        self, request_id: str
    ) -> tuple[AsyncGenerator[m.RequestEvent], asyncio.Task[m.RequestEvent]]:
        """Start a request and wait for its first event in the background."""
        events = self.link.submit(submit(request_id))
        first = asyncio.ensure_future(anext(events))
        await asyncio.sleep(0)
        return events, first

    def submitted(self) -> list[str]:
        return [x.request_id for x in self.sent if isinstance(x, m.Submit)]

    def canceled(self) -> list[tuple[str, ReasonCode]]:
        return [(x.request_id, x.reason) for x in self.sent if isinstance(x, m.Cancel)]


def finished(request_id: str) -> m.Finished:
    return m.Finished(request_id=request_id, finish_reason=FinishReason.STOP, usage=Usage(1, 1))


async def test_api_05_only_two_prompts_are_tokenized_at_a_time() -> None:
    s = Setup()
    opened = [await s.open(f"r{number}") for number in range(4)]
    assert s.submitted() == ["r0", "r1"]
    s.link.receive(m.Reply(call_id="r0"))  # Tokenized, but the engine is still in a step.
    assert s.submitted() == ["r0", "r1", "r2"]
    s.link.receive(m.Failed(request_id="r1", code=ErrorCode.INVALID_REQUEST, message=""))
    assert s.submitted() == ["r0", "r1", "r2", "r3"]
    s.link.receive(m.Queued(request_id="r0", prompt_tokens=1))
    assert isinstance(await opened[0][1], m.Queued)
    s.link.detach()
    for number in (1, 2, 3):
        assert isinstance(await opened[number][1], m.Failed)


async def test_a_request_that_was_not_sent_yet_can_be_canceled() -> None:
    s = Setup()
    opened = [await s.open(f"r{number}") for number in range(3)]
    await s.link.cancel("r2", ReasonCode.CANCELED_OPERATOR)
    final = await opened[2][1]
    assert isinstance(final, m.Failed) and final.reason is ReasonCode.CANCELED_OPERATOR
    s.link.receive(finished("r0"))
    assert s.submitted() == ["r0", "r1"] and s.canceled() == []
    s.link.detach()
    await opened[1][1]


async def test_api_06_leaving_early_cancels_the_request() -> None:
    s = Setup()
    events, first = await s.open("r1")
    s.link.receive(m.Queued(request_id="r1", prompt_tokens=1))
    await first
    await events.aclose()
    assert s.canceled() == [("r1", ReasonCode.CANCELED_CLIENT)]
    assert s.link.clients() == set()
    s.link.receive(finished("r1"))  # Too late, and harmless.


async def test_a_finished_request_is_not_canceled_afterwards() -> None:
    s = Setup()
    events, first = await s.open("r1")
    s.link.receive(finished("r1"))
    assert isinstance(await first, m.Finished)
    await events.aclose()
    assert s.canceled() == []


async def test_nothing_follows_the_first_final_event() -> None:
    s = Setup()
    events, first = await s.open("r1")
    s.link.receive(finished("r1"))
    s.link.receive(m.Failed(request_id="r1", code=ErrorCode.ENGINE_ERROR, message=""))
    s.link.detach()
    assert [await first, *[event async for event in events]] == [finished("r1")]


async def test_a_repeated_id_does_not_disturb_the_first_request() -> None:
    s = Setup()
    _, first = await s.open("r1")
    with pytest.raises(ApiError) as error:
        await anext(s.link.submit(submit("r1")))
    assert error.value.code is ErrorCode.DUPLICATE_REQUEST_ID
    s.link.receive(finished("r1"))
    assert isinstance(await first, m.Finished)


async def test_requests_without_a_worker_say_why() -> None:
    link = WorkerLink("fake", FakeClock(), "estimated", 2)
    (event,) = [e async for e in link.submit(submit("r1"))]
    assert isinstance(event, m.Failed) and event.code is ErrorCode.LOADING
    assert (await link.status()).state is WorkerState.STARTING
    reply = await link.control(m.ApplyBudget(call_id="c", budgets={}, generation=1))
    assert reply.error is ErrorCode.INVALID_STATE


async def test_a_lost_worker_ends_open_controls_and_status_questions() -> None:
    s = Setup()
    control = asyncio.create_task(s.link.control(m.PauseGroup(call_id="c", group_id=1, version=1)))
    status = asyncio.create_task(s.link.status())
    await asyncio.sleep(0)
    s.link.detach()
    assert (await control).error is ErrorCode.INVALID_STATE
    assert (await status).model == "fake"
