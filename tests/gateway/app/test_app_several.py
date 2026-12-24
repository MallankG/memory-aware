"""One gateway process with two real worker processes that run the fake backend."""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import replace
from functools import partial

import httpx
import psutil
import pytest
from worker.peer import CHILD, MODEL, PATIENCE_S, eventually, submit

from engine_app.contracts import messages as m
from engine_app.contracts.enums import ReasonCode, WorkerState
from engine_app.contracts.errors import ErrorCode
from engine_app.contracts.memory import MIB, UNIFIED, Bytes
from engine_app.contracts.requests import Settings
from engine_app.gateway.app.service import Service, StartFailed
from engine_app.gateway.app.supervisor import (
    SupervisedWorker,
    Supervision,
    WorkerFailed,
    worker_command,
)
from engine_app.gateway.fake import DEFAULT_KEYS, FakeAuthenticator, FakeRegistry
from engine_app.gateway.routing.workers import SharedModels, SharedWorkers
from engine_app.platforms.common.system_clock import SystemClock
from engine_app.platforms.fake.platform import FakePlatform
from engine_app.worker.registry import WorkerSpec

BUDGET = 18_000 * MIB
LONG = 20_000


class Two:
    """The service, with access to its parts."""

    def __init__(self, child: str | None = None, second: str = "fake") -> None:
        clock = SystemClock()
        self.keys = FakeAuthenticator()
        self.requests = FakeRegistry(clock)
        specs = [
            WorkerSpec(replace(MODEL, alias="big"), {UNIFIED: 2_000 * MIB}, 2),
            WorkerSpec(replace(MODEL, alias="small", backend=second), {UNIFIED: 1_000 * MIB}),
        ]
        self.service = Service(
            settings=Settings(model="big", port=0, shutdown_grace_s=5),
            model=SharedModels(specs, {UNIFIED: BUDGET}, {UNIFIED: 2 * BUDGET}),
            authenticator=self.keys,
            registry=self.requests,
            platform=FakePlatform(clock=clock),
            clock=clock,
            command=(worker_command()[0], CHILD, child) if child else worker_command("fake"),
            supervision=Supervision(first_backoff_s=0.05, load_attempts=2),
        )
        self.client = self.service.client
        assert isinstance(self.service.workers, SharedWorkers)
        self.shared = self.service.workers

    async def ready(self, *aliases: str) -> None:
        for alias in aliases:
            await self.worker(alias).wait_started()
            await eventually(partial(self._is_ready, alias))

    def _is_ready(self, alias: str) -> bool:
        return self.worker(alias).state is WorkerState.READY

    def worker(self, alias: str) -> SupervisedWorker:
        found = self.shared.registry.worker(alias)
        assert isinstance(found, SupervisedWorker)
        return found

    def ask(
        self, model: str, key: str = "chat-key", tokens: int = 8
    ) -> AsyncIterator[m.RequestEvent]:
        record = self.requests.open(DEFAULT_KEYS[key], None, model)
        message = submit(record.id, tokens).model_copy(update={"client_id": record.client_id})
        return self.client.submit(message)

    async def finishes(self, model: str) -> bool:
        return isinstance([event async for event in self.ask(model)][-1], m.Finished)


@asynccontextmanager
async def running(two: Two) -> AsyncIterator[httpx.AsyncClient]:
    task = asyncio.create_task(two.service.run())
    try:
        url = f"http://127.0.0.1:{two.service.port}"
        async with httpx.AsyncClient(base_url=url, trust_env=False) as http:
            await eventually(lambda: two.shared.registry.worker("small") is not None)
            yield http
    finally:
        two.service.stop()
        async with asyncio.timeout(PATIENCE_S):
            await task


async def last(events: AsyncIterator[m.RequestEvent]) -> m.RequestEvent:
    async with asyncio.timeout(PATIENCE_S):
        return [event async for event in events][-1]


async def test_scl_01_each_worker_has_its_share_and_place() -> None:
    two = Two()
    async with running(two) as http:
        await two.ready("big", "small")
        assert (await http.get("/readyz")).status_code == 200
        reports = {alias: await two.worker(alias).status() for alias in ("big", "small")}
        budgets = {alias: report.pools[0].budget // MIB for alias, report in reports.items()}
        assert budgets == {"big": 12_000, "small": 6_000}
        orders = {alias: two.worker(alias)._victim_order for alias in ("big", "small")}
        assert orders == {"big": 1, "small": 0}, "the least important model gives way first"
        report = await two.client.status()
        assert report.pools[0].budget == BUDGET and report.model == "big, small"
    assert not [w for w in two.shared._workers.values() if w.pid is not None]


async def test_sec_03_revoking_a_key_ends_its_work_in_every_worker() -> None:
    two = Two()
    async with running(two):
        await two.ready("big", "small")
        revoked = [two.ask(alias, tokens=LONG) for alias in ("big", "small")]
        for events in revoked:
            assert isinstance(await anext(events), m.Queued)
        del two.keys.keys["chat-key"]
        for events in revoked:
            final = await last(events)
            assert isinstance(final, m.Failed) and final.reason is ReasonCode.CANCELED_OPERATOR
        assert isinstance(await last(two.ask("small", "editor-key")), m.Finished)


async def test_a_model_that_cannot_load_does_not_stop_the_other() -> None:
    two = Two(second="missing")
    async with running(two) as http:
        with pytest.raises(WorkerFailed):
            await two.worker("small").wait_started()
        await two.ready("big")
        assert await two.finishes("big")
        failed = await last(two.ask("small"))
        assert isinstance(failed, m.Failed) and failed.code is ErrorCode.DEVICE_UNAVAILABLE
        assert (await http.get("/readyz")).status_code == 200
        big, small = (await two.client.status()).workers
        assert (big.state, small.state) == (WorkerState.READY, WorkerState.FAILED)
        assert small.state_reason and small.share == {}, "it holds no memory any more"


async def test_a_service_without_any_working_model_ends_and_names_both() -> None:
    two = Two(child="broken")
    async with asyncio.timeout(PATIENCE_S):
        with pytest.raises(StartFailed, match=r"big: .*small: "):
            await two.service.run()


async def test_a_new_share_is_used_after_a_restart(monkeypatch: pytest.MonkeyPatch) -> None:
    """The link stands in for the engine here. It only confirms."""
    two = Two()
    sizes: dict[str, list[Bytes]] = {"big": [], "small": []}
    async with running(two):
        for alias in sizes:
            await two.ready(alias)
            worker = two.worker(alias)

            async def confirm(command: m.Control, alias: str = alias) -> m.Reply:
                if isinstance(command, m.ApplyBudget):
                    sizes[alias].append(command.budgets)
                return m.Reply(call_id=command.call_id)

            monkeypatch.setattr(worker.link, "control", confirm)
        change = m.ApplyBudget(call_id="x", budgets={UNIFIED: 6_000 * MIB}, generation=1)
        reply = await two.client.control(change)
        assert reply.error is None and reply.generation == 2
        assert sizes == {
            "big": [{UNIFIED: 4_000 * MIB}],
            "small": [{UNIFIED: 2_000 * MIB}],
        }
        worker = two.worker("small")
        psutil.Process(worker.pid).kill()
        await eventually(lambda: worker.restarts == 1 and worker.state is WorkerState.READY)
        assert (await worker.status()).pools[0].budget == 2_000 * MIB
        assert two.shared.client.restarts == 1


async def test_a_model_that_waits_for_its_turn_can_be_stopped() -> None:
    """The first one loads for a minute, so the second must not have started a process."""
    two = Two(child="slow-to-load")
    async with running(two):
        big, small = two.worker("big"), two.worker("small")
        await eventually(lambda: big.pid is not None)
        await eventually(lambda: "Another model" in small.link.reason)
        assert (big.starts, small.starts) == (1, 0) and small.pid is None
        async with asyncio.timeout(PATIENCE_S):
            await two.shared.registry.stop("small", 0)
        assert small.ended and big.pid is not None


async def test_a_model_that_fails_to_load_gives_its_turn_to_the_next() -> None:
    two = Two(child="broken")
    async with asyncio.timeout(PATIENCE_S):
        with pytest.raises(StartFailed):
            await two.service.run()
    assert [worker.starts for worker in two.shared._workers.values()] == [1, 1]
