"""SCL-1 with real child processes that run the fake worker."""

import asyncio
from collections.abc import AsyncIterator, Callable

import pytest
from gateway.routing.managed import Machine, ref
from gateway.routing.process_worker import ProcessWorker

from engine_app.contracts.enums import ReasonCode, WorkerState
from engine_app.contracts.errors import ErrorCode
from engine_app.contracts.messages import Delta, Failed, Finished, RequestEvent, Submit
from engine_app.contracts.requests import ChatMessage
from engine_app.gateway.fake import DEFAULT_KEYS, FakeRegistry
from engine_app.gateway.routing import RoutingClient
from engine_app.platforms.fake.clock import FakeClock
from engine_app.worker.registry import Share, WorkerRegistry, WorkerSpec

CLIENT = DEFAULT_KEYS["chat-key"]
PIECES = 150
WAIT_S = 60


class Service:
    def __init__(self, restarts: int = 0) -> None:
        budgets = {"unified": 1001, "gpu": 77}
        self.machine = Machine(budgets)
        self.workers: dict[str, ProcessWorker] = {}

        def create(spec: WorkerSpec, share: Callable[[], Share]) -> ProcessWorker:
            worker = ProcessWorker(spec, share, self.machine, restarts)
            self.workers[spec.alias] = worker
            return worker

        self.registry = WorkerRegistry(
            [WorkerSpec(ref("coder"), {"unified": 300}), WorkerSpec(ref("chat"))], budgets, create
        )
        self.machine.registry = self.registry
        self.requests = FakeRegistry(FakeClock())
        self.client = RoutingClient(self.registry, self.requests)
        self.order: list[str] = []
        """The model of every event, in the order in which they arrived."""

    async def ready(self, *aliases: str) -> None:
        async with asyncio.timeout(WAIT_S):
            for alias in aliases:
                await self.workers[alias].ready.wait()

    def ask(self, model: str, pieces: int = PIECES) -> "Asked":
        record = self.requests.open(CLIENT, None, model)
        return Asked(self, model, record.id, pieces)


class Asked:
    """One running request and everything it received."""

    def __init__(self, service: Service, model: str, request_id: str, pieces: int) -> None:
        self.id = request_id
        self.events: list[RequestEvent] = []
        self._pieces = pieces
        self._some_text = asyncio.Event()
        self._service = service
        self._model = model
        self.task = asyncio.create_task(self._read())

    async def _read(self) -> None:
        submit = Submit(
            request_id=self.id,
            client_id=CLIENT.client_id,
            service_class=CLIENT.service_class,
            messages=(ChatMessage("user", "hi"),),
            max_output_tokens=self._pieces,
        )
        async for event in self._service.client.submit(submit):
            self.events.append(event)
            self._service.order.append(self._model)
            self._service.machine.check()
            if len(self.events) >= 10:
                self._some_text.set()

    async def streaming(self) -> None:
        async with asyncio.timeout(WAIT_S):
            await self._some_text.wait()

    async def end(self) -> RequestEvent:
        async with asyncio.timeout(WAIT_S):
            await self.task
        return self.events[-1]

    def assert_complete(self) -> None:
        text = "".join(event.text for event in self.events if isinstance(event, Delta))
        assert text == "".join(f"{self.id}-{i} " for i in range(self._pieces))
        assert isinstance(self.events[-1], Finished)
        assert sum(isinstance(e, Finished | Failed) for e in self.events) == 1


@pytest.fixture
async def service() -> AsyncIterator[Service]:
    s = Service()
    await s.registry.start_all()
    try:
        await s.ready("coder", "chat")
        yield s
    finally:
        await s.registry.stop_all(5)
    assert s.machine.used == {}, "a process was left behind"


async def test_scl_01_two_models_answer_at_once_and_one_survives_the_other(
    service: Service,
) -> None:
    coder, chat = service.ask("coder"), service.ask("chat")
    await coder.streaming()
    await chat.streaming()
    assert not coder.task.done() and not chat.task.done(), "both are in the middle of a reply"
    assert set(service.machine.used) == {"coder", "chat"}

    service.workers["coder"].kill()
    lost = await coder.end()
    assert isinstance(lost, Failed) and lost.code is ErrorCode.DEVICE_UNAVAILABLE
    assert lost.reason is ReasonCode.FAILED_WORKER
    assert not chat.task.done(), "the other reply was still running when this one was lost"

    await chat.end()
    chat.assert_complete()
    switches = sum(a != b for a, b in zip(service.order, service.order[1:], strict=False))
    assert switches > 4, "the replies overlapped"

    refused = await service.ask("coder").end()
    assert isinstance(refused, Failed) and refused.code is ErrorCode.DEVICE_UNAVAILABLE
    again = service.ask("chat", 3)
    await again.end()
    again.assert_complete()
    report = await service.client.status()
    assert report.state is WorkerState.READY and "coder: " in report.state_reason


async def test_scl_01_a_restart_keeps_its_share_and_the_other_reply() -> None:
    s = Service(restarts=1)
    await s.registry.start_all()
    try:
        await s.ready("coder", "chat")
        coder, chat = s.ask("coder"), s.ask("chat", 400)
        await coder.streaming()
        await chat.streaming()
        s.workers["coder"].kill()
        assert isinstance(await coder.end(), Failed)
        await s.ready("coder")
        second = s.ask("coder", 5)
        await second.end()
        second.assert_complete()
        assert s.workers["coder"].starts == 2
        await chat.end()
        chat.assert_complete()
        assert s.machine.used == {a: s.registry.held(a) for a in ("coder", "chat")}
    finally:
        await s.registry.stop_all(5)
    assert s.machine.used == {}


async def test_scl_01_stopping_one_model_lets_both_replies_finish(service: Service) -> None:
    coder, chat = service.ask("coder"), service.ask("chat")
    await coder.streaming()
    await chat.streaming()
    stopping = asyncio.create_task(service.registry.stop("coder", 30))
    await asyncio.sleep(0)
    refused = await service.ask("coder").end()
    assert isinstance(refused, Failed) and refused.code is ErrorCode.DRAINING

    await coder.end()
    coder.assert_complete()
    await stopping
    assert service.workers["coder"].exit_codes == [0]
    assert service.registry.held("coder") == {}
    assert set(service.machine.used) <= {"chat"}
    await chat.end()
    chat.assert_complete()

    await service.registry.start("coder")
    await service.ready("coder")
    back = service.ask("coder", 3)
    await back.end()
    back.assert_complete()
