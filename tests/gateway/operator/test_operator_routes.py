import asyncio
from collections.abc import AsyncIterator, Coroutine
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import httpx
import pytest

from engine_app.contracts.enums import (
    FinishReason,
    PressureLevel,
    ReasonCode,
    RequestState,
    ServiceClass,
    WorkerState,
)
from engine_app.contracts.errors import ErrorCode
from engine_app.contracts.gateway import RequestRecord
from engine_app.contracts.memory import MIB, UNIFIED
from engine_app.contracts.messages import (
    Admitted,
    Delta,
    Failed,
    Finished,
    Queued,
    RequestEvent,
    Submit,
)
from engine_app.contracts.requests import ChatMessage, ModelRef, Usage
from engine_app.contracts.status import GroupStatus, PoolStatus, RequestStatus, StatusReport
from engine_app.gateway.factory import create_app
from engine_app.gateway.fake import DEFAULT_KEYS, OPERATOR_KEY, FakeWorkerClient, fake_context
from engine_app.gateway.operator.reasons import EXPLANATIONS
from engine_app.gateway.operator.registry import Registry
from engine_app.platforms.fake.clock import FakeClock
from engine_app.worker.fake import Script

MODEL = ModelRef("coder", "fake", Path("x"), "0")
REPORT = StatusReport(
    state=WorkerState.READY,
    state_reason="",
    model="coder",
    generation=1,
    pressure=PressureLevel.NORMAL,
    pressure_source="native",
    missing_sensors=("process_memory",),
    pools=(PoolStatus(UNIFIED, "unified", 16 * MIB, 8 * MIB, MIB, None, 2 * MIB, None),),
    groups=(GroupStatus(1, ServiceClass.NORMAL, 0, False, ("r",), {UNIFIED: 2 * MIB}, 0.0),),
    requests=(
        RequestStatus(
            "r", "chat", ServiceClass.NORMAL, RequestState.DECODE, None, 1, 5, 2, 8, {UNIFIED: MIB}
        ),
    ),
)


class Clock(FakeClock):
    """Knows whether anybody sleeps. Some of a route runs in threads, which take real time."""

    def __init__(self) -> None:
        super().__init__()
        self.sleepers = 0
        self.in_use = asyncio.Event()

    async def sleep(self, seconds: float) -> None:
        self.sleepers += 1
        self.in_use.set()
        try:
            await super().sleep(seconds)
        finally:
            self.sleepers -= 1
            if not self.sleepers:
                self.in_use.clear()


class Worker(FakeWorkerClient):
    """The fake worker, with switches for a slow or broken one."""

    def __init__(self) -> None:
        super().__init__(MODEL, lambda _: Script(wait=ReasonCode.WAIT_MEMORY))
        self.report: StatusReport | None = None
        self.shown_state: WorkerState | None = None
        self.answers = asyncio.Event()
        self.answers.set()
        self.cancel_seen = asyncio.Event()
        self.error: Exception | None = None
        self.status_calls = 0
        self.canceled: list[tuple[str, ReasonCode]] = []

    @property
    def state(self) -> WorkerState:
        return self.shown_state or super().state

    async def _answer(self) -> None:
        await self.answers.wait()
        if self.error is not None:
            raise self.error

    async def status(self) -> StatusReport:
        self.status_calls += 1
        await self._answer()
        return self.report or await super().status()

    async def cancel(self, request_id: str, reason: ReasonCode) -> None:
        self.canceled.append((request_id, reason))
        self.cancel_seen.set()
        await self._answer()
        await super().cancel(request_id, reason)


@dataclass
class Service:
    clock: Clock
    worker: Worker
    registry: Registry
    http: httpx.AsyncClient
    chats: list[asyncio.Task[None]] = field(default_factory=list)

    async def call(self, method: str, path: str, key: str) -> httpx.Response:
        return await self.http.request(method, path, headers={"Authorization": f"Bearer {key}"})

    async def get(self, path: str, key: str = "editor-key") -> httpx.Response:
        return await self.call("GET", path, key)

    async def delete(self, path: str, key: str = "editor-key") -> httpx.Response:
        return await self.call("DELETE", path, key)

    async def status(self) -> dict[str, Any]:
        response = await self.get("/api/status", OPERATOR_KEY)
        assert response.status_code == 200
        body: dict[str, Any] = response.json()
        return body

    async def timed[T](self, call: Coroutine[Any, Any, T]) -> tuple[T, float]:
        """Run a call, moving time only while it sleeps. Returns the seconds it took."""
        start, task = self.clock.monotonic(), asyncio.create_task(call)
        while not task.done():
            assert self.clock.monotonic() - start < 60, "the call hangs"
            asleep = asyncio.create_task(self.clock.in_use.wait())
            await asyncio.wait({task, asleep}, timeout=30, return_when=asyncio.FIRST_COMPLETED)
            assert task.done() or asleep.done(), "the call waits for something else"
            asleep.cancel()
            if not task.done():
                await self.clock.advance(0.05)
        return task.result(), self.clock.monotonic() - start

    def open(self, public_id: str | None, key: str = "editor-key") -> RequestRecord:
        return self.registry.open(DEFAULT_KEYS[key], public_id, "coder")

    def submit(self, record: RequestRecord) -> None:
        """What the chat route does: pass every event to the registry."""

        async def follow() -> None:
            request = Submit(
                request_id=record.id,
                client_id=record.client_id,
                service_class=record.service_class,
                messages=(ChatMessage("user", "prompt-marker"),),
                max_output_tokens=8,
            )
            async for event in self.worker.submit(request):
                self.registry.record(record.id, event)

        self.chats.append(asyncio.create_task(follow()))

    async def chat(self, public_id: str | None, key: str = "editor-key") -> RequestRecord:
        """Start a request that waits in the queue."""
        record = self.open(public_id, key)
        self.submit(record)
        await self.clock.advance(0)
        return self.registry.find(DEFAULT_KEYS[OPERATOR_KEY], record.id)


@pytest.fixture
async def service() -> AsyncIterator[Service]:
    clock, worker = Clock(), Worker()
    registry = Registry(clock)
    context = replace(fake_context(clock, MODEL), worker=worker, registry=registry)
    transport = httpx.ASGITransport(app=create_app(context))
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:9000") as http:
        made = Service(clock, worker, registry, http)
        yield made
        for chat in made.chats:
            chat.cancel()
        await asyncio.gather(*made.chats, return_exceptions=True)


def test_ui_01_every_reason_code_has_an_explanation() -> None:
    assert set(EXPLANATIONS) == set(ReasonCode)
    for code, text in EXPLANATIONS.items():
        assert len(text) > 20 and text.endswith("."), code
        assert "_" not in text, code
    assert len(set(EXPLANATIONS.values())) == len(ReasonCode)


async def test_obs_01_a_known_delay_is_reported_exactly(service: Service) -> None:
    record = await service.chat("mine")
    await service.clock.advance(12.5)
    waiting = (await service.get("/api/requests/mine")).json()
    assert waiting["state"] == "queued" and waiting["reason"] == "wait_memory"
    assert waiting["reason_text"] == EXPLANATIONS[ReasonCode.WAIT_MEMORY]
    assert waiting["timings"] == {
        "queue_wait_s": 12.5,
        "prefill_s": None,
        "time_to_first_text_s": None,
        "total_s": 12.5,
    }
    service.worker.release(record.id)
    await service.clock.advance(0)
    await service.clock.advance(5)
    done = (await service.get("/api/requests/mine")).json()
    assert done["state"] == "completed" and done["completion_tokens"] == 4
    assert done["timings"] == {
        "queue_wait_s": 12.5,
        "prefill_s": 0.0,
        "time_to_first_text_s": 12.5,
        "total_s": 12.5,
    }


async def test_obs_01_each_phase_is_timed_apart(service: Service) -> None:
    rid = service.open("mine").id
    finished = Finished(request_id=rid, finish_reason=FinishReason.STOP, usage=Usage(9, 2))
    events: list[tuple[float, RequestEvent]] = [
        (0.25, Queued(request_id=rid, prompt_tokens=9)),
        (3.0, Admitted(request_id=rid, prompt_tokens=9, reason=ReasonCode.ADMITTED_JOIN)),
        (1.1, Delta(request_id=rid, text="a", completion_tokens=1)),
        (2.0, finished),
        (50.0, finished),
    ]
    for delay, event in events:
        await service.clock.advance(delay)
        service.registry.record(rid, event)
    body = (await service.get("/api/requests/mine")).json()
    assert body["timings"] == {
        "queue_wait_s": 3.0,
        "prefill_s": 1.1,
        "time_to_first_text_s": 4.35,
        "total_s": 6.35,
    }


async def test_obs_01_an_expired_request_reports_its_whole_wait(service: Service) -> None:
    rid = (await service.chat("mine")).id
    await service.clock.advance(30)
    expired = Failed(
        request_id=rid, code=ErrorCode.QUEUE_EXPIRED, message="", reason=ReasonCode.EXPIRED
    )
    service.registry.record(rid, expired)
    await service.clock.advance(5)
    body = (await service.get("/api/requests/mine")).json()
    assert body["state"] == "expired" and body["timings"]["queue_wait_s"] == 30


async def test_sec_02_lists_show_own_requests_and_the_operator_sees_all(service: Service) -> None:
    mine, other = await service.chat("same"), await service.chat("same", "chat-key")
    (own,) = (await service.get("/api/requests")).json()["requests"]
    assert (own["id"], own["client_id"]) == ("same", "editor")
    assert mine.id not in str(own) and other.id not in str(own)
    assert (await service.get("/api/requests", "review-key")).json() == {"requests": []}
    everything = (await service.get("/api/requests", OPERATOR_KEY)).json()["requests"]
    assert [r["id"] for r in everything] == [other.id, mine.id]  # Newest first.
    assert [r["public_id"] for r in everything] == ["same", "same"]


@pytest.mark.parametrize("method", ["GET", "DELETE"])
async def test_sec_02_a_foreign_request_looks_like_a_missing_one(
    service: Service, method: str
) -> None:
    foreign = await service.chat("theirs", "chat-key")
    service.worker.answers.clear()  # Any call to the worker would take time and show.
    seen = []
    for any_id in ("theirs", foreign.id, "missing"):
        response, seconds = await service.timed(
            service.call(method, f"/api/requests/{any_id}", "editor-key")
        )
        assert response.status_code == 404
        assert response.json()["error"]["code"] == "request_not_found"
        # Every response has a new ID. Apart from that, all three must be equal.
        own = response.headers["X-Request-ID"].encode()
        headers = [(name, value.replace(own, b"ID")) for name, value in response.headers.raw]
        seen.append((response.content.replace(own, b"ID"), headers, round(seconds, 3)))
    assert seen[0] == seen[1] == seen[2]
    assert service.worker.canceled == []
    assert not service.registry.find(DEFAULT_KEYS["chat-key"], "theirs").state.is_final


async def test_sec_02_routes_need_a_key_and_status_needs_the_operator(service: Service) -> None:
    for path in ("/api/requests", "/api/requests/x", "/api/status"):
        assert (await service.get(path, "wrong")).status_code == 401
    assert (await service.delete("/api/requests/x", "wrong")).status_code == 401
    assert (await service.get("/api/status")).status_code == 403
    assert service.worker.status_calls == 0


@pytest.mark.parametrize(
    ("key", "reason"),
    [
        ("editor-key", ReasonCode.CANCELED_CLIENT),
        (OPERATOR_KEY, ReasonCode.CANCELED_OPERATOR),
    ],
)
async def test_api_02_a_queued_request_is_canceled(
    service: Service, key: str, reason: ReasonCode
) -> None:
    record = await service.chat("mine")
    path = f"/api/requests/{record.id if key == OPERATOR_KEY else 'mine'}"
    assert (await service.delete(path, key)).status_code in (200, 202)
    await service.clock.advance(0)
    body = (await service.get(path, key)).json()
    assert (body["state"], body["reason"]) == ("canceled", reason.value)
    again = await service.delete(path, key)
    assert again.status_code == 200 and again.json()["state"] == "canceled"
    assert service.worker.canceled == [(record.id, reason)]


async def test_api_02_a_cancel_before_the_worker_knows_the_request_is_not_lost(
    service: Service,
) -> None:
    record = service.open("early")
    for _ in range(2):  # Asking twice does not start two attempts.
        response = await service.delete("/api/requests/early")
        assert response.status_code == 202 and response.json()["state"] == "validating"
    await service.clock.advance(1)
    assert len(service.worker.canceled) == 1
    service.submit(record)
    await service.clock.advance(1)
    body = (await service.get("/api/requests/early")).json()
    assert (body["state"], body["reason"]) == ("canceled", "canceled_client")
    assert len(service.worker.canceled) == 2


async def test_api_02_a_request_may_finish_while_it_is_canceled(service: Service) -> None:
    record = await service.chat("mine")
    service.worker.answers.clear()
    call = asyncio.create_task(service.delete("/api/requests/mine"))
    await service.worker.cancel_seen.wait()
    service.worker.release(record.id)
    await service.clock.advance(0)
    service.worker.answers.set()
    response = await call
    assert response.status_code == 200 and response.json()["state"] == "completed"


async def test_api_02_a_broken_worker_never_causes_a_500_and_the_cancel_is_repeated(
    service: Service, caplog: pytest.LogCaptureFixture
) -> None:
    await service.chat("mine")
    service.worker.error = ConnectionError("prompt-marker")
    assert (await service.delete("/api/requests/mine")).status_code == 202
    service.worker.error = None
    await service.clock.advance(1)
    assert (await service.get("/api/requests/mine")).json()["state"] == "canceled"
    assert "ConnectionError" in caplog.text and "prompt-marker" not in caplog.text


async def test_api_02_a_hanging_worker_does_not_hold_the_cancel(service: Service) -> None:
    await service.chat("mine")
    service.worker.answers.clear()
    response, seconds = await service.timed(service.delete("/api/requests/mine"))
    assert response.status_code == 202 and seconds < 1
    service.worker.answers.set()
    await service.clock.advance(5)
    assert (await service.get("/api/requests/mine")).json()["state"] == "canceled"


async def test_ui_01_status_has_the_report_fields_and_four_more(service: Service) -> None:
    service.worker.report = REPORT
    body = await service.status()
    added = {"report_age_s", "queue", "decisions", "reasons"}
    assert set(body) == set(StatusReport.__dataclass_fields__) | added
    assert body["report_age_s"] == 0
    assert body["groups"][0]["request_ids"] == ["r"]
    assert body["requests"][0]["projected"] == {"unified": MIB}
    assert body["reasons"] == {code.value: text for code, text in EXPLANATIONS.items()}


async def test_prs_05_a_missing_reading_is_null_and_never_zero(service: Service) -> None:
    service.worker.report = REPORT
    body = await service.status()
    assert body["missing_sensors"] == ["process_memory"]
    (pool,) = body["pools"]
    assert pool["in_use"] is None and pool["available"] is None
    assert pool["reserved"] == 2 * MIB


async def test_ui_01_status_shows_the_queue_and_last_decisions(service: Service) -> None:
    first = await service.chat("a", "review-key")
    await service.clock.advance(2)
    second = await service.chat("b")
    await service.clock.advance(3)
    body = await service.status()
    assert body["queue"] == {
        "waiting": 2,
        "waiting_prompt_tokens": 4,
        "waiting_by_class": {"interactive": 1, "normal": 0, "background": 1},
        "requests": [
            {
                "id": first.id,
                "client_id": "review",
                "service_class": "background",
                "reason": "wait_memory",
                "prompt_tokens": 2,
                "queue_wait_s": 5.0,
            },
            {
                "id": second.id,
                "client_id": "editor",
                "service_class": "interactive",
                "reason": "wait_memory",
                "prompt_tokens": 2,
                "queue_wait_s": 3.0,
            },
        ],
    }
    assert [(d["request_id"], d["age_s"]) for d in body["decisions"]] == [
        (second.id, 3.0),
        (first.id, 5.0),
    ]
    assert "prompt-marker" not in str(body)


async def test_obs_01_a_slow_worker_gives_the_last_report_with_its_age(service: Service) -> None:
    service.worker.report = REPORT
    await service.status()
    service.worker.answers.clear()
    await service.clock.advance(4)
    body, seconds = await service.timed(service.status())
    assert seconds < 1 and 4 <= body["report_age_s"] < 5
    assert body["groups"] and body["state"] == "ready"
    await service.timed(service.status())
    assert service.worker.status_calls == 2  # The open question was not asked again.

    service.worker.shown_state = WorkerState.CRITICAL
    body, _ = await service.timed(service.status())
    assert body["state"] == "critical" and body["state_reason"]

    service.worker.answers.set()
    await service.clock.advance(0)
    assert (await service.status())["report_age_s"] == 0


async def test_obs_01_a_busy_worker_that_answers_with_an_old_report_shows_its_age(
    service: Service,
) -> None:
    service.worker.report = REPORT
    service.worker.status_at = service.clock.monotonic()  # type: ignore[attr-defined]
    await service.clock.advance(4)
    assert (await service.status())["report_age_s"] == 4


async def test_obs_01_a_lost_question_is_asked_again(service: Service) -> None:
    service.worker.report = REPORT
    service.worker.answers.clear()
    await service.timed(service.status())
    service.worker.answers = asyncio.Event()  # The first call now waits forever.
    service.worker.answers.set()
    await service.clock.advance(20)
    body, _ = await service.timed(service.status())
    assert service.worker.status_calls == 2 and body["groups"]


@pytest.mark.parametrize("state", [WorkerState.STARTING, WorkerState.LOADING, WorkerState.FAILED])
@pytest.mark.parametrize("hangs", [True, False])
async def test_prs_04_status_without_a_model_is_quick_and_drops_old_readings(
    service: Service, state: WorkerState, hangs: bool
) -> None:
    service.worker.report = REPORT
    await service.status()
    await service.chat("mine")
    await service.clock.advance(1)
    service.worker.shown_state = state
    if hangs:
        service.worker.answers.clear()
    else:
        service.worker.error = ConnectionError()
    body, seconds = await service.timed(service.status())
    assert seconds < 1
    assert body["state"] == state.value and body["state_reason"]
    assert body["report_age_s"] is None and body["pressure"] == "unknown"
    assert body["pools"] == [] and body["groups"] == []
    assert body["missing_sensors"] == ["available_memory", "process_memory", "pressure"]
    assert body["queue"]["waiting"] == 1 and body["reasons"]


async def test_routes_also_work_with_the_fake_registry() -> None:
    context = fake_context(FakeClock(), MODEL)
    context.registry.open(DEFAULT_KEYS["editor-key"], "mine", "coder")
    transport = httpx.ASGITransport(app=create_app(context))
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:9000") as http:
        http.headers["Authorization"] = f"Bearer {OPERATOR_KEY}"
        assert (await http.get("/api/status")).json()["decisions"] == []
        assert len((await http.get("/api/requests")).json()["requests"]) == 1
