"""Streaming, waiting, disconnects, slow readers and intake limits, step by step."""

import asyncio
import logging
from dataclasses import replace
from typing import Any

import pytest
from fastapi import FastAPI
from gateway.chat.chat_harness import MARKER, Call, body, events, steered, text_of

from engine_app.contracts.enums import ReasonCode, RequestState, WorkerState
from engine_app.contracts.errors import HTTP_STATUS, ApiError, ErrorCode
from engine_app.contracts.gateway import GatewayContext, Principal, RequestRecord
from engine_app.contracts.messages import Failed, Finished, RequestEvent, Submit
from engine_app.contracts.requests import IntakeLimits
from engine_app.gateway.chat.exchange import QUEUE_COMMENT_S, STALL_S
from engine_app.gateway.chat.intake import BODY_TIMEOUT_S
from engine_app.gateway.factory import create_app
from engine_app.gateway.fake import DEFAULT_KEYS, OPERATOR_KEY, FakeRegistry
from engine_app.platforms.fake.clock import FakeClock

EVENTS = {"X-Queue-Events": "1"}


class Service:
    def __init__(self, **limits: int) -> None:
        self.clock = FakeClock()
        self.worker, context = steered(self.clock)
        self.context: GatewayContext = replace(context, intake=IntakeLimits(**limits))
        self.app: FastAPI = create_app(self.context)

    async def start(self, headers: dict[str, str] | None = None, **extra: Any) -> tuple[Call, str]:
        count = len(self.worker.submitted) + 1
        call = Call(self.app, body(**extra), headers=headers)
        return call, (await self.worker.next_submit(count)).request_id

    def record(self, rid: str) -> RequestRecord:
        return self.context.registry.find(DEFAULT_KEYS[OPERATOR_KEY], rid)


def failure(rid: str, code: ErrorCode, reason: ReasonCode | None = None) -> Failed:
    return Failed(request_id=rid, code=code, message="Safe text.", reason=reason, param="p")


async def settle() -> None:
    for _ in range(20):
        await asyncio.sleep(0)


async def test_api_02_headers_wait_for_admission() -> None:
    service = Service()
    call, rid = await service.start(stream=True)
    service.worker.queued(rid, ReasonCode.WAIT_MEMORY)
    await settle()
    assert call.status is None and service.record(rid).state is RequestState.QUEUED
    service.worker.admitted(rid)
    await call.until(b"assistant")
    assert call.status == 200 and call.headers["x-request-id"] == rid
    assert call.headers["content-type"].startswith("text/event-stream")
    service.worker.delta(rid, "hi")
    service.worker.finished(rid)
    await call.done()
    assert call.complete and events(call.body)[-1] == "[DONE]" and b": queued" not in call.body
    assert service.record(rid).state is RequestState.COMPLETED


@pytest.mark.parametrize("stream", [False, True])
async def test_api_02_an_expired_request_gets_a_real_status(stream: bool) -> None:
    service = Service()
    call, rid = await service.start(stream=stream)
    service.worker.queued(rid, ReasonCode.WAIT_MEMORY)
    service.worker.failed(failure(rid, ErrorCode.QUEUE_EXPIRED, ReasonCode.EXPIRED))
    await call.done()
    assert call.status == 429 and call.error["code"] == "queue_expired"
    assert int(call.headers["retry-after"]) >= 1 and call.json()["retryable"] is True
    assert service.record(rid).state is RequestState.EXPIRED


async def test_api_02_queue_events_come_at_once_and_repeat() -> None:
    service = Service()
    call, rid = await service.start(EVENTS, stream=True)
    await settle()
    assert call.status == 200 and call.body == b""
    service.worker.queued(rid)
    service.worker.queued(rid, ReasonCode.WAIT_MEMORY)
    await call.until(b"wait_memory")
    assert call.body == b": queued\n\n: queued reason=wait_memory\n\n"
    await service.clock.advance(QUEUE_COMMENT_S)
    await settle()
    assert call.body.count(b": queued reason=wait_memory\n\n") == 2
    service.worker.admitted(rid)
    await call.until(b"assistant")
    await service.clock.advance(QUEUE_COMMENT_S * 3)
    assert call.body.count(b": queued") == 3
    service.worker.finished(rid)
    assert events((await call.done()).body)[-1] == "[DONE]"


async def test_api_02_with_queue_events_a_later_refusal_is_an_error_event() -> None:
    service = Service()
    call, rid = await service.start(EVENTS, stream=True)
    service.worker.queued(rid, ReasonCode.WAIT_MEMORY)
    service.worker.failed(failure(rid, ErrorCode.QUEUE_EXPIRED))
    await call.done()
    (frame,) = events(call.body)
    assert call.status == 200 and call.complete
    assert frame["error"]["code"] == "queue_expired" and frame["request_id"] == rid
    assert b"[DONE]" not in call.body


async def test_api_02_queue_events_do_nothing_for_a_complete_reply() -> None:
    service = Service()
    call, rid = await service.start(EVENTS)
    service.worker.queued(rid)
    service.worker.finished(rid)
    assert (await call.done()).json()["object"] == "chat.completion"


@pytest.mark.parametrize("code", list(ErrorCode))
async def test_api_03_every_code_before_and_after_streaming_starts(code: ErrorCode) -> None:
    service = Service()
    for stream in (False, True):
        call, rid = await service.start(stream=stream)
        service.worker.failed(failure(rid, code))
        await call.done()
        assert call.status == HTTP_STATUS[code]
        assert call.json() == {
            "error": call.error,
            "request_id": call.headers["x-request-id"],
            "retryable": HTTP_STATUS[code] in (429, 503),
        }
        assert call.error["code"] == code.value and call.error["param"] == "p"
        assert ("retry-after" in call.headers) == (call.status == 429)
        assert MARKER.encode() not in call.body
    call, rid = await service.start(stream=True)
    service.worker.admitted(rid)
    service.worker.delta(rid, "partial")
    service.worker.failed(failure(rid, code))
    await call.done()
    frames = events(call.body)
    assert call.status == 200 and call.complete and frames[-1]["error"]["code"] == code.value
    assert text_of(frames[:-1]) == "partial" and b"[DONE]" not in call.body
    assert not any(c["finish_reason"] for f in frames[:-1] for c in f["choices"])


@pytest.mark.parametrize(
    ("state", "code"),
    [
        (WorkerState.STARTING, "loading"),
        (WorkerState.LOADING, "loading"),
        (WorkerState.CRITICAL, "critical_pressure"),
        (WorkerState.DRAINING, "draining"),
        (WorkerState.FAILED, "device_unavailable"),
    ],
)
@pytest.mark.parametrize("models", [[], ["coder"]])
async def test_api_03_a_worker_that_is_not_ready_refuses_before_the_body(
    state: WorkerState, code: str, models: list[str]
) -> None:
    service = Service()
    service.worker.state, service.worker.models = state, models
    call = await Call(service.app, body()).done()
    assert call.status == 503 and call.error["code"] == code and call.body_reads == 0


async def test_api_03_the_state_is_checked_again_after_the_body() -> None:
    service = Service()
    call = Call(service.app, chunks=[])
    await call.until_reading_body()
    service.worker.state, service.worker.models = WorkerState.LOADING, []
    call.send_body(b"{}", more=False)
    assert (await call.done()).error["code"] == "loading"


async def test_api_03_constrained_still_accepts_and_unknown_models_do_not() -> None:
    service = Service()
    service.worker.state = WorkerState.CONSTRAINED
    call, rid = await service.start()
    service.worker.finished(rid)
    assert (await call.done()).status == 200
    call = await Call(service.app, body(model=MARKER)).done()
    assert call.status == 404 and call.error["code"] == "model_not_found"
    assert MARKER.encode() not in call.body


@pytest.mark.parametrize("stream", [False, True])
async def test_api_03_worker_faults_become_errors_without_their_text(
    stream: bool, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    service = Service()
    call, rid = await service.start(stream=stream)
    service.worker.vanish(rid)
    assert (await call.done()).status == 500
    assert service.record(rid).state.is_final
    service.worker.error = RuntimeError(MARKER)
    call = await Call(service.app, body(stream=stream)).done()
    assert call.status == 500 and call.error["code"] == "engine_error"
    service.worker.error = ApiError(ErrorCode.DRAINING, "Stopping.")
    call = await Call(service.app, body(stream=stream)).done()
    assert call.status == 503 and call.error["code"] == "draining"
    assert MARKER.encode() not in call.body and MARKER not in caplog.text
    assert all(r.state.is_final for r in service.context.registry.list(DEFAULT_KEYS[OPERATOR_KEY]))


async def test_api_04_split_characters_are_rebuilt_in_both_modes() -> None:
    pieces = ["a", "\ud83d", "\ude00b", "", "\udc00", "c\ud83d"]
    expected = "a😀b\ufffdc\ufffd"
    service = Service()
    for stream in (False, True):
        call, rid = await service.start(stream=stream)
        for piece in pieces:
            service.worker.delta(rid, piece)
        service.worker.finished(rid, 6)
        await call.done()
        if stream:
            assert text_of(events(call.body)) == expected
            for frame in events(call.body)[:-1]:
                text_of([frame]).encode("utf-8")
        else:
            assert call.json()["choices"][0]["message"]["content"] == expected
            assert call.json()["usage"]["completion_tokens"] == 6


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("phase", ["validating", "queued", "prefill", "decode"])
async def test_api_06_leaving_cancels_in_every_phase(stream: bool, phase: str) -> None:
    service = Service()
    call, rid = await service.start(stream=stream)
    if phase != "validating":
        service.worker.queued(rid, ReasonCode.WAIT_MEMORY)
    if phase in ("prefill", "decode"):
        service.worker.admitted(rid)
    if phase == "decode":
        service.worker.delta(rid, "x")
    await settle()
    assert service.record(rid).state.value == phase
    call.leave()
    await call.done()
    assert service.worker.closed == [rid]
    record = service.record(rid)
    assert (record.state, record.reason) == (RequestState.CANCELED, ReasonCode.CANCELED_CLIENT)
    assert not call.complete and b"[DONE]" not in call.body


async def test_api_06_leaving_while_queue_events_flow_cancels() -> None:
    service = Service()
    call, rid = await service.start(EVENTS, stream=True)
    service.worker.queued(rid, ReasonCode.WAIT_MEMORY)
    await call.until(b"wait_memory")
    call.leave()
    await call.done()
    assert service.worker.closed == [rid]


@pytest.mark.parametrize("stream", [False, True])
async def test_api_06_stopping_the_server_task_also_cancels(stream: bool) -> None:
    service = Service()
    call, rid = await service.start(stream=stream)
    call.task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await call.task
    assert service.worker.closed == [rid] and service.record(rid).state.is_final


async def test_api_06_no_task_is_left_behind() -> None:
    service = Service()
    before = asyncio.all_tasks()
    for stream in (False, True):
        call, rid = await service.start(stream=stream)
        service.worker.finished(rid)
        await call.done()
        call, rid = await service.start(stream=stream)
        call.leave()
        await call.done()
    assert asyncio.all_tasks() == before


async def test_api_05_a_stalled_reader_is_canceled_and_others_continue() -> None:
    service = Service(stream_events=8)
    slow, slow_id = await service.start(stream=True)
    good, good_id = await service.start(stream=True)
    service.worker.admitted(slow_id)
    await slow.until(b"assistant")
    slow.reading.clear()
    for index in range(20):
        service.worker.delta(slow_id, f"s{index}")
        service.worker.delta(good_id, f"g{index}")
    await service.worker.until_closed(slow_id)
    assert service.worker.canceled == [(slow_id, ReasonCode.CANCELED_SLOW_CONSUMER)]
    record = service.record(slow_id)
    assert record.state is RequestState.CANCELED
    assert record.reason is ReasonCode.CANCELED_SLOW_CONSUMER
    service.worker.finished(good_id, 20)
    await good.done()
    assert text_of(events(good.body)) == "".join(f"g{i}" for i in range(20))
    # A client that wakes up still sees why the text stops.
    slow.reading.set()
    await slow.done()
    frames = events(slow.body)
    assert frames[-1]["error"]["code"] == "request_canceled" and b"[DONE]" not in slow.body
    assert text_of(frames[:-1]) == "".join(f"s{i}" for i in range(8))


async def test_api_05_the_byte_limit_counts_too() -> None:
    service = Service(stream_bytes=2000)
    call, rid = await service.start(stream=True)
    service.worker.admitted(rid)
    await call.until(b"assistant")
    # One piece above the limit is fine for a client that keeps up.
    service.worker.delta(rid, "x" * 5000)
    await call.until(b"xxx")
    call.reading.clear()
    service.worker.delta(rid, "y" * 1000)
    service.worker.delta(rid, "z" * 1000)
    await service.worker.until_closed(rid)
    assert service.worker.canceled == [(rid, ReasonCode.CANCELED_SLOW_CONSUMER)]
    call.leave()
    await call.done()


@pytest.mark.parametrize("ending", ["finished", "canceled"])
async def test_api_05_a_reader_that_never_wakes_up_is_dropped(ending: str) -> None:
    service = Service(stream_events=2)
    call, rid = await service.start(stream=True)
    service.worker.admitted(rid)
    await call.until(b"assistant")
    call.reading.clear()
    for _ in range(1 if ending == "finished" else 5):
        service.worker.delta(rid, "x")
    service.worker.finished(rid)
    await service.worker.until_closed(rid)
    await settle()
    assert not call.task.done()
    await service.clock.advance(STALL_S)
    await call.done()
    assert not call.complete


async def test_api_05_a_burst_does_not_look_like_a_slow_reader() -> None:
    service = Service(stream_events=4)
    call, rid = await service.start(stream=True)
    for index in range(500):
        service.worker.delta(rid, "x", index + 1)
    service.worker.finished(rid, 500)
    await call.done()
    assert text_of(events(call.body)) == "x" * 500 and events(call.body)[-1] == "[DONE]"


async def test_api_05_the_body_limit_ignores_what_the_client_declares() -> None:
    service = Service(body_bytes=1000)
    small = {"Content-Length": "10"}
    call = Call(service.app, chunks=[b" " * 400] * 50, headers=small)
    assert (await call.done()).status == 413 and call.error["code"] == "body_too_large"
    assert call.body_reads == 3
    for size in ("1001", "9" * 5000):
        call = await Call(service.app, body(), headers={"Content-Length": size}).done()
        assert call.status == 413 and call.body_reads == 0
    exact = b'{"model":"coder","messages":[{"role":"user","content":"a"}]}'
    call = Call(service.app, chunks=[exact.ljust(1000)], headers={"Content-Length": "1000"})
    service.worker.finished((await service.worker.next_submit()).request_id)
    assert (await call.done()).status == 200


async def test_api_05_waiting_bodies_are_limited_and_places_always_return() -> None:
    service = Service(waiting_bodies=2, body_bytes=1000)

    async def full() -> bool:
        call = Call(service.app, chunks=[b"{}"])
        await call.done()
        if call.status == 429:
            assert call.error["code"] == "intake_full" and "retry-after" in call.headers
            assert call.body_reads == 0
        return call.status == 429

    for ending in ("leave", "too large", "bad", "timeout"):
        calls = [Call(service.app, chunks=[]) for _ in range(2)]
        for call in calls:
            await call.until_reading_body()
        assert await full()
        if ending == "timeout":
            await service.clock.advance(BODY_TIMEOUT_S)
        for call in calls:
            if ending == "leave":
                call.leave()
            elif ending == "too large":
                call.send_body(b"x" * 1001, more=True)
            elif ending == "bad":
                call.send_body(b"{", more=False)
            await call.done()
            assert call.status == {"leave": None, "too large": 413}.get(ending, 400)
        assert not await full()


async def test_api_05_a_body_waits_until_its_tokens_are_counted() -> None:
    service = Service(waiting_bodies=1)
    call, rid = await service.start()
    refused = await Call(service.app, body()).done()
    assert refused.status == 429 and refused.error["code"] == "intake_full"
    service.worker.queued(rid, ReasonCode.WAIT_MEMORY)
    await settle()
    other, other_id = await service.start()
    other.leave()
    await other.done()
    assert other_id in service.worker.closed
    third, _ = await service.start()
    for waiting in (call, third):
        waiting.leave()
        await waiting.done()


async def test_api_02_an_operator_cancel_reaches_the_client() -> None:
    service = Service()
    call, rid = await service.start()
    service.worker.queued(rid)
    event = failure(rid, ErrorCode.REQUEST_CANCELED, ReasonCode.CANCELED_OPERATOR)
    service.worker.failed(event)
    assert (await call.done()).status == 409
    assert service.record(rid).reason is ReasonCode.CANCELED_OPERATOR


async def test_sec_04_prompt_text_is_not_in_the_submit_repr() -> None:
    service = Service()
    call, _ = await service.start(stop=[MARKER])
    submit: Submit = service.worker.submitted[0]
    assert MARKER not in repr(submit)
    call.leave()
    await call.done()


class CountingRegistry(FakeRegistry):
    """The fake forgives extra final events. This one shows them."""

    def __init__(self, clock: FakeClock) -> None:
        super().__init__(clock)
        self.finals: list[Finished | Failed] = []

    def record(self, request_id: str, event: RequestEvent) -> RequestRecord:
        if isinstance(event, Finished | Failed):
            self.finals.append(event)
        return super().record(request_id, event)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("ending", ["finished", "failed", "vanished", "raised", "left", "slow"])
async def test_api_02_every_request_gets_exactly_one_final_event(stream: bool, ending: str) -> None:
    service = Service(stream_events=2)
    registry = CountingRegistry(service.clock)
    app = create_app(replace(service.context, registry=registry))
    if ending == "raised":
        service.worker.error = RuntimeError("fault")
    call = Call(app, body(stream=stream))
    rid = (await service.worker.next_submit()).request_id
    match ending:
        case "finished":
            service.worker.finished(rid)
        case "failed":
            service.worker.failed(failure(rid, ErrorCode.ENGINE_ERROR))
        case "vanished":
            service.worker.vanish(rid)
        case "left":
            service.worker.admitted(rid)
            call.leave()
        case "slow":
            call.reading.clear()
            for _ in range(5):
                service.worker.delta(rid, "x")
            service.worker.finished(rid)
            await service.worker.until_closed(rid)
            call.reading.set()
    await call.done()
    (final,) = registry.finals
    if ending == "left" or (ending == "slow" and stream):
        assert isinstance(final, Failed) and final.code is ErrorCode.REQUEST_CANCELED
        slow = ReasonCode.CANCELED_SLOW_CONSUMER
        assert final.reason is (slow if ending == "slow" else ReasonCode.CANCELED_CLIENT)


async def test_obs_01_times_do_not_include_a_stalled_reader() -> None:
    service = Service()
    call, rid = await service.start(stream=True)
    call.reading.clear()
    start = service.clock.monotonic()
    service.worker.queued(rid)
    await settle()
    for step in ("admitted", "delta", "finished"):
        await service.clock.advance(1)
        if step == "admitted":
            service.worker.admitted(rid)
        elif step == "delta":
            service.worker.delta(rid, "x")
        else:
            service.worker.finished(rid)
        await settle()
    assert not call.task.done()
    await service.clock.advance(5)
    call.reading.set()
    await call.done()
    record = service.record(rid)
    times = (record.queued_at, record.admitted_at, record.first_text_at, record.ended_at)
    assert times == (start, start + 1, start + 2, start + 3)


async def test_api_02_an_operator_cancel_ends_a_running_stream_with_its_error() -> None:
    service = Service()
    call, rid = await service.start(stream=True)
    service.worker.admitted(rid)
    service.worker.delta(rid, "partial")
    await call.until(b"partial")
    service.worker.failed(failure(rid, ErrorCode.REQUEST_CANCELED, ReasonCode.CANCELED_OPERATOR))
    await call.done()
    frames = events(call.body)
    assert call.complete and frames[-1]["error"]["code"] == "request_canceled"
    assert frames[-1]["request_id"] == rid and b"[DONE]" not in call.body
    assert service.record(rid).reason is ReasonCode.CANCELED_OPERATOR


async def test_api_03_an_unexpected_fault_in_the_gateway_is_a_clean_500(
    caplog: pytest.LogCaptureFixture,
) -> None:
    class Broken(FakeRegistry):
        def open(self, principal: Principal, public_id: str | None, model: str) -> RequestRecord:
            raise RuntimeError(MARKER)

    service = Service()
    app = create_app(replace(service.context, registry=Broken(service.clock)))
    call = await Call(app, body(), headers={"X-Request-ID": "mine"}).done()
    assert call.status == 500 and call.error["code"] == "engine_error"
    assert call.json()["request_id"] == call.headers["x-request-id"] == "mine"
    assert MARKER.encode() not in call.body and MARKER not in caplog.text
