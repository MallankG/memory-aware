import asyncio
from collections.abc import Callable
from dataclasses import replace
from typing import Any, cast

import pytest
from gateway.metrics.scenario import MODEL, ScriptedWorker, Service, parse, reports, value
from hypothesis import given, settings
from prometheus_client import generate_latest

from engine_app.contracts.enums import (
    FinishReason,
    PressureLevel,
    ReasonCode,
    RequestState,
    ServiceClass,
    WorkerState,
)
from engine_app.contracts.errors import ApiError, ErrorCode
from engine_app.contracts.gateway import Principal
from engine_app.contracts.messages import Admitted, Delta, Failed, Finished, Queued, Submit
from engine_app.contracts.requests import Usage
from engine_app.contracts.status import (
    GroupStatus,
    PoolStatus,
    RequestStatus,
    StatusReport,
    WorkerStatus,
)
from engine_app.gateway.factory import create_app
from engine_app.gateway.fake import FakeRegistry, fake_context
from engine_app.gateway.metrics.gauges import snapshot
from engine_app.gateway.metrics.labels import MAX_MODELS
from engine_app.gateway.metrics.recorder import MAX_TRACKED, Recorder, observe
from engine_app.gateway.metrics.status import MAX_AGE_S, Reading, StatusSource
from engine_app.gateway.operator.registry import Registry
from engine_app.platforms.fake.clock import FakeClock
from engine_app.worker.fake import Script

NORMAL = Principal("chat", ServiceClass.NORMAL)
HOSTILE = ['x"} 1\nengine_fake 1', "a\\", "{}", "\u2028", "\x00", "normal ", "", "é" * 500]


def report(**changes: Any) -> StatusReport:
    base = StatusReport(
        state=WorkerState.READY,
        state_reason="",
        model="coder",
        generation=1,
        pressure=PressureLevel.NORMAL,
        pressure_source="native",
    )
    return replace(base, **changes)


def pool(name: str, kind: Any = "device", **changes: Any) -> PoolStatus:
    return replace(PoolStatus(name, kind, 100, 80, 20, 30, 40, 50), **changes)


async def test_only_the_operator_may_read_metrics() -> None:
    service = Service.create()
    async with service.http() as http:
        assert (await http.get("/metrics")).status_code == 401
        client = {"Authorization": "Bearer chat-key"}
        assert (await http.get("/metrics", headers=client)).status_code == 403
    response = await service.get("/metrics")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain; version=0.0.4")
    assert response.headers["cache-control"] == "no-store"


async def test_ops_03_thousands_of_client_names_add_no_series() -> None:
    service = Service.create()
    for service_class in ServiceClass:
        await service.chat(Principal("first", service_class))
    before = await service.scrape()
    for number in range(3000):
        name = f"client-{number}{HOSTILE[number % len(HOSTILE)]}"
        principal = Principal(name, list(ServiceClass)[number % 3])
        await service.chat(principal, public_id=f"id-{number}")
    after = await service.scrape()
    assert after.keys() == before.keys()
    received = [v for (name, _), v in after.items() if name == "engine_requests_received_total"]
    assert sum(received) == 3003


async def test_unknown_values_share_one_label_value() -> None:
    service = Service.create()
    context = service.app.state.context

    def play(text: str) -> None:
        odd = cast(Any, text)
        context.registry.open(Principal(text, odd), None, text)
        recorder = observe(service.app).recorder
        record = context.registry.open(Principal(text, odd), None, text)
        for event in (
            Queued.model_construct(request_id=record.id, prompt_tokens=1, reason=odd),
            Admitted.model_construct(request_id=record.id, prompt_tokens=1, reason=odd),
            Failed.model_construct(request_id=record.id, code=odd, message=text, reason=odd),
        ):
            recorder.event(replace(record, state=odd, reason=odd), event)
        recorder.api_error(ApiError(odd, text))
        service.worker.shown_report = report(
            state=odd,
            pressure=odd,
            pressure_source=odd,
            missing_sensors=(text,),
            pools=(pool(text, odd),),
        )

    play("first")
    before = await service.scrape()
    for text in HOSTILE:
        play(text)
        await service.clock.advance(5)
        assert (await service.scrape()).keys() == before.keys()
    other = {"class_": "other", "reason": "other"}
    count = len(HOSTILE) + 1
    after = await service.scrape()
    assert value(after, "engine_requests_ended_total", outcome="other", **other) == count
    assert value(after, "engine_api_errors_total", code="other") == count
    assert value(after, "engine_sensor_missing", sensor="other") == 1
    assert value(after, "engine_pressure", level="other") == 1


async def test_one_request_is_counted_with_its_times() -> None:
    service = Service.create()
    registry = service.app.state.context.registry
    rid = registry.open(NORMAL, None, "coder").id
    registry.record(rid, Queued(request_id=rid, prompt_tokens=7))
    for _ in range(2):  # The same reason twice is one delay.
        registry.record(rid, Queued(request_id=rid, prompt_tokens=7, reason=ReasonCode.WAIT_MEMORY))
    await service.clock.advance(4)
    registry.record(rid, Admitted(request_id=rid, prompt_tokens=7, reason=ReasonCode.ADMITTED_JOIN))
    await service.clock.advance(2)
    registry.record(rid, Delta(request_id=rid, text="a", completion_tokens=3))
    registry.record(rid, Delta(request_id=rid, text="b", completion_tokens=5))
    await service.clock.advance(3)
    done = Finished(request_id=rid, finish_reason=FinishReason.STOP, usage=Usage(7, 6))
    registry.record(rid, done)
    late = Failed(request_id=rid, code=ErrorCode.ENGINE_ERROR, message="late")
    registry.record(rid, late)  # The first final event wins.

    found = await service.scrape()
    name = {"class_": "normal"}
    assert value(found, "engine_requests_delayed_total", reason="wait_memory", **name) == 1
    assert value(found, "engine_requests_admitted_total", reason="admitted_join", **name) == 1
    ended = {k: v for k, v in found.items() if k[0] == "engine_requests_ended_total"}
    assert list(ended.values()) == [1]
    completed = {"outcome": "completed", "reason": "none"}
    assert value(found, "engine_requests_ended_total", **completed, **name) == 1
    assert value(found, "engine_prompt_tokens_total", **name) == 7
    assert value(found, "engine_completion_tokens_total", **name) == 6
    wait = value(found, "engine_queue_wait_seconds_sum", outcome="admitted", **name)
    assert wait == 4
    assert value(found, "engine_first_text_seconds_sum", **name) == 6
    assert value(found, "engine_completion_seconds_sum", **name) == 9


async def test_a_refusal_and_an_expiry_are_counted_by_reason() -> None:
    service = Service.create()
    registry = service.app.state.context.registry
    refused, expired = (registry.open(NORMAL, None, "coder").id for _ in range(2))
    code, reason = ErrorCode.BUDGET_EXCEEDED, ReasonCode.REJECT_BUDGET
    registry.record(refused, Failed(request_id=refused, code=code, message="", reason=reason))
    registry.record(expired, Queued(request_id=expired, prompt_tokens=1))
    await service.clock.advance(120)
    code, reason = ErrorCode.QUEUE_EXPIRED, ReasonCode.EXPIRED
    registry.record(expired, Failed(request_id=expired, code=code, message="", reason=reason))
    found = await service.scrape()
    for outcome, why in (("rejected", "reject_budget"), ("expired", "expired")):
        labels = {"class_": "normal", "outcome": outcome, "reason": why}
        assert value(found, "engine_requests_ended_total", **labels) == 1
    gave_up = {"class_": "normal", "outcome": "ended"}
    assert value(found, "engine_queue_wait_seconds_sum", **gave_up) == 120
    assert value(found, "engine_queue_wait_seconds_count", **gave_up) == 1


async def test_api_errors_are_counted_and_still_answered() -> None:
    service = Service.create()
    async with service.http() as http:
        response = await http.get("/metrics")
    assert response.json()["error"]["code"] == "invalid_key"
    assert response.headers["www-authenticate"] == "Bearer"
    assert value(await service.scrape(), "engine_api_errors_total", code="invalid_key") == 1


async def test_counters_survive_a_worker_restart() -> None:
    def script(submit: Submit) -> Script:
        return Script(fail_after=2) if submit.messages[0].content == "crash" else Script()

    service = Service.create(script)
    await service.chat(NORMAL)
    await service.chat(NORMAL, "crash")
    before = await service.scrape()
    service.worker.shown_state = WorkerState.FAILED
    during = await service.scrape()
    service.worker.shown_state = None
    service.worker.restarts = 1
    await service.chat(NORMAL)
    after = await service.scrape()

    def counters(series: dict[Any, float]) -> dict[Any, float]:
        return {k: v for k, v in series.items() if k[0].endswith(("_total", "_count", "_bucket"))}

    for old, new in ((before, during), (during, after)):
        assert all(counters(new)[key] >= count for key, count in counters(old).items())
    assert value(after, "engine_completion_tokens_total", class_="normal") == 4 + 2 + 4
    assert value(before, "engine_worker_restarts_total") == 0
    assert value(after, "engine_worker_restarts_total") == 1


async def test_unfinished_requests_do_not_pile_up() -> None:
    service = Service.create()
    recorder = observe(service.app).recorder
    record = service.app.state.context.registry.open(NORMAL, None, "coder")
    for number in range(MAX_TRACKED + 10):
        recorder.opened(replace(record, id=str(number)))
    assert len(recorder._open) == MAX_TRACKED


async def test_work_pools_and_sensors_are_shown() -> None:
    service = Service.create()

    def request(state: RequestState, name: str, **projected: int) -> RequestStatus:
        return RequestStatus(name, "c", ServiceClass.NORMAL, state, None, None, 1, 0, 1, projected)

    service.worker.shown_report = report(
        pressure=PressureLevel.CONSTRAINED,
        missing_sensors=("process_memory",),
        pools=(pool("gpu-b"), pool("gpu-a", in_use=None), pool("ram", "host")),
        groups=(
            GroupStatus(1, ServiceClass.NORMAL, 1, False, ("a", "b"), {}, 12.5),
            GroupStatus(2, ServiceClass.NORMAL, 1, True, ("c",), {}, 20.0),
        ),
        requests=(
            request(RequestState.QUEUED, "d", ram=70),
            request(RequestState.QUEUED, "e", ram=90),
            request(RequestState.DECODE, "a", ram=1000),
        ),
    )
    found = await service.scrape()
    assert value(found, "engine_requests", class_="normal", state="queued") == 2
    assert value(found, "engine_groups", class_="normal", paused="yes") == 1
    assert value(found, "engine_rows", class_="normal") == 3
    assert value(found, "engine_padding_percent", class_="normal") == 20
    assert value(found, "engine_pressure", level="constrained") == 1
    assert value(found, "engine_pressure", level="normal") == 0
    assert value(found, "engine_pressure_source", source="native") == 1
    assert value(found, "engine_sensor_missing", sensor="process_memory") == 1
    assert value(found, "engine_pool_budget_bytes", pool="host") == 80
    assert value(found, "engine_pool_waiting_peak_bytes", pool="host") == 90
    # gpu-a comes first by name. Without a sensor there is no series, never a zero.
    assert value(found, "engine_pool_used_bytes", pool="device") is None
    assert value(found, "engine_pool_used_bytes", pool="device_2") == 30


@pytest.mark.parametrize("state", [WorkerState.STARTING, WorkerState.LOADING, WorkerState.FAILED])
async def test_a_worker_that_cannot_answer_is_not_asked(state: WorkerState) -> None:
    service = Service.create()
    await service.scrape()
    service.worker.shown_state = state
    found = await service.scrape()
    assert service.worker.questions == 1
    assert value(found, "engine_worker_state", state=state.value) == 1
    assert value(found, "engine_status_available") == 0
    assert value(found, "engine_requests", class_="normal", state="queued") is None
    assert value(found, "engine_requests_received_total", class_="normal") == 0


async def test_a_broken_status_call_does_not_break_the_scrape(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = Service.create()

    async def broken() -> StatusReport:
        raise RuntimeError("secret")

    monkeypatch.setattr(service.worker, "status", broken)
    assert value(await service.scrape(), "engine_status_available") == 0


async def test_many_scrapes_ask_the_worker_once_per_second() -> None:
    service = Service.create()
    for _ in range(20):
        await service.scrape()
    assert service.worker.questions == 1
    await service.clock.advance(1)
    await service.scrape()
    assert service.worker.questions == 2


async def test_the_age_counts_from_when_the_report_was_made(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A busy worker answers at once, but with the report from before a long step."""
    service = Service.create()
    made = service.clock.monotonic()
    monkeypatch.setattr(ScriptedWorker, "status_at", made, raising=False)
    await service.clock.advance(7)
    source = StatusSource(service.worker, service.clock)
    for _ in range(5):
        reading = await source.read()
        assert reading is not None and reading.at == made
    assert service.worker.questions == 1, "an old report is no reason to ask more often"
    await service.clock.advance(MAX_AGE_S - 6)
    assert await source.read() is None


async def test_a_slow_worker_gets_one_question_and_delays_no_one_for_long() -> None:
    service = Service.create()
    gate = asyncio.Event()
    source = StatusSource(service.worker, service.clock, wait_s=0.02)
    first = await source.read()
    assert first is not None
    await service.clock.advance(5)
    original: Callable[[], Any] = service.worker.status
    calls = 0

    async def slow() -> StatusReport:
        nonlocal calls
        calls += 1
        await gate.wait()
        answer: StatusReport = await original()
        return answer

    service.worker.status = slow  # type: ignore[method-assign]
    # Recent enough to show, with its age.
    assert list(await asyncio.gather(source.read(), source.read())) == [first, first]
    await service.clock.advance(MAX_AGE_S)
    assert await source.read() is None
    assert calls == 1
    gate.set()
    fresh = await source.read()
    assert fresh is not None and fresh.at == service.clock.monotonic()
    assert calls == 1


async def test_two_apps_do_not_share_counts() -> None:
    one, two = Service.create(), Service.create()
    await one.chat(NORMAL)
    assert value(await one.scrape(), "engine_requests_received_total", class_="normal") == 1
    assert value(await two.scrape(), "engine_requests_received_total", class_="normal") == 0


async def test_the_registry_stays_the_same_object_and_is_counted_once() -> None:
    clock = FakeClock()
    context = fake_context(clock, MODEL)
    app = create_app(context)
    service = Service(app, clock, cast(Any, context.worker))
    assert observe(service.app) is observe(service.app)
    assert service.app.state.context is context
    rid = await service.chat(NORMAL)
    assert [r.id for r in context.registry.list(NORMAL)] == [rid]
    assert context.registry.find(NORMAL, rid).id == rid
    assert type(context.registry) is FakeRegistry
    found = await service.scrape()
    assert value(found, "engine_requests_received_total", class_="normal") == 1


async def test_an_unknown_projected_peak_is_absent_and_never_zero() -> None:
    service = Service.create()
    known, unknown = pool("a", projected_peak=70), pool("b", "host")
    service.worker.shown_report = report(pools=(known, unknown))
    found = await service.scrape()
    assert value(found, "engine_pool_projected_peak_bytes", pool="device") == 70
    assert value(found, "engine_pool_projected_peak_bytes", pool="host") is None


async def test_the_state_of_each_model_is_shown_for_configured_aliases_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = Service.create()
    one = await service.scrape()
    assert value(one, "engine_model_state", model="coder", state="ready") == 1
    models = [f"model-{number}" for number in range(MAX_MODELS + 3)]
    monkeypatch.setattr(ScriptedWorker, "models", models)
    states = [WorkerStatus(name, WorkerState.READY) for name in [*models, "typed by someone"]]
    states[1] = WorkerStatus("model-1", WorkerState.FAILED)
    service.worker.shown_report = report(workers=tuple(states))
    await service.clock.advance(1)
    found = await service.scrape()
    assert value(found, "engine_model_state", model="model-1", state="failed") == 1
    assert value(found, "engine_model_state", model="other", state="ready") == 4
    shown = {dict(labels)["model"] for name, labels in found if name == "engine_model_state"}
    assert shown == {*models[:MAX_MODELS], "other"}


async def test_a_reply_without_a_start_counts_as_the_registry_ends_it() -> None:
    service = Service.create()
    clock = service.clock
    recorder = Recorder(clock)
    registry = Registry(clock)
    record = registry.open(NORMAL, None, "coder")
    recorder.opened(record)
    done = Finished(request_id=record.id, finish_reason=FinishReason.STOP, usage=Usage(1, 1))
    recorder.event(registry.record(record.id, done), done)
    series = parse(generate_latest(recorder.registry).decode())
    labels = {"class_": "normal", "outcome": "failed", "reason": "failed_worker"}
    assert value(series, "engine_requests_ended_total", **labels) == 1
    assert value(series, "engine_completion_seconds_count", class_="normal") == 0


@settings(max_examples=150, deadline=None)
@given(reports)
def test_any_report_gives_valid_metrics(found: StatusReport) -> None:
    worker = Service.create().worker
    text = generate_latest(snapshot(worker, Reading(1.0, found), 2.0)).decode()
    series = parse(text)
    # 4 numbered labels for each of 4 kinds, plus "other", for 8 values per pool.
    assert len([k for k in series if k[0].startswith("engine_pool_")]) <= 17 * 8
    assert value(series, "engine_status_available") == 1
