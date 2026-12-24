import re
from dataclasses import replace

import pytest

from engine_app.contracts.enums import (
    STATE_TRANSITIONS,
    FinishReason,
    ReasonCode,
    RequestState,
    ServiceClass,
)
from engine_app.contracts.errors import ApiError, ErrorCode
from engine_app.contracts.gateway import Principal, RequestRecord, RequestRegistry
from engine_app.contracts.messages import Admitted, Delta, Failed, Finished, Queued, RequestEvent
from engine_app.contracts.requests import Usage
from engine_app.gateway.fake import DEFAULT_KEYS, OPERATOR_KEY
from engine_app.gateway.operator.registry import Registry
from engine_app.platforms.fake.clock import FakeClock

EDITOR = DEFAULT_KEYS["editor-key"]
CHAT = DEFAULT_KEYS["chat-key"]
OPERATOR = DEFAULT_KEYS[OPERATOR_KEY]
S = RequestState


def queued(reason: ReasonCode | None = None) -> Queued:
    return Queued(request_id="x", prompt_tokens=7, reason=reason)


def failed(code: ErrorCode, reason: ReasonCode | None = None) -> Failed:
    return Failed(request_id="x", code=code, message="secret-marker", reason=reason)


ADMITTED = Admitted(request_id="x", prompt_tokens=7, reason=ReasonCode.ADMITTED_JOIN)
DELTA = Delta(request_id="x", text="secret-marker", completion_tokens=3)
FINISHED = Finished(request_id="x", finish_reason=FinishReason.STOP, usage=Usage(7, 5))
CANCELED = failed(ErrorCode.REQUEST_CANCELED, ReasonCode.CANCELED_CLIENT)
PATH: dict[RequestState, tuple[RequestEvent, ...]] = {
    S.VALIDATING: (),
    S.QUEUED: (queued(),),
    S.PREFILL: (queued(), ADMITTED),
    S.DECODE: (queued(), ADMITTED, DELTA),
    S.COMPLETED: (queued(), ADMITTED, DELTA, FINISHED),
    S.CANCELED: (CANCELED,),
    S.FAILED: (failed(ErrorCode.ENGINE_ERROR),),
    S.EXPIRED: (queued(), failed(ErrorCode.QUEUE_EXPIRED, ReasonCode.EXPIRED)),
    S.REJECTED: (failed(ErrorCode.QUEUE_FULL, ReasonCode.REJECT_QUEUE_FULL),),
}


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def registry(clock: FakeClock) -> Registry:
    return Registry(clock)


def play(
    registry: RequestRegistry,
    *events: RequestEvent,
    who: Principal = EDITOR,
    public_id: str | None = None,
) -> RequestRecord:
    record = registry.open(who, public_id, "coder")
    for event in events:
        record = registry.record(record.id, event)
    return record


def expect(code: ErrorCode) -> pytest.RaisesExc[ApiError]:
    return pytest.RaisesExc(ApiError, check=lambda error: error.code is code)


@pytest.mark.parametrize("state", PATH)
def test_obs_01_events_lead_to_each_state(registry: Registry, state: RequestState) -> None:
    assert play(registry, *PATH[state]).state is state


@pytest.mark.parametrize("state", PATH)
def test_obs_01_only_legal_moves_and_final_events_always_end(
    clock: FakeClock, state: RequestState
) -> None:
    failures = [failed(code, reason) for code in ErrorCode for reason in (None, *ReasonCode)]
    events: list[RequestEvent] = [
        queued(ReasonCode.WAIT_MEMORY),
        ADMITTED,
        DELTA,
        FINISHED,
        *failures,
    ]
    for event in events:
        registry = Registry(clock)
        before = play(registry, *PATH[state])
        after = registry.record(before.id, event)
        assert after.state is before.state or after.state in STATE_TRANSITIONS[before.state]
        if before.state.is_final:
            assert after == before
        elif isinstance(event, Finished | Failed):
            assert after.state.is_final and after.ended_at is not None


@pytest.mark.parametrize(
    ("code", "reason"),
    [
        (ErrorCode.CRITICAL_PRESSURE, ReasonCode.CANCELED_PRESSURE),
        (ErrorCode.DRAINING, ReasonCode.CANCELED_SHUTDOWN),
        (ErrorCode.REQUEST_CANCELED, ReasonCode.CANCELED_SLOW_CONSUMER),
    ],
)
def test_obs_01_every_kind_of_cancel_ends_as_canceled(
    registry: Registry, code: ErrorCode, reason: ReasonCode
) -> None:
    record = play(registry, *PATH[S.DECODE], failed(code, reason))
    assert record.state is S.CANCELED and record.reason is reason


def test_obs_01_a_lost_worker_is_a_failure_not_a_refusal(registry: Registry) -> None:
    lost = failed(ErrorCode.DEVICE_UNAVAILABLE, ReasonCode.FAILED_WORKER)
    assert play(registry, lost).state is S.FAILED
    assert play(registry, failed(ErrorCode.LOADING)).state is S.REJECTED


async def test_obs_01_first_times_and_the_first_end_are_kept(
    registry: Registry, clock: FakeClock
) -> None:
    record = registry.open(EDITOR, None, "coder")
    for event in (queued(), queued(ReasonCode.WAIT_MEMORY), ADMITTED, DELTA, DELTA, FINISHED):
        await clock.advance(1)
        registry.record(record.id, event)
    await clock.advance(1)
    record = registry.record(record.id, CANCELED)
    assert record.state is S.COMPLETED
    times = (record.queued_at, record.admitted_at, record.first_text_at, record.ended_at)
    assert times == (1001, 1003, 1004, 1006)
    assert (record.prompt_tokens, record.completion_tokens) == (7, 5)


def test_api_02_an_id_is_refused_only_for_the_same_client_and_while_on_record(
    clock: FakeClock,
) -> None:
    registry = Registry(clock, history_per_client=1)
    play(registry, public_id="mine")
    with expect(ErrorCode.DUPLICATE_REQUEST_ID):
        registry.open(EDITOR, "mine", "coder")
    play(registry, who=CHAT, public_id="mine")

    registry.record(registry.find(EDITOR, "mine").id, CANCELED)
    with expect(ErrorCode.DUPLICATE_REQUEST_ID):
        registry.open(EDITOR, "mine", "coder")
    play(registry, CANCELED)
    registry.open(EDITOR, "mine", "coder")


def test_obs_01_history_is_bounded_by_count_but_keeps_running_requests(clock: FakeClock) -> None:
    registry = Registry(clock, history_per_client=3)
    running = [play(registry, *PATH[S.DECODE]) for _ in range(5)]
    ended = [play(registry, *PATH[S.COMPLETED]) for _ in range(10)]
    assert list(registry.list(EDITOR)) == running + ended[-3:]
    with expect(ErrorCode.REQUEST_NOT_FOUND):
        registry.find(EDITOR, ended[0].public_id)
    with expect(ErrorCode.REQUEST_NOT_FOUND):
        registry.record(ended[0].id, CANCELED)


async def test_obs_01_history_is_bounded_by_age_since_the_end(clock: FakeClock) -> None:
    registry = Registry(clock, history_age_s=60)
    running = play(registry, *PATH[S.DECODE])
    await clock.advance(100)
    ended = play(registry, *PATH[S.COMPLETED])
    await clock.advance(60)
    assert registry.find(EDITOR, ended.public_id) == ended
    await clock.advance(1)
    assert list(registry.list(OPERATOR)) == [running]


def test_sec_02_one_client_cannot_push_another_out_of_the_history(clock: FakeClock) -> None:
    registry = Registry(clock, history_per_client=2)
    mine = play(registry, *PATH[S.COMPLETED])
    for _ in range(10):
        play(registry, *PATH[S.COMPLETED], who=CHAT)
    assert list(registry.list(EDITOR)) == [mine]


def test_sec_02_generated_ids_are_unique_random_and_valid_client_ids(registry: Registry) -> None:
    ids = {play(registry, *PATH[S.COMPLETED]).id for _ in range(500)}
    assert len(ids) == 500
    assert all(re.fullmatch(r"req_[0-9a-f]{32}", i) for i in ids)


def test_sec_02_clients_use_public_ids_and_operators_internal_ones(registry: Registry) -> None:
    record = play(registry, public_id="mine")
    assert registry.find(EDITOR, "mine") == registry.find(OPERATOR, record.id) == record
    for who, any_id in ((EDITOR, record.id), (CHAT, "mine"), (CHAT, record.id), (OPERATOR, "mine")):
        with expect(ErrorCode.REQUEST_NOT_FOUND):
            registry.find(who, any_id)


def test_sec_04_the_registry_keeps_no_text(registry: Registry) -> None:
    play(registry, *PATH[S.DECODE], failed(ErrorCode.ENGINE_ERROR))
    assert "secret-marker" not in repr((registry.list(OPERATOR), registry.decisions()))


def test_ui_01_decisions_are_changes_of_reason_newest_first_and_bounded(clock: FakeClock) -> None:
    registry = Registry(clock, decisions=3)
    wait = queued(ReasonCode.WAIT_MEMORY)
    record = play(registry, wait, wait, queued(ReasonCode.WAIT_PRESSURE), ADMITTED, DELTA, FINISHED)
    assert [(n.request_id, n.reason) for n in registry.decisions()] == [
        (record.id, ReasonCode.ADMITTED_JOIN),
        (record.id, ReasonCode.WAIT_PRESSURE),
        (record.id, ReasonCode.WAIT_MEMORY),
    ]
    play(registry, wait)
    assert len(registry.decisions()) == 3


def test_the_class_comes_from_the_principal(registry: Registry) -> None:
    lowered = Principal("editor", ServiceClass.BACKGROUND)
    assert play(registry, who=lowered).service_class is ServiceClass.BACKGROUND


def test_a_new_class_is_kept_until_the_request_ends(registry: Registry) -> None:
    waiting = play(registry, queued(), public_id="mine")
    changed = registry.set_class(waiting.id, ServiceClass.BACKGROUND)
    assert changed == replace(waiting, service_class=ServiceClass.BACKGROUND)
    assert registry.find(EDITOR, "mine") == changed
    ended = registry.record(waiting.id, CANCELED)
    assert ended.service_class is ServiceClass.BACKGROUND
    assert registry.set_class(waiting.id, ServiceClass.NORMAL) == ended
    with expect(ErrorCode.REQUEST_NOT_FOUND):
        registry.set_class("ghost", ServiceClass.NORMAL)
