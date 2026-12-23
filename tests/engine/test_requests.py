"""Request states, endings, text and the order of events."""

import pytest
from engine import simple_policy
from engine.harness import Harness

from engine_app.backends.fake.backend import FakeConfig, default_reply
from engine_app.backends.fake.tokenizer import END_TOKEN
from engine_app.contracts.backend import RowSpec
from engine_app.contracts.enums import (
    FinishReason,
    ReasonCode,
    RequestState,
    ServiceClass,
    WorkerState,
)
from engine_app.contracts.errors import ErrorCode
from engine_app.contracts.memory import MIB, UNIFIED, MemoryModel
from engine_app.contracts.messages import Admitted, Delta, Finished, Queued, Ready, State, Submit
from engine_app.contracts.policy import Plan, Snapshot
from engine_app.contracts.requests import ChatMessage, Limits, Usage
from engine_app.engine import EngineRequest
from engine_app.engine.request import IllegalTransition, Request

SMALL = {UNIFIED: 2048 * MIB}
"""Leaves 384 MiB for cache: 1,024 of weights, 256 temporary and 384 margin."""


def _alone(prompt: int | str, output: int) -> str:
    """The reply the fake gives to this prompt when nothing else runs."""
    tokens = tuple(prompt.encode()) if isinstance(prompt, str) else (97,) * prompt
    return bytes(default_reply(RowSpec("x", tokens, output))).decode()


def test_load_announces_loading_then_the_model_then_ready() -> None:
    h = Harness()
    assert isinstance(h.events[0], State) and h.events[0].state is WorkerState.LOADING
    assert isinstance(h.events[1], Ready) and h.events[1].model.alias == "fake"
    assert h.worker_states() == [WorkerState.LOADING, WorkerState.READY]


async def test_a_request_passes_through_every_normal_state() -> None:
    h = Harness()
    h.submit("a", prompt=600, output=3)
    seen = []
    for _ in range(5):
        await h.ticks(1)
        seen.append(h.states().get("a"))
    assert seen == ["prefill", "prefill", "decode", "decode", None]
    kinds = [type(event) for event in h.of("a")]
    assert kinds == [Queued, Admitted, Delta, Delta, Delta, Finished]
    end = h.end("a")
    assert isinstance(end, Finished)
    assert end.finish_reason is FinishReason.LENGTH and end.usage == Usage(600, 3)
    assert h.text("a") == _alone(600, 3)
    h.assert_baseline()


async def test_sch_07_every_prefill_chunk_gives_a_decision() -> None:
    h = Harness()
    h.submit("long", prompt=2000, output=1)
    await h.ticks(2)
    h.submit("short", prompt=10, output=1, service=ServiceClass.INTERACTIVE)
    await h.ticks(3)
    assert h.ended("short") and not h.ended("long")


def test_illegal_moves_are_refused() -> None:
    request = Request(EngineRequest("a", "c", ServiceClass.NORMAL, (1,), 1))
    with pytest.raises(IllegalTransition):
        request.move(RequestState.DECODE)
    request.move(RequestState.REJECTED)
    with pytest.raises(IllegalTransition):
        request.move(RequestState.CANCELED)


# Refusals


async def test_a_request_beyond_the_context_is_rejected() -> None:
    h = Harness(FakeConfig(context_tokens=1000))
    h.submit("fits", prompt=990, output=10)
    h.submit("over", prompt=991, output=10)
    await h.ticks(1)
    failure = h.failure("over")
    assert failure.code is ErrorCode.CONTEXT_EXCEEDED
    assert failure.reason is ReasonCode.REJECT_CONTEXT
    assert not h.ended("fits")


async def test_mem_05_an_impossible_request_is_told_the_budget_it_needs() -> None:
    h = Harness(budget=SMALL)
    h.submit("huge", prompt=16_000, output=384)
    await h.ticks(1)
    failure = h.failure("huge")
    assert failure.code is ErrorCode.BUDGET_EXCEEDED
    assert failure.reason is ReasonCode.REJECT_BUDGET
    # 1,024 weights + 448 cache + 256 temporary + 384 margin.
    assert failure.message == "This request needs about 2,112 MiB. The budget is 2,048 MiB."
    assert not any(call.startswith("create") for call in h.log)


async def test_mem_05_is_judged_against_an_idle_engine() -> None:
    h = Harness(budget=SMALL)
    h.submit("first", prompt=8_000, output=192)
    await h.ticks(3)
    h.submit("second", prompt=8_000, output=192)
    await h.ticks(1)
    assert h.states()["second"] == "queued"
    await h.until_idle()
    assert isinstance(h.end("second"), Finished)


async def test_an_empty_prompt_is_invalid() -> None:
    h = Harness()
    h.submit("a", prompt=0)
    await h.ticks(1)
    assert h.failure("a").code is ErrorCode.INVALID_REQUEST


@pytest.mark.parametrize(
    ("limits", "accepted"),
    [
        (Limits(max_active=1, queue_requests=2), 2),
        (Limits(max_active=1, queue_requests_per_client=1), 1),
        (Limits(max_active=1, queue_prompt_tokens=35), 3),
    ],
)
async def test_queue_limits_reject_with_queue_full(limits: Limits, accepted: int) -> None:
    h = Harness(limits=limits)
    h.submit("running", output=50)
    await h.ticks(1)
    for index in range(4):
        h.submit(f"w{index}")
    await h.ticks(1)
    refused = [index for index in range(4) if h.ended(f"w{index}")]
    assert refused == list(range(accepted, 4))
    failure = h.failure("w3")
    assert (failure.code, failure.reason) == (ErrorCode.QUEUE_FULL, ReasonCode.REJECT_QUEUE_FULL)


async def test_a_waiting_request_expires_after_the_limit_of_its_class() -> None:
    h = Harness(limits=Limits(max_active=1))
    h.submit("running", output=5000)
    await h.ticks(1)
    h.submit("late", service=ServiceClass.INTERACTIVE)
    h.submit("patient", service=ServiceClass.NORMAL)
    await h.ticks(1)
    await h.pass_time(29)
    await h.ticks(1)
    assert not h.ended("late")
    await h.pass_time(2)
    await h.ticks(1)
    failure = h.failure("late")
    assert (failure.code, failure.reason) == (ErrorCode.QUEUE_EXPIRED, ReasonCode.EXPIRED)
    assert set(h.states()) == {"running", "patient"}


async def test_the_wait_reason_is_sent_once_per_change() -> None:
    h = Harness(limits=Limits(max_active=1))
    h.submit("running", output=20)
    await h.ticks(1)
    h.submit("waiting")
    await h.ticks(5)
    reasons = [event.reason for event in h.of("waiting") if isinstance(event, Queued)]
    assert reasons == [None, ReasonCode.WAIT_ROW_SLOT]


# Cancellation in each state


async def test_cancel_before_validation_never_reaches_the_queue() -> None:
    h = Harness()
    h.submit("a")
    h.engine.cancel("a")
    await h.ticks(1)
    assert [type(event).__name__ for event in h.of("a")] == ["Failed"]
    assert h.failure("a").code is ErrorCode.REQUEST_CANCELED
    h.assert_baseline()


async def test_cancel_while_queued() -> None:
    h = Harness(limits=Limits(max_active=1))
    h.submit("running", output=20)
    h.submit("waiting")
    await h.ticks(1)
    assert h.states()["waiting"] == "queued"
    h.engine.cancel("waiting", ReasonCode.CANCELED_OPERATOR)
    await h.ticks(1)
    assert h.failure("waiting").reason is ReasonCode.CANCELED_OPERATOR
    await h.until_idle()
    assert isinstance(h.end("running"), Finished)
    h.assert_baseline()


@pytest.mark.parametrize(("ticks", "state"), [(1, "prefill"), (4, "decode")])
async def test_api_06_cancel_while_running_stops_at_the_next_step(ticks: int, state: str) -> None:
    h = Harness()
    h.submit("a", prompt=700, output=50)
    await h.ticks(ticks)
    assert h.states() == {"a": state}
    steps = h.backend.steps
    h.engine.cancel("a")
    await h.ticks(1)
    assert h.backend.steps == steps
    assert h.failure("a").reason is ReasonCode.CANCELED_CLIENT
    h.assert_baseline()


@pytest.mark.parametrize(("ticks", "state"), [(1, "prefill"), (4, "decode")])
async def test_pause_keeps_the_reservation_and_resume_repeats_nothing(
    ticks: int, state: str
) -> None:
    h = Harness()
    h.submit("a", prompt=700, output=6)
    await h.ticks(ticks)
    group = h.engine.report().groups[0]
    reserved = h.ledger.reserved()
    h.engine.pause_group(group.id)
    assert h.states() == {"a": "paused"}
    steps = h.backend.steps
    await h.ticks(8)
    assert h.backend.steps == steps and h.ledger.reserved() == reserved
    h.engine.resume_group(group.id)
    assert h.states() == {"a": state}
    assert h.engine.report().groups[0].version == group.version + 2
    await h.until_idle()
    assert h.text("a") == _alone(700, 6)


async def test_cancel_while_paused() -> None:
    h = Harness()
    h.submit("a", output=50)
    await h.ticks(2)
    h.engine.pause_group(1)
    h.engine.cancel("a")
    await h.ticks(1)
    assert h.failure("a").reason is ReasonCode.CANCELED_CLIENT
    h.assert_baseline()


async def test_the_first_final_event_wins() -> None:
    h = Harness()
    h.submit("a", output=1)
    await h.ticks(1)
    h.engine.cancel("a")
    h.engine.cancel("ghost")
    await h.ticks(2)
    assert isinstance(h.end("a"), Finished)
    assert h.of("ghost") == []


async def test_canceling_one_row_leaves_its_neighbours_unchanged() -> None:
    h = Harness()
    for name, letter in zip("abc", "xyz", strict=True):
        h.submit(name, prompt=letter * 20, output=12)
    await h.ticks(4)
    h.engine.cancel("b")
    await h.until_idle()
    assert h.text("a") == _alone("x" * 20, 12)
    assert h.text("c") == _alone("z" * 20, 12)
    assert h.log.count("remove 1") == 1
    h.assert_baseline()


# Text


def _scripted(text: str, *, end: bool = True) -> FakeConfig:
    reply = [*text.encode(), *([END_TOKEN] if end else [])]
    return FakeConfig(reply=lambda _: reply)


async def test_api_04_characters_split_across_tokens_are_rebuilt() -> None:
    h = Harness(_scripted("né 日本 🚀"))
    h.submit("a", output=100)
    await h.until_idle()
    deltas = [event.text for event in h.of("a") if isinstance(event, Delta)]
    assert "".join(deltas) == "né 日本 🚀"
    assert "\ufffd" not in "".join(deltas) and "" not in deltas
    end = h.end("a")
    assert isinstance(end, Finished) and end.finish_reason is FinishReason.STOP


async def test_a_stop_string_ends_the_reply_and_removes_the_row() -> None:
    h = Harness(_scripted("one STOP two", end=False))
    h.submit("a", output=100, stop=("STOP",))
    h.submit("b", output=12)
    await h.until_idle()
    assert h.text("a") == "one "
    end = h.end("a")
    assert isinstance(end, Finished)
    assert end.finish_reason is FinishReason.STOP and end.usage.completion_tokens == 8
    assert h.text("b") == "one STOP two"
    assert "remove 1" in h.log
    h.assert_baseline()


async def test_text_held_for_a_stop_string_is_sent_at_the_end() -> None:
    h = Harness(_scripted("say ST"))
    h.submit("a", output=100, stop=("STOP",))
    await h.until_idle()
    assert h.text("a") == "say ST"


# Privacy


async def test_sec_04_text_never_reaches_repr_or_logs(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level("DEBUG")
    marker = "MARKER"
    submit = Submit(
        request_id="a",
        client_id="c",
        service_class=ServiceClass.NORMAL,
        messages=(ChatMessage("user", marker),),
        max_output_tokens=20,
        stop=(marker + "!",),
    )
    request = EngineRequest.from_submit(submit, tuple(marker.encode()))
    h = Harness(_scripted(marker))
    h.engine.submit(request)
    await h.ticks(3)
    h.backend.faults.fail_on_step[4] = RuntimeError(marker)  # type: ignore[assignment]
    await h.ticks(3)
    assert h.failure("a").code is ErrorCode.ENGINE_ERROR
    assert "RuntimeError" in caplog.text
    shown = [repr(request), repr(Request(request)), caplog.text, *map(repr, h.events)]
    tokens = ", ".join(map(str, marker.encode()))
    for text in shown:
        assert marker not in text and tokens not in text


async def test_the_policy_sees_neither_text_nor_tokens() -> None:
    seen: list[Snapshot] = []

    class Spy:
        check_alone = staticmethod(simple_policy.check_alone)
        update_pressure = staticmethod(simple_policy.update_pressure)

        def decide(self, snapshot: Snapshot, limits: Limits, memory: MemoryModel) -> Plan:
            seen.append(snapshot)
            return simple_policy.decide(snapshot, limits, memory)

    h = Harness(policy=Spy())
    h.submit("a", prompt="secret")
    await h.until_idle()
    assert seen and all("secret" not in repr(s) and "115, 101" not in repr(s) for s in seen)


async def test_limits_are_lowered_to_what_the_backend_allows() -> None:
    h = Harness(FakeConfig(max_rows_per_group=2, max_groups=1))
    for index in range(4):
        h.submit(f"r{index}", output=3)
    await h.ticks(1)
    assert sorted(h.states().values()) == ["decode", "decode", "queued", "queued"]
    await h.until_idle()
    assert all(isinstance(h.end(f"r{index}"), Finished) for index in range(4))
