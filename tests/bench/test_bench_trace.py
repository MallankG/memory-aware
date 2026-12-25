import json
from pathlib import Path

import pytest

from bench.builtin import BUILTIN
from bench.target import Schedule, build_prompt
from bench.trace import After, Trace, TraceError, TraceEvent, TraceRequest, load, resolve, save
from engine_app.backends.fake.tokenizer import FakeTokenizer
from engine_app.contracts.enums import PressureLevel, ServiceClass

NORMAL = ServiceClass.NORMAL


def relative() -> Trace:
    first = TraceRequest("a", NORMAL, 10, 2, 1, at_s=0.0)
    second = TraceRequest("b", NORMAL, 10, 2, 2, after=After("a", "first_chunk", 0.5))
    cancel = TraceEvent("cancel", "b", after=After("a", "finished", 1.0))
    return Trace("t", "", 0, (first, second), (cancel,))


@pytest.mark.parametrize("name", BUILTIN)
def test_builtin_is_repeatable_and_survives_json(name: str, tmp_path: Path) -> None:
    trace = BUILTIN[name](3, 1.0)
    assert trace == BUILTIN[name](3, 1.0)
    assert trace.digest != BUILTIN[name](4, 1.0).digest
    save(trace, tmp_path / "t.json")
    assert load(tmp_path / "t.json") == trace


def test_mixed_has_the_promised_sizes() -> None:
    review, *questions = BUILTIN["mixed"](0, 1.0).requests
    assert (review.prompt_tokens, review.max_output_tokens) == (8192, 256)
    assert review.service_class is ServiceClass.BACKGROUND
    assert len(questions) == 100
    assert {(q.prompt_tokens, q.max_output_tokens) for q in questions} == {(512, 64)}


def test_reviews_arrive_every_minute_until_the_last_question() -> None:
    trace = BUILTIN["mixed-reviews"](0, 15.0)
    reviews = [r for r in trace.requests if r.service_class is ServiceClass.BACKGROUND]
    questions = [r for r in trace.requests if r.service_class is ServiceClass.INTERACTIVE]
    assert {(r.prompt_tokens, r.max_output_tokens) for r in reviews} == {(4096, 256)}
    assert {(q.prompt_tokens, q.max_output_tokens) for q in questions} == {(256, 64)}
    assert len(questions) == 100 and len(reviews) + 100 == len(trace.requests)
    assert [r.at_s for r in reviews] == [60.0 * i for i in range(len(reviews))]
    last = max(q.after.delay_s for q in questions if q.after)
    assert reviews[-1].at_s is not None and 0 <= last - reviews[-1].at_s < 60


def test_resolve_writes_fixed_times_once() -> None:
    probed: list[Trace] = []

    def probe(part: Trace) -> dict[str, float]:
        probed.append(part)
        return {"a:first_chunk": 2.0, "a:finished": 4.0, "a:first_text": 3.0}

    done = resolve(relative(), "fifo", True, probe)
    assert [r.id for r in probed[0].requests] == ["a"]
    assert [i.at_s for i in done.items] == [0.0, 2.5, 5.0]
    assert done.resolution is not None
    assert done.resolution.moments == {"a:first_chunk": 2.0, "a:finished": 4.0}
    assert resolve(done, "fifo", True, probe) is done
    assert len(probed) == 1


def test_unreached_moment_is_an_error() -> None:
    with pytest.raises(TraceError, match="a:finished"):
        resolve(relative(), "fifo", True, lambda _: {"a:first_chunk": 2.0})


def test_unresolved_trace_cannot_be_scheduled() -> None:
    with pytest.raises(TraceError):
        Schedule(relative())


def test_schedule_keeps_trace_order_at_equal_times() -> None:
    requests = tuple(TraceRequest(i, NORMAL, 1, 1, 0, at_s=1.0) for i in "cab")
    event = TraceEvent("pressure", level=PressureLevel.CRITICAL, at_s=1.0)
    schedule = Schedule(Trace("t", "", 0, requests, (event,)))
    assert schedule.due(0.9) == [] and schedule.next_at == 1.0
    assert schedule.due(1.0) == [*requests, event]
    assert schedule.next_at is None


@pytest.mark.parametrize(
    "change",
    [
        {"format_version": 2},
        {"requests": []},
        {"events": [{"kind": "cancel", "request": "nobody", "at_s": 1}]},
        {"events": [{"kind": "pressure", "at_s": 1}]},
        {"events": [{"kind": "cancel", "request": "a"}]},
    ],
)
def test_bad_files_are_refused(change: dict[str, object], tmp_path: Path) -> None:
    path = tmp_path / "t.json"
    save(relative(), path)
    path.write_text(json.dumps(json.loads(path.read_text()) | change))
    with pytest.raises(TraceError):
        load(path)


@pytest.mark.parametrize("size", [1, 5, 40, 512])
def test_prompts_have_exact_size_and_depend_on_the_seed(size: int) -> None:
    render = FakeTokenizer().render
    first = build_prompt(TraceRequest("a", NORMAL, size, 1, 1), render)
    assert len(first) == size
    assert first == build_prompt(TraceRequest("b", NORMAL, size, 1, 1), render)
    if size >= 40:
        assert first != build_prompt(TraceRequest("a", NORMAL, size, 1, 2), render)
        assert first[-1] == render([])[-1]
