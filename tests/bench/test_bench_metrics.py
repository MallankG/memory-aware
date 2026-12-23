import math
from dataclasses import replace
from typing import Any

import pytest

from bench.compare import compare
from bench.metrics import RunResult, measure, percentile
from bench.target import LayoutSample, MemorySample, Outcome, Recorder, RequestRecord
from bench.timing import VirtualClock
from bench.trace import Trace, TraceRequest
from engine_app.contracts.enums import ServiceClass
from engine_app.contracts.memory import GroupShape, RowShape

INTERACTIVE = ServiceClass.INTERACTIVE


def record(id: str, wait: float, outcome: Outcome = "finished", at_s: float = 0.0) -> RequestRecord:
    return RequestRecord(
        id,
        INTERACTIVE,
        10,
        4,
        scheduled_s=at_s,
        first_text_s=at_s + wait,
        ended_s=at_s + wait + 1,
        outcome=outcome,
        output_tokens=4,
    )


def result(target: str, *requests: RequestRecord, run: int = 0, **extra: Any) -> RunResult:
    return RunResult(target, run, False, requests, **extra)


def test_percentile_is_nearest_rank() -> None:
    values = [float(v) for v in range(100, 0, -1)]
    assert percentile(values, 50) == 50
    assert percentile(values, 95) == 95
    assert percentile(values, 100) == 100
    assert percentile([3.0, 1.0], 50) == 1
    assert percentile([7.0], 1) == 7
    assert percentile([], 50) is None
    assert percentile([1.0, math.inf], 95) is None
    with pytest.raises(ValueError, match="1 to 100"):
        percentile([1.0], 0)


@pytest.mark.parametrize("outcome", ["failed", "rejected", "canceled", "expired", "missing"])
def test_an_unfinished_request_is_never_a_fast_one(outcome: Outcome) -> None:
    # It even produced text early before it ended.
    slow = [record(f"r{i}", 5.0) for i in range(3)]
    values = measure(result("x", *slow, record("bad", 0.001, outcome))).values
    assert values["ttft_p50_s.interactive"] == 5.0
    assert values["ttft_p95_s.interactive"] is None
    assert values["completion_s.interactive"] is None
    # Its tokens are not counted as throughput either.
    assert values["output_tokens_per_s"] == pytest.approx(12 / 6)


def test_a_finished_request_without_text_is_not_fast() -> None:
    silent = replace(record("a", 1.0), first_text_s=None)
    assert measure(result("x", silent)).values["ttft_p50_s.interactive"] is None


def test_wait_includes_queueing() -> None:
    values = measure(result("x", record("a", 2.0, at_s=10.0))).values
    assert values["ttft_p50_s.interactive"] == 2.0
    assert values["completion_s.interactive"] == 3.0


def test_outcomes_are_counted_separately() -> None:
    outcomes: list[Outcome] = ["finished", "failed", "rejected", "canceled", "expired", "missing"]
    counted = measure(result("x", *(record(o, 1.0, o) for o in outcomes))).outcomes
    assert counted == dict.fromkeys(outcomes, 1)


def test_padding_is_weighted_by_time_and_peak_is_the_highest_sample() -> None:
    layout = (LayoutSample(0, 100, 50), LayoutSample(3, 100, 0), LayoutSample(4, 0, 0))
    memory = tuple(MemorySample(0, {}, {}, {"gpu:0": size}) for size in (5, 9, 7))
    values = measure(result("x", record("a", 1.0), layout=layout, memory=memory)).values
    assert values["padding_share"] == pytest.approx(150 / 400)
    assert values["peak_bytes.gpu:0"] == 9


def recorder() -> tuple[Recorder, VirtualClock]:
    clock = VirtualClock()
    trace = Trace("t", "", 0, (TraceRequest("a", INTERACTIVE, 1, 2, 0, at_s=0.0),))
    return Recorder(trace, clock), clock


def test_first_final_event_wins() -> None:
    r, clock = recorder()
    r.output("a", 1, "")
    clock.wait_until(1)
    r.output("a", 1, "x")
    r.ended("a", "canceled", "canceled_client")
    clock.wait_until(2)
    r.output("a", 1, "late")
    r.ended("a", "finished")
    (a,) = r.records
    assert (a.outcome, a.ended_s, a.first_text_s, a.output_tokens) == ("canceled", 1, 1, 2)


def test_layout_matches_the_worked_example() -> None:
    r, _ = recorder()
    rows = (RowShape(8192, 256), *[RowShape(512, 256)] * 3)
    r.layout([GroupShape(rows)], 256)
    r.layout([GroupShape(rows[:1]), GroupShape(rows[1:])], 256)
    one, two = r.layout_samples
    assert one.reserved == 4 * 8448
    assert one.padded / one.reserved == pytest.approx(0.682, abs=0.001)
    assert (two.reserved, two.padded) == (8448 + 3 * 768, 0)


def test_valid_comparison_pairs_runs() -> None:
    runs = [
        result("old", record("a", 2.0), run=0),
        result("new", record("a", 1.0), run=0),
        result("new", record("a", 3.0), run=1),
        result("old", record("a", 4.0), run=1),
    ]
    c = compare(runs, "new", "old")
    assert c.valid
    assert c.ratios["ttft_p95_s.interactive"].per_run == (0.5, 0.75)
    assert c.ratios["ttft_p95_s.interactive"].median == 0.625


@pytest.mark.parametrize(
    ("new", "problem"),
    [
        ([result("new", record("a", 0.1, "rejected"))], "1 requests did not finish"),
        ([result("new", replace(record("a", 0.1), output_tokens=1))], "not full length"),
        ([result("new", replace(record("a", 0.1), first_text_s=None))], "no text"),
        ([result("new", record("b", 0.1))], "different requests"),
        ([result("new", record("a", 0.1), prompt_digest="x")], "different prompts"),
        ([result("new", record("a", 0.1), error="OSError")], "the replay broke"),
        ([replace(result("new", record("a", 0.1)), simulated=True)], "simulated"),
        ([result("new", record("a", 0.1), run=1)], "same runs"),
        ([result("new", record("a", 0.1))] * 2, "used twice"),
        ([], "same runs"),
    ],
)
def test_invalid_comparison_gives_no_ratios(new: list[RunResult], problem: str) -> None:
    c = compare([result("old", record("a", 2.0)), *new], "new", "old")
    assert not c.valid and c.ratios == {}
    assert any(problem in p for p in c.problems)
