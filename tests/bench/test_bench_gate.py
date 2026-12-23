from dataclasses import replace

import pytest

from bench.builtin import BUILTIN
from bench.environment import Condition, Machine
from bench.gate import Criterion, G1Options, GateResult, Verdict, evaluate_g1
from bench.metrics import RunResult
from bench.report import Environment, ModelFacts, Report, build
from bench.runner import order
from bench.target import MemorySample, RequestRecord
from bench.trace import Trace, resolve
from engine_app.contracts.enums import ServiceClass

TARGETS = ("mlx_lm", "fifo", "engine")
WAIT = {"mlx_lm": 1.0, "fifo": 1.2, "engine": 0.8}
"""Seconds to first text. The engine is 20% and 33% better."""
PEAK = {"mlx_lm": 100, "fifo": 100, "engine": 80}
MACHINE = Machine("Darwin", "15", "arm64", "m", "p", 1, 1, "3.12", {})
OPTIONS = G1Options(on_reference=True)


def make(name: str, runs: int = 5, engine_wait: float = 0.8, engine_s: float = 10.0) -> Report:
    seen = {"review:first_chunk": 0.0}
    trace = resolve(BUILTIN[name](0, 1.0), "fifo", False, lambda _: seen)
    results = []
    for number, target in order(TARGETS, runs):
        wait = engine_wait if target == "engine" else WAIT[target]
        whole = engine_s if target == "engine" else 10.0
        results.append(perfect(trace, target, number, wait, whole))
    environment = Environment("", MACHINE, tuple(Condition() for _ in results))
    return build(trace, ModelFacts("mlx", "coder", "1"), results, environment)


def perfect(trace: Trace, target: str, run: int, wait: float, whole: float) -> RunResult:
    records = tuple(
        RequestRecord(
            r.id,
            r.service_class,
            r.prompt_tokens,
            r.max_output_tokens,
            scheduled_s=r.at_s or 0.0,
            first_text_s=(r.at_s or 0.0) + wait,
            ended_s=(r.at_s or 0.0) + whole,
            outcome="finished",
            output_tokens=r.max_output_tokens,
        )
        for r in trace.requests
    )
    memory = (MemorySample(0, {}, {}, {"unified": PEAK[target]}),)
    return RunResult(target, run, False, records, memory)


def change_run(report: Report, index: int, run: RunResult) -> Report:
    runs = [*report.runs[:index], run, *report.runs[index + 1 :]]
    return replace(report, runs=tuple(runs))


@pytest.fixture(scope="module")
def good() -> list[Report]:
    return [make("mixed"), make("uniform"), make("padding-heavy")]


def find(result: GateResult, name: str) -> Criterion:
    (found,) = [c for c in result.criteria if c.name == name]
    return found


def test_passes(good: list[Report]) -> None:
    result = evaluate_g1(good, OPTIONS)
    assert [c for c in result.criteria if c.verdict is not Verdict.PASS] == []
    assert result.verdict is Verdict.PASS


@pytest.mark.parametrize(
    ("bad", "name"),
    [
        (make("mixed", engine_wait=0.95), "first text, against control"),
        (make("mixed", engine_wait=0.95), "first text, against MLX-LM"),
        (make("mixed", engine_wait=2.1), "first text, absolute"),
        (make("mixed", engine_s=13.1), "review completion"),
        (make("uniform", engine_s=10.6), "uniform throughput, against fifo"),
        (make("uniform", engine_s=10.6), "uniform throughput, against mlx_lm"),
    ],
)
def test_fails(good: list[Report], bad: Report, name: str) -> None:
    others = [r for r in good if r.trace.name != bad.trace.name]
    result = evaluate_g1([bad, *others], OPTIONS)
    assert find(result, name).verdict is Verdict.FAIL
    assert result.verdict is Verdict.FAIL


def test_fails_on_too_little_memory_saved(good: list[Report]) -> None:
    padding = good[2]
    runs = tuple(
        replace(r, memory=(MemorySample(0, {}, {}, {"unified": 90}),))
        if r.target == "engine"
        else r
        for r in padding.runs
    )
    result = evaluate_g1([*good[:2], replace(padding, runs=runs)], OPTIONS)
    assert find(result, "padding-heavy peak memory").verdict is Verdict.FAIL


def engine_index(report: Report) -> int:
    return next(i for i, r in enumerate(report.runs) if r.target == "engine")


def test_rejecting_requests_cannot_win(good: list[Report]) -> None:
    mixed = good[0]
    i = engine_index(mixed)
    run = mixed.runs[i]
    first, second, *rest = run.requests
    assert second.service_class is ServiceClass.INTERACTIVE
    rejected = replace(second, outcome="rejected", first_text_s=second.scheduled_s)
    cheating = change_run(mixed, i, replace(run, requests=(first, rejected, *rest)))
    result = evaluate_g1([cheating, *good[1:]], OPTIONS)
    criterion = find(result, "first text, against control")
    assert criterion.verdict is Verdict.NOT_EVALUABLE
    assert "did not finish" in criterion.reason
    assert result.verdict is Verdict.NOT_EVALUABLE


def test_one_allocation_failure_fails_the_gate(good: list[Report]) -> None:
    uniform = good[1]
    i = engine_index(uniform)
    hurt = change_run(uniform, i, replace(uniform.runs[i], allocation_failures=1))
    result = evaluate_g1([good[0], hurt, good[2]], OPTIONS)
    assert find(result, "no allocation failure").verdict is Verdict.FAIL


def test_a_broken_run_cannot_prove_the_absence_of_failures(good: list[Report]) -> None:
    uniform = good[1]
    i = engine_index(uniform)
    hurt = change_run(uniform, i, replace(uniform.runs[i], error="process died"))
    result = evaluate_g1([good[0], hurt, good[2]], OPTIONS)
    assert find(result, "no allocation failure").verdict is Verdict.NOT_EVALUABLE


def test_not_evaluable_cases(good: list[Report]) -> None:
    mixed, uniform, padding = good
    simulated = replace(mixed, kind="simulated")
    fixed = sorted(mixed.runs, key=lambda r: (r.run, TARGETS.index(r.target)))
    cases = {
        "simulated": [simulated, uniform, padding],
        "runs": [make("mixed", runs=4), uniform, padding],
        "exactly one": [mixed, mixed, uniform, padding],
        "alternate": [replace(mixed, runs=tuple(fixed)), uniform, padding],
        "different models": [mixed, replace(uniform, model=ModelFacts("mlx", "x", "1")), padding],
    }
    for text, reports in cases.items():
        criterion = find(evaluate_g1(reports, OPTIONS), "first text, against control")
        assert criterion.verdict is Verdict.NOT_EVALUABLE
        assert text in criterion.reason
    assert evaluate_g1([], OPTIONS).verdict is Verdict.NOT_EVALUABLE


def test_absolute_limit_needs_the_reference_machine(good: list[Report]) -> None:
    result = evaluate_g1(good)
    assert find(result, "first text, absolute").verdict is Verdict.NOT_EVALUABLE
    assert result.verdict is Verdict.NOT_EVALUABLE
