import sys
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from bench.builtin import BUILTIN
from bench.environment import Condition, Machine
from bench.gate import Criterion, G1Options, GateResult, Verdict, evaluate_g1, main
from bench.metrics import RunResult
from bench.report import Environment, ModelFacts, Report, build, write
from bench.runner import benchmark, order
from bench.target import MemorySample, RequestRecord
from bench.targets import Spec
from bench.trace import Trace, resolve
from engine_app.contracts.enums import ServiceClass

TARGETS = ("mlx_lm", "fifo", "engine")
WAIT = {"mlx_lm": 1.0, "fifo": 1.2, "engine": 0.8}
"""Seconds to first text. The engine is 20% and 33% better."""
PEAK = {"mlx_lm": 100, "fifo": 100, "engine": 80}
MACHINE = Machine("Darwin", "15", "arm64", "m", "p", 1, 1, "3.12", {})
OPTIONS = G1Options(on_reference=True, limit_confirmed_at=datetime(2000, 1, 1, tzinfo=UTC))


def make(name: str, runs: int = 5, engine_wait: float = 0.8, engine_s: float = 10.0) -> Report:
    seen = {"review:first_chunk": 0.0}
    trace = resolve(BUILTIN[name](0, 1.0), "fifo", False, lambda _: seen)
    results = []
    for number, target in order(TARGETS, runs):
        wait = engine_wait if target == "engine" else WAIT[target]
        whole = engine_s if target == "engine" else 10.0
        results.append(perfect(trace, target, number, wait, whole))
    conditions = tuple(Condition("normal", "mains") for _ in results)
    environment = Environment("2000-01-02T00:00:00+00:00", MACHINE, conditions, "a" * 40)
    model = ModelFacts("mlx", "coder", G1Options().default_model)
    return build(trace, model, results, environment)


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
    settings = {} if target == "mlx_lm" else {"budget_bytes.unified": 1000}
    return RunResult(target, run, False, records, memory, settings=settings)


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
        (make("mixed", engine_wait=5.1), "first text, absolute"),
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


@pytest.mark.parametrize(
    ("name", "criterion", "key", "limit"),
    [
        ("mixed", "first text, against control", "engine_wait", 0.9),
        ("mixed", "first text, against MLX-LM", "engine_wait", 0.9),
        ("mixed", "first text, absolute", "engine_wait", 5.0),
        ("mixed", "review completion", "engine_s", 13.0),
        ("uniform", "uniform throughput, against fifo", "engine_s", 10 / 0.95),
        ("uniform", "uniform throughput, against mlx_lm", "engine_s", 10 / 0.95),
    ],
)
def test_a_value_exactly_at_the_limit_passes(
    name: str, criterion: str, key: str, limit: float
) -> None:
    for value, expected in ((limit, Verdict.PASS), (limit + 0.0001, Verdict.FAIL)):
        engine: dict[str, Any] = {key: value}
        assert find(evaluate_g1([make(name, **engine)], OPTIONS), criterion).verdict is expected


def change_engine(report: Report, **values: Any) -> Report:
    runs = (replace(r, **values) if r.target == "engine" else r for r in report.runs)
    return replace(report, runs=tuple(runs))


def surroundings(report: Report, **values: Any) -> Report:
    return replace(report, environment=replace(report.environment, **values))


@pytest.mark.parametrize(("peak", "expected"), [(85, Verdict.PASS), (86, Verdict.FAIL)])
def test_peak_memory_limit(good: list[Report], peak: int, expected: Verdict) -> None:
    memory = (MemorySample(0, {}, {}, {"unified": peak}),)
    result = evaluate_g1([change_engine(good[2], memory=memory)], OPTIONS)
    assert find(result, "padding-heavy peak memory").verdict is expected


def first_condition(mode: str, source: str) -> Callable[[Report], Report]:
    def change(report: Report) -> Report:
        rest = report.environment.conditions[1:]
        return surroundings(report, conditions=(Condition(mode, source), *rest))

    return change


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (lambda r: surroundings(r, machine=replace(MACHINE, model="other")), "different machines"),
        (lambda r: surroundings(r, machine=replace(MACHINE, system_version="16")), "systems"),
        (lambda r: surroundings(r, machine=replace(MACHINE, packages={"mlx": "0"})), "versions"),
        (lambda r: surroundings(r, code="b" * 40), "different commits"),
        (first_condition("low power", "mains"), "power mode or source changed"),
        (first_condition("normal", "battery"), "power mode or source changed"),
    ],
)
def test_conditions_must_not_change(
    good: list[Report], change: Callable[[Report], Report], reason: str
) -> None:
    result = evaluate_g1([good[0], change(good[1]), good[2]], OPTIONS)
    assert result.verdict is Verdict.NOT_EVALUABLE
    for name in ("first text, against control", "first text, absolute", "no allocation failure"):
        assert reason in find(result, name).reason


@pytest.mark.parametrize(
    ("values", "reason"),
    [
        ({"code": "unknown"}, "clean commit"),
        ({"code": f"{'a' * 40}-dirty"}, "clean commit"),
        ({"conditions": (Condition(),)}, "power mode was not recorded"),
        ({"conditions": ()}, "power mode was not recorded"),
    ],
)
def test_conditions_must_be_recorded(
    good: list[Report], values: dict[str, Any], reason: str
) -> None:
    result = evaluate_g1([surroundings(r, **values) for r in good], OPTIONS)
    assert {c.verdict for c in result.criteria} == {Verdict.NOT_EVALUABLE}
    assert all(reason in c.reason for c in result.criteria)


def test_a_dropped_pair_is_noticed(good: list[Report]) -> None:
    six = make("mixed", runs=6)
    dropped = replace(six, runs=tuple(r for r in six.runs if r.run != 0))
    result = evaluate_g1([dropped, *good[1:]], OPTIONS)
    for name in ("first text, against control", "first text, absolute", "no allocation failure"):
        assert find(result, name).verdict is Verdict.NOT_EVALUABLE
        assert "missing or used twice" in find(result, name).reason


@pytest.mark.parametrize("settings", [{}, {"budget_bytes.unified": 999}])
def test_engine_and_control_need_the_same_budget(
    good: list[Report], settings: dict[str, int]
) -> None:
    result = evaluate_g1([*good[:2], change_engine(good[2], settings=settings)], OPTIONS)
    criterion = find(result, "padding-heavy peak memory")
    assert criterion.verdict is Verdict.NOT_EVALUABLE
    assert "same recorded memory budget" in criterion.reason


def test_refused_work_is_not_a_memory_saving(good: list[Report]) -> None:
    padding = good[2]
    i = engine_index(padding)
    first, *rest = padding.runs[i].requests
    run = replace(padding.runs[i], requests=(replace(first, outcome="rejected"), *rest))
    result = evaluate_g1([*good[:2], change_run(padding, i, run)], OPTIONS)
    assert find(result, "padding-heavy peak memory").verdict is Verdict.NOT_EVALUABLE


def test_a_late_crash_does_not_pass_the_absolute_limit(good: list[Report]) -> None:
    mixed = good[0]
    i = engine_index(mixed)
    crashed = change_run(mixed, i, replace(mixed.runs[i], error="process died"))
    result = evaluate_g1([crashed, *good[1:]], OPTIONS)
    assert find(result, "first text, absolute").reason == "a run broke"
    assert result.verdict is Verdict.NOT_EVALUABLE


def test_the_absolute_limit_must_be_confirmed_before_any_result(good: list[Report]) -> None:
    created = datetime.fromisoformat(good[0].environment.created_at)
    for moment, reason in ((None, "not confirmed"), (created, "after results existed")):
        result = evaluate_g1(good, replace(OPTIONS, limit_confirmed_at=moment))
        assert reason in find(result, "first text, absolute").reason
        assert result.verdict is Verdict.NOT_EVALUABLE


def test_another_model_or_system_cannot_satisfy_the_gate(good: list[Report]) -> None:
    linux = [surroundings(r, machine=replace(MACHINE, system="Linux")) for r in good]
    tiny = [replace(r, model=ModelFacts("mlx", "coder", "files-0")) for r in good]
    for reports, reason in ((linux, "Apple silicon"), (tiny, "default model")):
        result = evaluate_g1(reports, OPTIONS)
        assert reason in find(result, "first text, absolute").reason
        assert result.verdict is Verdict.NOT_EVALUABLE


def test_the_command_refuses_simulated_reports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    paths = []
    for name in ("mixed", "uniform", "padding-heavy"):
        report = benchmark(BUILTIN[name](0, 1.0), ["fifo"], Spec("fifo"), 1)
        paths.append(str(write(report, tmp_path)[0]))
    options = ["--candidate", "fifo", "--reference", "--limit-confirmed", "2000-01-01T00:00:00Z"]
    monkeypatch.setattr(sys, "argv", ["gate", *options, *paths])
    with pytest.raises(SystemExit) as stopped:
        main()
    assert stopped.value.code == 1
    printed = capsys.readouterr().out
    assert "simulated results cannot pass or fail a gate" in printed
    assert "G1: not evaluable" in printed


def test_the_confirmation_time_needs_an_offset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["gate", "--limit-confirmed", "2000-01-01T00:00:00", "x"])
    with pytest.raises(SystemExit) as stopped:
        main()
    assert stopped.value.code == 2
