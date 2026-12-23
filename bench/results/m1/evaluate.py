"""Checks gate G1 (PRD section 13) against raw records. It reports, the owner decides.

Run from the repository root: python -m bench.results.m1.evaluate FOLDER
Exit code: 0 pass, 1 fail, 2 incomplete. README.md explains every rule used here.
"""

import math
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from fractions import Fraction
from itertools import pairwise
from pathlib import Path

from engine_app.contracts.enums import ServiceClass

from .reader import read_result_set
from .records import Manifest, RequestRecord, ResultSet, Run, RunStatus, System, Trace

MIN_PAIRS = 5
MIN_INTERACTIVE = 100

MAX_FIRST_TEXT_VS_FIFO = Fraction(75, 100)
MAX_FIRST_TEXT_VS_MLX_LM = Fraction(90, 100)
MAX_REVIEW_VS_MLX_LM = Fraction(130, 100)
MIN_THROUGHPUT_RATIO = Fraction(95, 100)
MAX_PEAK_MEMORY_VS_FIFO = Fraction(85, 100)

REQUIRED_SYSTEMS: Mapping[Trace, tuple[System, ...]] = {
    Trace.MIXED: (System.ENGINE, System.FIFO, System.MLX_LM),
    Trace.UNIFORM: (System.ENGINE, System.FIFO, System.MLX_LM),
    Trace.PADDING_HEAVY: (System.ENGINE, System.FIFO),
}

type Number = Fraction | float
"""Exact, except for infinity, which stands for "never"."""


class Verdict(StrEnum):
    PASS = "pass"  # noqa: S105
    FAIL = "fail"
    INCOMPLETE = "incomplete"


@dataclass(frozen=True, slots=True)
class CriterionResult:
    id: str
    rule: str
    verdict: Verdict
    value: Number | None = None
    """Median over pairs, or the number of allocation failures."""
    pairs: tuple[tuple[int, Number], ...] = ()
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class GateReport:
    criteria: tuple[CriterionResult, ...]
    notes: tuple[str, ...]

    @property
    def verdict(self) -> Verdict:
        found = {result.verdict for result in self.criteria}
        for verdict in (Verdict.FAIL, Verdict.INCOMPLETE):
            if verdict in found:
                return verdict
        return Verdict.PASS if found else Verdict.INCOMPLETE


class Unusable(Exception):
    """This pair cannot support the criterion. The message says why."""


@dataclass(frozen=True, slots=True)
class _Value:
    plain: Number
    cautious: Number
    """The same value when failures of the baseline do not help the engine."""


@dataclass(frozen=True, slots=True)
class _Criterion:
    id: str
    rule: str
    trace: Trace
    baseline: System | None
    limit: Fraction
    at_most: bool
    measure: Callable[[Run, Run], _Value]
    """Compares the engine run with the baseline run. Without a baseline, both are the engine."""

    @property
    def worst(self) -> Number:
        return math.inf if self.at_most else Fraction(0)

    def met(self, value: Number) -> bool:
        return value <= self.limit if self.at_most else value >= self.limit


def p95(values: Iterable[Number]) -> Number:
    """Nearest rank: the value at position ceil(0.95 n) in ascending order, from 1."""
    ordered = sorted(values)
    if not ordered:
        raise ValueError("p95 of nothing")
    return ordered[(95 * len(ordered) + 99) // 100 - 1]


def median(values: Iterable[Number]) -> Number:
    """The middle value, or the mean of the two middle values."""
    ordered = sorted(values)
    if not ordered:
        raise ValueError("median of nothing")
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2


def _interactive(run: Run) -> list[RequestRecord]:
    return [r for r in run.requests if r.service_class is ServiceClass.INTERACTIVE]


def _time_to_first_text(request: RequestRecord) -> Number:
    """Infinite unless the request completed, so a failure can never look fast."""
    if not request.completed or request.first_text_us is None:
        return math.inf
    return Fraction(request.first_text_us - request.arrival_us)


def _ratio(engine: Number, baseline: Number) -> Number:
    if engine == math.inf:
        return math.inf
    if baseline == 0:
        raise Unusable("the baseline value is zero")
    return engine / baseline


def _first_text_ratio(engine: Run, baseline: Run) -> _Value:
    ours = p95(map(_time_to_first_text, _interactive(engine)))
    theirs = [_time_to_first_text(r) for r in _interactive(baseline)]
    finished = [value for value in theirs if value != math.inf]
    if not finished:
        raise Unusable(f"{baseline.system} answered no interactive request")
    return _Value(_ratio(ours, p95(theirs)), _ratio(ours, p95(finished)))


def _first_text_seconds(engine: Run, _: Run) -> _Value:
    value = p95(map(_time_to_first_text, _interactive(engine))) / 1_000_000
    return _Value(value, value)


def _review_ratio(engine: Run, baseline: Run) -> _Value:
    ours = [r for r in engine.requests if r.review]
    theirs = [r for r in baseline.requests if r.review]
    if not ours or not theirs:
        raise Unusable("no request is marked as a review")
    if not all(r.completed for r in theirs):
        raise Unusable(f"{baseline.system} did not complete every review")
    if not all(r.completed for r in ours):
        return _Value(math.inf, math.inf)
    # Both runs hold the same reviews, so the ratio of sums is the ratio of means.
    value = _ratio(
        Fraction(sum(r.end_us - r.arrival_us for r in ours)),
        Fraction(sum(r.end_us - r.arrival_us for r in theirs)),
    )
    return _Value(value, value)


def _tokens_per_us(run: Run) -> Fraction:
    start = min(r.arrival_us for r in run.requests)
    elapsed = max(r.end_us for r in run.requests) - start
    if elapsed == 0:
        raise Unusable(f"{run.system} took no time")
    return Fraction(sum(r.output_tokens for r in run.requests if r.completed), elapsed)


def _require_all_completed(baseline: Run) -> None:
    if not all(r.completed for r in baseline.requests):
        raise Unusable(f"{baseline.system} did not complete every request")


def _throughput_ratio(engine: Run, baseline: Run) -> _Value:
    _require_all_completed(baseline)
    value = _ratio(_tokens_per_us(engine), _tokens_per_us(baseline))
    return _Value(value, value)


def _peak_memory_ratio(engine: Run, baseline: Run) -> _Value:
    if engine.peak_gpu_bytes is None or baseline.peak_gpu_bytes is None:
        raise Unusable("peak GPU memory was not measured")
    _require_all_completed(baseline)
    if not all(r.completed for r in engine.requests):
        return _Value(math.inf, math.inf)  # Refusing work must not look like saving memory.
    value = _ratio(Fraction(engine.peak_gpu_bytes), Fraction(baseline.peak_gpu_bytes))
    return _Value(value, value)


def _comparisons(manifest: Manifest | None) -> tuple[_Criterion, ...]:
    limit = Fraction(manifest.first_text_limit_us if manifest else 2_000_000, 1_000_000)
    return (
        _Criterion(
            "first_text_vs_fifo",
            "mixed: p95 time to first text / control <= 0.75",
            Trace.MIXED,
            System.FIFO,
            MAX_FIRST_TEXT_VS_FIFO,
            True,
            _first_text_ratio,
        ),
        _Criterion(
            "first_text_vs_mlx_lm",
            "mixed: p95 time to first text / unmodified MLX-LM <= 0.90",
            Trace.MIXED,
            System.MLX_LM,
            MAX_FIRST_TEXT_VS_MLX_LM,
            True,
            _first_text_ratio,
        ),
        _Criterion(
            "first_text_absolute",
            f"mixed: p95 time to first text <= {float(limit):g} s",
            Trace.MIXED,
            None,
            limit,
            True,
            _first_text_seconds,
        ),
        _Criterion(
            "review_completion",
            "mixed: review completion time / unmodified MLX-LM <= 1.30",
            Trace.MIXED,
            System.MLX_LM,
            MAX_REVIEW_VS_MLX_LM,
            True,
            _review_ratio,
        ),
        _Criterion(
            "throughput_vs_fifo",
            "uniform: throughput / control >= 0.95",
            Trace.UNIFORM,
            System.FIFO,
            MIN_THROUGHPUT_RATIO,
            False,
            _throughput_ratio,
        ),
        _Criterion(
            "throughput_vs_mlx_lm",
            "uniform: throughput / unmodified MLX-LM >= 0.95",
            Trace.UNIFORM,
            System.MLX_LM,
            MIN_THROUGHPUT_RATIO,
            False,
            _throughput_ratio,
        ),
        _Criterion(
            "peak_memory",
            "padding_heavy: peak GPU memory / control <= 0.85",
            Trace.PADDING_HEAVY,
            System.FIFO,
            MAX_PEAK_MEMORY_VS_FIFO,
            True,
            _peak_memory_ratio,
        ),
    )


type _Pairs = dict[int, dict[System, Run]]


def _pairs(runs: Iterable[Run]) -> _Pairs:
    pairs: _Pairs = {}
    for run in runs:
        pairs.setdefault(run.pair, {})[run.system] = run
    return dict(sorted(pairs.items()))


def _set_problems(results: ResultSet) -> list[str]:
    """Rules about the whole result set."""
    problems = list(results.problems)
    if results.manifest is None and not problems:
        problems.append("there is no manifest")
    if len({r.environment for r in results.runs if r.status is not RunStatus.ABORTED}) > 1:
        problems.append("machine, OS, power mode or versions differ between runs")
    return problems


def _trace_problems(trace: Trace, runs: Sequence[Run]) -> list[str]:
    """Benchmark rules for one trace."""
    if not runs:
        return [f"{trace}: no runs"]
    problems = []
    if len({(r.pair, r.system) for r in runs}) != len(runs):
        problems.append(f"{trace}: the same pair and system appear twice")
    pairs = _pairs(runs)
    missing = sorted(set(range(1, max(pairs) + 1)) - set(pairs))
    if missing:
        problems.append(f"{trace}: no record for pairs {missing}. Failed runs must be kept")
    kept = [r for r in runs if r.status is not RunStatus.ABORTED]
    if len({r.model for r in kept}) > 1:
        problems.append(f"{trace}: runs use different models")
    budgets = {r.budget_bytes for r in kept if r.system is not System.MLX_LM}
    if None in budgets or len(budgets) > 1:
        problems.append(f"{trace}: engine and control need one recorded, equal memory budget")
    problems += _order_problems(trace, pairs)
    return problems


def _order_problems(trace: Trace, pairs: _Pairs) -> list[str]:
    """In consecutive full pairs, the engine must swap sides with every baseline."""
    needed = REQUIRED_SYSTEMS[trace]
    full = [(n, pair) for n, pair in pairs.items() if all(s in pair for s in needed)]
    problems = []
    for number, pair in full:
        if len({pair[s].started_at for s in needed}) != len(needed):
            problems.append(f"{trace}: runs of pair {number} have the same start time")
    for (first, before), (second, after) in pairwise(full):
        if max(before[s].started_at for s in needed) >= min(after[s].started_at for s in needed):
            problems.append(f"{trace}: pairs {first} and {second} overlap or are out of order")
        for baseline in needed[1:]:
            led = [
                pair[System.ENGINE].started_at < pair[baseline].started_at
                for pair in (before, after)
            ]
            if led[0] == led[1]:
                problems.append(
                    f"{trace}: pairs {first} and {second} ran engine and {baseline} "
                    "in the same order"
                )
    return problems


def _confirmation_problems(results: ResultSet) -> list[str]:
    manifest = results.manifest
    if manifest is None:
        return []
    if manifest.limit_confirmed_by is None or manifest.limit_confirmed_at is None:
        return ["the owner has not confirmed the absolute limit"]
    if any(r.started_at <= manifest.limit_confirmed_at for r in results.runs):
        return ["the absolute limit was confirmed after a run had started"]
    return []


def _check_run(run: Run) -> None:
    if len(run.requests) != run.planned_requests:
        raise Unusable(
            f"{run.system} recorded {len(run.requests)} of {run.planned_requests} requests"
        )
    count = len(_interactive(run))
    if count < MIN_INTERACTIVE:
        raise Unusable(f"{run.system} has {count} interactive requests, needs {MIN_INTERACTIVE}")


def _measure_pair(
    criterion: _Criterion, pair: Mapping[System, Run], manifest: Manifest | None
) -> tuple[_Value, bool]:
    """The value, and whether every run behind it completed."""
    engine = pair.get(System.ENGINE)
    if engine is None:
        raise Unusable("engine run is missing")
    if engine.status is RunStatus.ABORTED:
        raise Unusable("engine run was aborted")
    if criterion.baseline is None and manifest is not None:
        if engine.environment.machine != manifest.reference_machine:
            raise Unusable("not the reference machine")
        if engine.model != manifest.default_model:
            raise Unusable("not the default model")
    if engine.status is RunStatus.FAILED:
        return _Value(criterion.worst, criterion.worst), False
    _check_run(engine)
    if criterion.baseline is None:
        return criterion.measure(engine, engine), True
    baseline = pair.get(criterion.baseline)
    if baseline is None:
        raise Unusable(f"{criterion.baseline} run is missing")
    if baseline.status is not RunStatus.COMPLETED:
        raise Unusable(f"{criterion.baseline} run {baseline.status}")
    _check_run(baseline)
    if {r.plan for r in engine.requests} != {r.plan for r in baseline.requests}:
        raise Unusable(f"engine and {criterion.baseline} did not replay the same requests")
    return criterion.measure(engine, baseline), True


def _compare(
    criterion: _Criterion,
    runs: Sequence[Run],
    blockers: Sequence[str],
    manifest: Manifest | None,
) -> CriterionResult:
    values: list[tuple[int, _Value]] = []
    reasons = list(blockers)
    completed = 0
    for number, pair in _pairs(runs).items():
        try:
            value, clean = _measure_pair(criterion, pair, manifest)
        except Unusable as why:
            reasons.append(f"pair {number} not used: {why}")
            continue
        values.append((number, value))
        completed += clean
        if not clean:
            reasons.append(f"pair {number}: the engine run failed and counts as the worst value")
    plain = median(v.plain for _, v in values) if values else None
    verdict = Verdict.INCOMPLETE
    if len(values) < MIN_PAIRS:
        reasons.append(f"{len(values)} usable pairs, needs {MIN_PAIRS}")
    elif plain is not None and not blockers:
        if not criterion.met(plain):
            verdict = Verdict.FAIL
        elif completed < MIN_PAIRS:
            reasons.append(f"{completed} pairs completed, needs {MIN_PAIRS}")
        elif not criterion.met(median(v.cautious for _, v in values)):
            reasons.append(f"holds only because {criterion.baseline} requests failed")
        else:
            verdict = Verdict.PASS
    return CriterionResult(
        criterion.id,
        criterion.rule,
        verdict,
        plain,
        tuple((number, v.plain) for number, v in values),
        tuple(reasons),
    )


def _allocation(results: ResultSet, blockers: Sequence[str]) -> CriterionResult:
    """One observed failure is enough to fail, whatever else is missing."""
    engine = [r for r in results.runs if r.system is System.ENGINE]
    total = sum(r.allocation_failures or 0 for r in engine)
    reasons = list(blockers)
    for run in engine:
        if run.allocation_failures is None:
            if run.status is RunStatus.ABORTED:
                continue  # A power cut may lose the count. The run stays in the notes.
            reasons.append(f"{run.source}: allocation failures were not recorded")
        elif run.allocation_failures:
            reasons.append(f"{run.source}: {run.allocation_failures} allocation failures")
    for trace in Trace:
        done = sum(r.trace is trace and r.status is RunStatus.COMPLETED for r in engine)
        if done < MIN_PAIRS:
            reasons.append(f"{trace}: {done} completed engine runs, needs {MIN_PAIRS}")
    verdict = Verdict.FAIL if total else Verdict.INCOMPLETE if reasons else Verdict.PASS
    return CriterionResult(
        "allocation_failures",
        "all traces: no allocation failure in any engine run",
        verdict,
        Fraction(total),
        reasons=tuple(reasons),
    )


def _notes(runs: Iterable[Run]) -> list[str]:
    notes = []
    for run in runs:
        if run.status is not RunStatus.COMPLETED:
            notes.append(f"{run.source}: {run.system} run {run.status}: {run.status_reason}")
        lost = sum(not r.completed for r in run.requests)
        if lost:
            notes.append(f"{run.source}: {lost} of {len(run.requests)} requests did not complete")
        if run.allocation_failures and run.system is not System.ENGINE:
            notes.append(
                f"{run.source}: {run.allocation_failures} {run.system} allocation failures"
            )
    return notes


def evaluate(results: ResultSet) -> GateReport:
    shared = _set_problems(results)
    by_trace = {trace: [r for r in results.runs if r.trace is trace] for trace in Trace}
    rules = {trace: _trace_problems(trace, runs) for trace, runs in by_trace.items()}
    criteria = []
    for criterion in _comparisons(results.manifest):
        blockers = shared + rules[criterion.trace]
        if criterion.baseline is None:
            blockers += _confirmation_problems(results)
        criteria.append(_compare(criterion, by_trace[criterion.trace], blockers, results.manifest))
    every_rule = shared + [problem for trace in Trace for problem in rules[trace]]
    criteria.append(_allocation(results, every_rule))
    return GateReport(tuple(criteria), tuple(_notes(results.runs)))


def _show(value: Number) -> str:
    return f"{float(value):.4f}"


def render(report: GateReport) -> str:
    lines = [f"G1 check: {report.verdict.value.upper()}", ""]
    for result in report.criteria:
        lines.append(f"[{result.verdict.value}] {result.id}: {result.rule}")
        if result.id == "allocation_failures":
            lines.append(f"    observed: {result.value}")
        elif result.value is not None:
            pairs = ", ".join(f"{number}={_show(value)}" for number, value in result.pairs)
            lines.append(f"    median {_show(result.value)}, by pair: {pairs}")
        lines += [f"    - {reason}" for reason in result.reasons]
    if report.notes:
        lines += ["", "Failed runs and requests:", *(f"- {note}" for note in report.notes)]
    lines += ["", "This is a check, not the decision. Record that in docs/adr/0010-g1-decision.md."]
    return "\n".join(lines)


def main(arguments: Sequence[str]) -> int:
    if len(arguments) != 1:
        print("usage: python -m bench.results.m1.evaluate FOLDER", file=sys.stderr)
        return 2
    report = evaluate(read_result_set(Path(arguments[0])))
    # Records are free text, and a Windows console may not be able to print all of it.
    print(render(report).encode("ascii", "backslashreplace").decode("ascii"))
    return {Verdict.PASS: 0, Verdict.FAIL: 1, Verdict.INCOMPLETE: 2}[report.verdict]


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
