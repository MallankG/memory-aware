"""Gate G1 from PRD section 13.

Each criterion passes, fails, or cannot be evaluated. Ratios are the median over paired runs.
Everything is computed again from the raw runs, never from the stored summary.

    python -m bench.gate --reference --limit-confirmed 2000-01-31T09:00:00Z REPORT REPORT REPORT
"""

import argparse
import itertools
import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Literal

from .compare import compare
from .environment import UNKNOWN
from .metrics import RunResult, measure
from .report import Report, load


class Verdict(StrEnum):
    PASS = "pass"  # noqa: S105 - a verdict, not a password
    FAIL = "fail"
    NOT_EVALUABLE = "not evaluable"


@dataclass(frozen=True, slots=True)
class Criterion:
    name: str
    verdict: Verdict
    reason: str
    value: float | None = None
    limit: float | None = None


@dataclass(frozen=True, slots=True)
class GateResult:
    verdict: Verdict
    """Fail if anything fails, otherwise pass only if everything passes."""
    criteria: tuple[Criterion, ...]


@dataclass(frozen=True, slots=True)
class G1Options:
    candidate: str = "engine"
    control: str = "fifo"
    unmodified: str = "mlx_lm"
    first_text_limit_s: float = 5.0
    limit_confirmed_at: datetime | None = None
    """When the owner confirmed that limit. It must be before any result existed."""
    on_reference: bool = False
    """The owner's statement that this is the reference Mac. The report cannot prove which."""
    default_model: str = "files-d0d28795e667bd3e"
    """`runner.model_revision` of the default 7B model at the MLX revision in PRD section 7."""
    min_runs: int = 5
    min_interactive: int = 100


MIXED = "mixed-reviews"
"""It replaced the trace `mixed` after the first result, see docs/adr/0010-g1-decision.md."""
_TTFT = "ttft_p95_s.interactive"


def evaluate_g1(reports: Sequence[Report], options: G1Options | None = None) -> GateResult:
    o = options or G1Options()
    criteria = [
        _ratio(reports, o, "first text, against control", MIXED, o.control, _TTFT, "<=", 0.75),
        _ratio(reports, o, "first text, against MLX-LM", MIXED, o.unmodified, _TTFT, "<=", 0.90),
        _absolute(reports, o),
        _ratio(
            reports,
            o,
            "review completion",
            MIXED,
            o.unmodified,
            "completion_s.background",
            "<=",
            1.3,
        ),
    ]
    for baseline in (o.control, o.unmodified):
        name = f"uniform throughput, against {baseline}"
        criteria.append(
            _ratio(reports, o, name, "uniform", baseline, "output_tokens_per_s", ">=", 0.95)
        )
    criteria.append(_peak(reports, o))
    criteria.append(_allocations(reports, o))
    verdicts = {c.verdict for c in criteria}
    if Verdict.FAIL in verdicts:
        overall = Verdict.FAIL
    elif verdicts == {Verdict.PASS}:
        overall = Verdict.PASS
    else:
        overall = Verdict.NOT_EVALUABLE
    return GateResult(overall, tuple(criteria))


def _find(
    reports: Sequence[Report], trace: str, targets: Sequence[str], o: G1Options
) -> Report | str:
    """The one report for a trace, or why it cannot be used."""
    found = [r for r in reports if r.trace.name == trace]
    if len(found) != 1:
        return f"needs exactly one report for the {trace} trace, got {len(found)}"
    (report,) = found
    if report.kind != "measured" or any(r.simulated for r in report.runs):
        return "simulated results cannot pass or fail a gate"
    if any(r.model != report.model for r in reports):
        return "the reports use different models"
    if problem := _condition_problem(reports):
        return problem
    for target in targets:
        numbers = sorted(r.run for r in report.runs if r.target == target)
        if len(numbers) < o.min_runs:
            return f"{target} has {len(numbers)} runs on {trace}, needs {o.min_runs}"
        if numbers != list(range(len(numbers))):
            return f"a run of {target} on {trace} is missing or used twice"
    if trace == MIXED:
        questions = sum(r.service_class == "interactive" for r in report.trace.requests)
        if questions < o.min_interactive:
            return f"the trace has {questions} interactive requests, needs {o.min_interactive}"
    return report


def _condition_problem(reports: Sequence[Report]) -> str:
    """The benchmark rules ask for these facts, and pairs only mean something if they match."""
    environments = [r.environment for r in reports]
    if any(e.machine != environments[0].machine for e in environments):
        return "the reports come from different machines, systems or versions"
    codes = {e.code for e in environments}
    if len(codes) > 1:
        return "the reports come from different commits"
    if any(code == UNKNOWN or code.endswith("-dirty") for code in codes):
        return "the code was not a clean commit"
    power = {(c.power_mode, c.power_source) for e in environments for c in e.conditions}
    if len(power) > 1:
        return "the power mode or source changed"
    if not power or any(mode == UNKNOWN for mode, _ in power):
        return "the power mode was not recorded"
    return ""


def _budgets(run: RunResult) -> dict[str, object]:
    return {k: v for k, v in run.settings.items() if k.startswith("budget_bytes.")}


def _paired(
    reports: Sequence[Report], trace: str, baseline: str, o: G1Options
) -> dict[str, float] | str:
    """Median ratios of a valid comparison, or why there is none."""
    report = _find(reports, trace, (o.candidate, baseline), o)
    if isinstance(report, str):
        return report
    order = [r.target for r in report.runs if r.target in (o.candidate, baseline)]
    leaders = order[::2]
    if any(a == b for a, b in itertools.pairwise(leaders)):
        return "the run order did not alternate"
    result = compare(report.runs, o.candidate, baseline)
    if not result.valid:
        return f"invalid comparison: {'; '.join(result.problems)}"
    if baseline == o.control:
        budgets = [_budgets(r) for r in report.runs if r.target in (o.candidate, baseline)]
        if not budgets[0] or any(b != budgets[0] for b in budgets):
            return "engine and control need the same recorded memory budget"
    return {name: ratio.median for name, ratio in result.ratios.items()}


def _judge(name: str, value: float, sign: Literal["<=", ">="], limit: float) -> Criterion:
    # Dividing times leaves tiny rounding errors. A value exactly at the limit must pass.
    value = round(value, 9)
    ok = value <= limit if sign == "<=" else value >= limit
    verdict = Verdict.PASS if ok else Verdict.FAIL
    return Criterion(name, verdict, f"{value:.3f}, must be {sign} {limit}", value, limit)


def _skip(name: str, reason: str) -> Criterion:
    return Criterion(name, Verdict.NOT_EVALUABLE, reason)


def _ratio(
    reports: Sequence[Report],
    o: G1Options,
    name: str,
    trace: str,
    baseline: str,
    metric: str,
    sign: Literal["<=", ">="],
    limit: float,
) -> Criterion:
    ratios = _paired(reports, trace, baseline, o)
    if isinstance(ratios, str):
        return _skip(name, ratios)
    if metric not in ratios:
        return _skip(name, f"{metric} was not measured in every run")
    return _judge(name, ratios[metric], sign, limit)


def _absolute(reports: Sequence[Report], o: G1Options) -> Criterion:
    name = "first text, absolute"
    if not o.on_reference:
        return _skip(name, "needs the default model on the reference Mac")
    if o.limit_confirmed_at is None:
        return _skip(name, "the owner has not confirmed the limit")
    report = _find(reports, MIXED, (o.candidate,), o)
    if isinstance(report, str):
        return _skip(name, report)
    machine = report.environment.machine
    if (machine.system, machine.architecture) != ("Darwin", "arm64"):
        return _skip(name, "not measured on a Mac with Apple silicon")
    if (report.model.backend, report.model.revision) != ("mlx", o.default_model):
        return _skip(name, "not measured with the default model")
    created = min(datetime.fromisoformat(r.environment.created_at) for r in reports)
    if created <= o.limit_confirmed_at:
        return _skip(name, "the limit was confirmed after results existed")
    if any(r.error for r in report.runs if r.target == o.candidate):
        return _skip(name, "a run broke")
    values = [measure(r).values[_TTFT] for r in report.runs if r.target == o.candidate]
    known = [v for v in values if v is not None]
    if len(known) != len(values):
        return _skip(name, "too many interactive requests did not finish")
    return _judge(name, statistics.median(known), "<=", o.first_text_limit_s)


def _peak(reports: Sequence[Report], o: G1Options) -> Criterion:
    name = "padding-heavy peak memory"
    ratios = _paired(reports, "padding-heavy", o.control, o)
    if isinstance(ratios, str):
        return _skip(name, ratios)
    peaks = [value for metric, value in ratios.items() if metric.startswith("peak_bytes.")]
    if not peaks:
        return _skip(name, "peak memory was not measured in every run")
    return _judge(name, max(peaks), "<=", 0.85)


def _allocations(reports: Sequence[Report], o: G1Options) -> Criterion:
    name = "no allocation failure"
    # A failure counts even in a set of reports that is otherwise incomplete.
    count = sum(
        r.allocation_failures
        for report in reports
        if report.kind == "measured"
        for r in report.runs
        if r.target == o.candidate
    )
    if count:
        return Criterion(name, Verdict.FAIL, f"{count} allocation failures", count, 0)
    for trace in (MIXED, "uniform", "padding-heavy"):
        report = _find(reports, trace, (o.candidate,), o)
        if isinstance(report, str):
            return _skip(name, report)
        if any(r.error for r in report.runs if r.target == o.candidate):
            return _skip(name, f"a run on {trace} broke, so a failure cannot be ruled out")
    return Criterion(name, Verdict.PASS, "none in any run", 0, 0)


def _moment(text: str) -> datetime:
    value = datetime.fromisoformat(text)
    if value.utcoffset() is None:
        raise ValueError("needs a UTC offset")
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate gate G1 from benchmark reports.")
    parser.add_argument("reports", nargs="+", type=Path)
    parser.add_argument("--candidate", default="engine")
    parser.add_argument("--first-text-limit", type=float, default=5.0)
    parser.add_argument(
        "--reference", action="store_true", help="default model on the reference Mac"
    )
    parser.add_argument(
        "--limit-confirmed",
        type=_moment,
        metavar="TIME",
        help="when the owner confirmed the limit, such as 2000-01-31T09:00:00Z",
    )
    args = parser.parse_args()
    options = G1Options(
        candidate=args.candidate,
        first_text_limit_s=args.first_text_limit,
        limit_confirmed_at=args.limit_confirmed,
        on_reference=args.reference,
    )
    result = evaluate_g1([load(path) for path in args.reports], options)
    for c in result.criteria:
        print(f"{c.verdict.value:14} {c.name}: {c.reason}")
    print(f"\nG1: {result.verdict.value}")
    raise SystemExit(0 if result.verdict is Verdict.PASS else 1)


if __name__ == "__main__":
    main()
