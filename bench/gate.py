"""Gate G1 from PRD section 13.

Each criterion passes, fails, or cannot be evaluated. Ratios are the median over paired runs.
Everything is computed again from the raw runs, never from the stored summary.

    python -m bench.gate --reference mixed.json uniform.json padding.json
"""

import argparse
import itertools
import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Literal

from .compare import compare
from .metrics import measure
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
    first_text_limit_s: float = 2.0
    """Confirm at the start of WP-08, before looking at results."""
    on_reference: bool = False
    """True only for the default model on the reference Mac. The report cannot prove this."""
    min_runs: int = 5
    min_interactive: int = 100


_TTFT = "ttft_p95_s.interactive"


def evaluate_g1(reports: Sequence[Report], options: G1Options | None = None) -> GateResult:
    o = options or G1Options()
    criteria = [
        _ratio(reports, o, "first text, against control", "mixed", o.control, _TTFT, "<=", 0.75),
        _ratio(reports, o, "first text, against MLX-LM", "mixed", o.unmodified, _TTFT, "<=", 0.90),
        _absolute(reports, o),
        _ratio(
            reports,
            o,
            "review completion",
            "mixed",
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
    for target in targets:
        runs = [r for r in report.runs if r.target == target]
        if len(runs) < o.min_runs:
            return f"{target} has {len(runs)} runs on {trace}, needs {o.min_runs}"
    if trace == "mixed":
        questions = sum(r.service_class == "interactive" for r in report.trace.requests)
        if questions < o.min_interactive:
            return f"the trace has {questions} interactive requests, needs {o.min_interactive}"
    return report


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
    return {name: ratio.median for name, ratio in result.ratios.items()}


def _judge(name: str, value: float, sign: Literal["<=", ">="], limit: float) -> Criterion:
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
    report = _find(reports, "mixed", (o.candidate,), o)
    if isinstance(report, str):
        return _skip(name, report)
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
    for trace in ("mixed", "uniform", "padding-heavy"):
        report = _find(reports, trace, (o.candidate,), o)
        if isinstance(report, str):
            return _skip(name, report)
        if any(r.error for r in report.runs if r.target == o.candidate):
            return _skip(name, f"a run on {trace} broke, so a failure cannot be ruled out")
    return Criterion(name, Verdict.PASS, "none in any run", 0, 0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate gate G1 from benchmark reports.")
    parser.add_argument("reports", nargs="+", type=Path)
    parser.add_argument("--candidate", default="engine")
    parser.add_argument("--first-text-limit", type=float, default=2.0)
    parser.add_argument(
        "--reference", action="store_true", help="default model on the reference Mac"
    )
    args = parser.parse_args()
    options = G1Options(
        candidate=args.candidate,
        first_text_limit_s=args.first_text_limit,
        on_reference=args.reference,
    )
    result = evaluate_g1([load(path) for path in args.reports], options)
    for c in result.criteria:
        print(f"{c.verdict.value:14} {c.name}: {c.reason}")
    print(f"\nG1: {result.verdict.value}")
    raise SystemExit(0 if result.verdict is Verdict.PASS else 1)


if __name__ == "__main__":
    main()
