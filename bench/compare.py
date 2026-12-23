"""Paired comparison of two systems that replayed the same trace."""

import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from .metrics import RunResult, measure


@dataclass(frozen=True, slots=True)
class Ratio:
    """Candidate divided by baseline."""

    per_run: tuple[float, ...]
    median: float


@dataclass(frozen=True, slots=True)
class Comparison:
    candidate: str
    baseline: str
    valid: bool
    problems: tuple[str, ...]
    ratios: Mapping[str, Ratio]
    """Empty when the comparison is not valid, so nobody can quote it."""


def compare(runs: Sequence[RunResult], candidate: str, baseline: str) -> Comparison:
    """Pair runs by number. Any request that either side did not finish makes this invalid."""
    left = {r.run: r for r in runs if r.target == candidate}
    right = {r.run: r for r in runs if r.target == baseline}
    problems: list[str] = []
    if not left or left.keys() != right.keys():
        problems.append("the two systems do not have the same runs")
    if len(left) + len(right) != sum(r.target in (candidate, baseline) for r in runs):
        problems.append("a run number is used twice")
    for number in sorted(left.keys() & right.keys()):
        problems += _pair_problems(left[number], right[number])
    ratios: dict[str, Ratio] = {}
    if not problems:
        pairs = [(measure(left[n]).values, measure(right[n]).values) for n in sorted(left)]
        for name in pairs[0][0]:
            divided = [_divide(a.get(name), b.get(name)) for a, b in pairs]
            known = tuple(d for d in divided if d is not None)
            if len(known) == len(pairs):
                ratios[name] = Ratio(known, statistics.median(known))
    return Comparison(candidate, baseline, not problems, tuple(problems), ratios)


def drift(runs: Sequence[RunResult], target: str) -> dict[str, float]:
    """Later runs of one system divided by its earlier ones, to show heat or other slow change.

    Compares the medians of the two halves. With an odd number of runs the middle one is left out.
    """
    values = [measure(r).values for r in sorted(runs, key=lambda r: r.run) if r.target == target]
    half = len(values) // 2
    result: dict[str, float] = {}
    for name in values[0] if half else ():
        known = [v for row in values if (v := row.get(name)) is not None]
        if len(known) == len(values):
            early, late = statistics.median(known[:half]), statistics.median(known[-half:])
            if early:
                result[name] = late / early
    return result


def _divide(a: float | None, b: float | None) -> float | None:
    return None if a is None or not b else a / b


def _pair_problems(a: RunResult, b: RunResult) -> list[str]:
    problems = [p for result in (a, b) for p in _run_problems(result)]
    if a.simulated != b.simulated:
        problems.append(f"run {a.run}: simulated and measured time cannot be compared")
    if _work(a) != _work(b):
        problems.append(f"run {a.run}: the systems replayed different requests")
    if a.prompt_digest != b.prompt_digest:
        problems.append(f"run {a.run}: the systems read different prompts")
    return problems


def _work(result: RunResult) -> list[tuple[str, int, int, float]]:
    return sorted(
        (r.id, r.prompt_tokens, r.max_output_tokens, r.scheduled_s) for r in result.requests
    )


def _run_problems(result: RunResult) -> list[str]:
    label = f"run {result.run}, {result.target}"
    if result.error:
        return [f"{label}: the replay broke ({result.error})"]
    problems = []
    unfinished = [r for r in result.requests if r.outcome != "finished"]
    if unfinished:
        problems.append(f"{label}: {len(unfinished)} requests did not finish")
    done = [r for r in result.requests if r.outcome == "finished"]
    if silent := sum(r.first_text_s is None for r in done):
        problems.append(f"{label}: {silent} finished requests have no text")
    if short := sum(r.output_tokens != r.max_output_tokens for r in done):
        problems.append(f"{label}: {short} replies are not full length")
    return problems
