"""Pressure and overload on the real model, and the signal of macOS itself.

Part G2 covers the rest of recovery: a killed worker and a lost pressure signal.
"""

from pathlib import Path

from engine_app.contracts.memory import UNIFIED

from ..builtin import BUILTIN
from ..metrics import RunResult
from ..report import write
from ..runner import benchmark
from ..targets import SetupError, Spec
from ..trace import Trace
from .part import PartResult
from .progress import clock, say
from .real import spec
from .speed import CALIBRATION
from .tests import run_tests

NAME = "pressure"
GAP_S = 10.0
"""Stretches the overload trace, so that each pressure phase lasts for several steps."""
RETURNED = 1.02
"""Memory after the run, compared with before."""
GAPS = (
    "Real warning and critical pressure from macOS. Raising it needs administrator rights and "
    "slows the whole Mac, so the levels were simulated.",
)


def run(out: Path, *, quick: bool) -> PartResult:
    folder = out / NAME
    say("  the pressure signal of macOS")
    tests = run_tests(folder / "platform", ["tests/platforms/macos"])
    measurements = tests.measurements()
    skipped = measurements["not_tested"]
    measurements["not_tested"] = [*GAPS, *(skipped if isinstance(skipped, list) else [])]
    if quick:
        found = tests.problem or "The signal works."
        return PartResult(NAME, "not_tested", f"Quick run without the model. {found}", measurements)
    try:
        result, values = overload(folder, out / CALIBRATION, spec())
    except SetupError as problem:
        return PartResult(NAME, "not_tested", str(problem), measurements)
    problems = [*([tests.problem] if tests.problem else []), *judge(result, GAP_S)]
    measurements |= {"overload": values}
    if problems:
        return PartResult(NAME, "failed", " ".join(problems), measurements)
    reason = "The engine survived overload and simulated pressure, recovered and freed its memory."
    return PartResult(NAME, "passed", reason, measurements)


def overload(
    folder: Path, calibration: Path, spec: Spec, gap_s: float = GAP_S
) -> tuple[RunResult, dict[str, object]]:
    trace: Trace = BUILTIN["overload"](0, gap_s)
    report = benchmark(
        trace,
        ["engine"],
        spec,
        1,
        progress=lambda message: say(f"  overload: {message}"),
        calibration=calibration,
        around=lambda run, name: clock("overload", None),
    )
    write(report, folder)
    (result,), (metrics,) = report.runs, report.metrics
    return result, {
        "kind": report.kind,
        "outcomes": dict(metrics.outcomes),
        "allocation_failures": result.allocation_failures,
        "peak_bytes": metrics.values.get(f"peak_bytes.{UNIFIED}"),
        "budget_bytes": result.settings.get(f"budget_bytes.{UNIFIED}"),
    }


def judge(result: RunResult, gap_s: float) -> list[str]:
    """What went wrong, in plain sentences."""
    if result.error:
        return [f"The replay broke ({result.error})."]
    problems = []
    outcome = {r.id: r.outcome for r in result.requests}
    if missing := sum(o == "missing" for o in outcome.values()):
        problems.append(f"{missing} requests never got a final answer.")
    if outcome["impossible"] != "rejected":
        problems.append("The request that can never fit was not refused.")
    if result.allocation_failures:
        problems.append(f"{result.allocation_failures} allocations failed.")
    # The last pressure event of the trace says normal again, after 7 gaps.
    if not any(r.outcome == "finished" and (r.ended_s or 0) > 7 * gap_s for r in result.requests):
        problems.append("No request finished after the pressure had ended.")
    budget = result.settings.get(f"budget_bytes.{UNIFIED}")
    peak = max((s.peak.get(UNIFIED, 0) for s in result.memory), default=0)
    if not isinstance(budget, int) or not 0 < peak <= budget:
        problems.append("Peak memory was not measured or was above the budget.")
    if result.memory:
        before, after = (s.active.get(UNIFIED, 0) for s in (result.memory[0], result.memory[-1]))
        if after > before * RETURNED:
            problems.append("Memory did not return to its level before the run.")
    return problems
