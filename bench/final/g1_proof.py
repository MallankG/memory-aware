"""Gate G1: the engine against a simple queue and against unmodified MLX-LM.

`bench/gate.py` decides. This part only runs the three traces and keeps every finished round, so
an interruption costs at most one round. bench/results/m1/README.md has the protocol.
"""

from pathlib import Path

from ..builtin import BUILTIN
from ..compare import drift
from ..gate import G1Options, GateResult, Verdict, evaluate_g1
from ..journal import Entry, Journal, Stopped
from ..report import Report, load, write
from ..runner import benchmark
from ..targets import SetupError, Spec
from ..trace import Trace, TraceError
from .part import PartResult, Status
from .real import spec
from .requirements import on_reference_mac
from .settings import G1Settings, load_settings

NAME = "g1_proof"
BASELINES = ("mlx_lm", "fifo")
TARGETS = (*BASELINES, "engine")
"""The first one also provides the arrival times."""
TRACES = ("mixed", "uniform", "padding-heavy")
ASLEEP_S = 5.0
"""Smaller differences between the clocks are corrections of the wall clock."""
STEADY = 0.90, 1.10
"""The drift that the protocol accepts."""
STATUS: dict[Verdict, Status] = {
    Verdict.PASS: "passed",
    Verdict.FAIL: "failed",
    Verdict.NOT_EVALUABLE: "not_tested",
}


def run(out: Path, *, quick: bool) -> PartResult:
    return prove(out / NAME, spec(), load_settings().g1, quick=quick)


def prove(folder: Path, spec: Spec, g1: G1Settings, *, quick: bool) -> PartResult:
    if quick:
        traces, pairs, pause_s = [_short_trace()], 1, 0.0
    elif g1.gap_s is None:
        return PartResult(NAME, "not_tested", "The owner has not chosen the gap of the trace yet.")
    else:
        traces, pairs, pause_s = [BUILTIN[n](0, g1.gap_s) for n in TRACES], g1.pairs, g1.pause_s
    reports: list[Report] = []
    stopped = ""
    try:
        for trace in traces:
            reports.append(_replay(folder, trace, spec, pairs, pause_s))
    except (Stopped, SetupError, TraceError) as problem:
        stopped = str(problem)
    options = G1Options(
        first_text_limit_s=g1.first_text_limit_s,
        limit_confirmed_at=g1.limit_confirmed_at,
        on_reference=on_reference_mac(),
        min_runs=max(g1.pairs, G1Options().min_runs),
    )
    gate = evaluate_g1(reports, options)
    measurements = {
        "gate": gate.verdict.value,
        "criteria": {c.name: f"{c.verdict.value}: {c.reason}" for c in gate.criteria},
        "reports": sorted(f.name for f in folder.glob("*.md")),
        "rounds_not_used": [
            f"{journal.name}, {line}"
            for journal in sorted((folder / "rounds").glob("*"))
            for line in Journal(journal).stopped_rounds(len(TARGETS))
        ],
        "drift_to_check": [line for report in reports for line in _drift(report)],
    }
    if stopped:
        # Never "failed" here: a finished part is not continued.
        return PartResult(NAME, "not_tested", f"Stopped early. {stopped}", measurements)
    if quick:
        reason = "Quick run: one pair of a short trace. It shows only that the parts work."
        return PartResult(NAME, "not_tested", reason, measurements)
    return PartResult(NAME, STATUS[gate.verdict], _reason(gate), measurements)


def _short_trace() -> Trace:
    whole = BUILTIN["uniform"](0, 1.0)
    return Trace("quick", "Two short jobs", 0, whole.requests[:2])


def _replay(folder: Path, trace: Trace, spec: Spec, pairs: int, pause_s: float) -> Report:
    for path in sorted(folder.glob(f"*-{trace.name}-*.json")):
        try:
            return load(path)
        except ValueError:  # Cut off by a crash. The rounds are still there.
            continue
    report = benchmark(
        trace,
        TARGETS,
        spec,
        pairs,
        progress=lambda message: print(f"  {trace.name}: {message}", flush=True),
        pause_s=pause_s,
        calibration=folder / "calibration.json",
        journal=Journal(folder / "rounds" / trace.name, check_entry),
    )
    write(report, folder)
    return report


def check_entry(entry: Entry) -> str:
    """Stop for a reason outside the systems, or before any engine run if the trace is too hard.

    Everything else is a result. A bad one is kept and judged by the gate.
    """
    if entry.slept_s > ASLEEP_S:
        return "The Mac slept during a run. Keep the lid open. Then start the same command again."
    if "battery" in (entry.before.power_source, entry.after.power_source):
        return "The Mac ran on battery. Connect it to power. Then start the same command again."
    if entry.before.power_mode != entry.after.power_mode:
        return "The power mode changed. Turn off Low Power Mode. Then start the same command again."
    result = entry.result
    lost = result.error or any(r.outcome != "finished" for r in result.requests)
    if lost and result.run == 0 and result.target in BASELINES:
        return (
            f"{result.target} did not finish every request, so nothing can be compared. The engine "
            "has not run on this trace. If the trace is mixed, choose a longer gap in "
            "bench/final/settings.toml, record it in docs/adr/0010-g1-decision.md and commit both."
        )
    return ""


def _drift(report: Report) -> list[str]:
    """Heat shows as slow change. The gate does not judge it, so the owner has to look."""
    lines = []
    for target in TARGETS:
        for name, value in drift(report.runs, target).items():
            steady = STEADY[0] <= value <= STEADY[1]
            if not steady and name.startswith(("ttft_p95", "completion", "output_tokens")):
                lines.append(f"{report.trace.name}, {target}, {name}: {value:.3f}")
    return lines


def _reason(gate: GateResult) -> str:
    if gate.verdict is Verdict.PASS:
        return "Every criterion of gate G1 is met."
    worst = [c for c in gate.criteria if c.verdict is gate.verdict]
    return "; ".join(f"{c.name}: {c.reason}" for c in worst) + "."
