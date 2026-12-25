"""What the three parts of gate G1 share: the engine against a simple queue and unmodified MLX-LM.

`bench/gate.py` decides. Every finished round is kept, so an interruption costs at most one round.
A round is one run of all three systems. bench/results/m1/README.md has the protocol.
"""

import shutil
import statistics
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path

from ..builtin import BUILTIN
from ..compare import drift
from ..gate import Criterion, G1Options, Verdict, evaluate_g1
from ..journal import Entry, Journal, Stopped
from ..report import Report, load, write
from ..runner import benchmark
from ..targets import SetupError, Spec
from ..trace import Trace, TraceError
from . import sitting
from .part import PartResult, Status, counts
from .progress import Steps, clock, say, steps
from .real import spec
from .requirements import on_reference_mac
from .settings import G1Settings, load_settings

BASELINES = ("mlx_lm", "fifo")
TARGETS = (*BASELINES, "engine")
"""The first one also provides the arrival times."""
TRACES = {"g1_mixed": "mixed", "g1_uniform": "uniform", "g1_padding": "padding-heavy"}
"""Each part has one trace. Gate G1 needs all three parts."""
CRITERIA = {
    "mixed": (
        "first text, against control",
        "first text, against MLX-LM",
        "first text, absolute",
        "review completion",
    ),
    "uniform": ("uniform throughput, against fifo", "uniform throughput, against mlx_lm"),
    "padding-heavy": ("padding-heavy peak memory",),
}
"""What `bench/gate.py` reads from each trace, besides allocation failures in all of them."""
CALIBRATION = Path("shared", "calibration.json")
"""Measured memory, for every part that replays a trace on the engine."""
BEFORE_THE_SPLIT = "g1_proof"
"""One part had all three traces until 2026-12-25."""
ASLEEP_S = 5.0
"""Smaller differences between the clocks are corrections of the wall clock."""
STEADY = 0.90, 1.10
"""The drift that the protocol accepts."""
STATUS: dict[Verdict, Status] = {
    Verdict.PASS: "passed",
    Verdict.FAIL: "failed",
    Verdict.NOT_EVALUABLE: "not_tested",
}


def run_trace(out: Path, part: str, *, quick: bool) -> PartResult:
    return prove(out, part, spec, load_settings().g1, quick=quick)


def prove(
    out: Path, part: str, make_spec: Callable[[], Spec], g1: G1Settings, *, quick: bool
) -> PartResult:
    folder = out / part
    if quick:
        trace, pairs, pause_s = _short_trace(), 1, 0.0
    elif g1.gap_s is None:
        return PartResult(part, "not_tested", "The owner has not chosen the gap of the trace yet.")
    else:
        trace, pairs, pause_s = BUILTIN[TRACES[part]](0, g1.gap_s), g1.pairs, g1.pause_s
    journal = Journal(folder / "rounds" / trace.name, check_entry, sitting.current.piece)
    report: Report | None = None
    stopped = ""
    try:
        report = _saved(folder, trace.name) or _replay(
            out, folder, trace, make_spec(), pairs, pause_s, journal
        )
    except (Stopped, SetupError, TraceError) as problem:
        stopped = str(problem)
    measurements: dict[str, object] = {
        "rounds_finished": f"{journal.finished_rounds(len(TARGETS))} of {pairs}",
        "reports": sorted(f.name for f in folder.glob("*.md")),
        "rounds_not_used": journal.stopped_rounds(len(TARGETS)),
    }
    if report is None:
        # Never "failed" here: a finished part is not continued.
        text = f"{measurements['rounds_finished']} rounds are done. {stopped}".strip()
        return PartResult(part, "not_tested", text, measurements)
    options = G1Options(
        first_text_limit_s=g1.first_text_limit_s,
        limit_confirmed_at=g1.limit_confirmed_at,
        on_reference=on_reference_mac(),
        min_runs=max(g1.pairs, G1Options().min_runs),
    )
    criteria = judge(report, trace.name, options)
    measurements |= {
        "criteria": {c.name: f"{c.verdict.value}: {c.reason}" for c in criteria},
        "model": f"{report.model.alias}, {report.model.revision}",
        "drift_to_check": _drift(report),
        "medians": medians(report),
    }
    if quick:
        reason = "Quick run: one pair of a short trace. It shows only that the parts work."
        return PartResult(part, "not_tested", reason, measurements)
    verdict = overall(criteria)
    return PartResult(part, STATUS[verdict], _reason(verdict, criteria), measurements)


def judge(report: Report, trace: str, options: G1Options) -> list[Criterion]:
    """The criteria of gate G1 that this trace decides."""
    found = {c.name: c for c in evaluate_g1([report], options).criteria}
    criteria = [found[name] for name in CRITERIA.get(trace, ())]
    # That one asks for all traces, so here it only looks at the runs of this one.
    runs = [r for r in report.runs if r.target == options.candidate]
    failures = sum(r.allocation_failures for r in runs)
    if failures:
        verdict, reason = Verdict.FAIL, f"{failures} allocation failures"
    elif report.kind != "measured":
        verdict, reason = Verdict.NOT_EVALUABLE, "simulated results cannot pass or fail a gate"
    elif not runs or any(r.error for r in runs):
        verdict, reason = Verdict.NOT_EVALUABLE, "a run broke, so a failure cannot be ruled out"
    else:
        verdict, reason = Verdict.PASS, "none in any run"
    return [*criteria, Criterion("no allocation failure", verdict, reason)]


def overall(criteria: Sequence[Criterion]) -> Verdict:
    verdicts = {c.verdict for c in criteria}
    if Verdict.FAIL in verdicts:
        return Verdict.FAIL
    return Verdict.PASS if verdicts == {Verdict.PASS} else Verdict.NOT_EVALUABLE


def medians(report: Report) -> dict[str, dict[str, float]]:
    """The middle value of every system, so that the report shows more than ratios."""
    found: dict[str, dict[str, float]] = {}
    for target in TARGETS:
        rows = [m.values for m, r in zip(report.metrics, report.runs, strict=True)
                if r.target == target]  # fmt: skip
        for name in sorted({name for row in rows for name in row}):
            known = [v for row in rows if (v := row.get(name)) is not None]
            if known and name.startswith(("ttft_", "completion_s", "output_tokens", "peak_bytes")):
                found.setdefault(target, {})[name] = round(statistics.median(known), 3)
    return found


def rounds_done(folder: Path, part: str) -> str:
    """For the overview. Empty if this is no part of gate G1 or nothing is finished."""
    if part not in TRACES:
        return ""
    done = Journal(folder / "rounds" / TRACES[part]).finished_rounds(len(TARGETS))
    return f"{done} of {load_settings().g1.pairs} rounds" if done else ""


def _short_trace() -> Trace:
    whole = BUILTIN["uniform"](0, 1.0)
    return Trace("quick", "Two short jobs", 0, whole.requests[:2])


def _saved(folder: Path, trace: str) -> Report | None:
    for path in sorted(folder.glob(f"*-{trace}-*.json")):
        try:
            return load(path)
        except ValueError:  # Cut off by a crash. The rounds are still there.
            continue
    return None


def _replay(
    out: Path,
    folder: Path,
    trace: Trace,
    spec: Spec,
    pairs: int,
    pause_s: float,
    journal: Journal,
) -> Report:
    done = journal.finished_rounds(len(TARGETS)) * len(TARGETS)
    say(f"  {trace.name}: {done} of {pairs * len(TARGETS)} runs are already done")
    # The questions arrive over this time, so no run of the trace can be shorter.
    arrivals = max(r.at_s if r.at_s is not None else r.after.delay_s if r.after else 0
                   for r in trace.requests)  # fmt: skip
    with steps(trace.name, pairs * len(TARGETS), "runs", done) as shown:
        report = benchmark(
            trace,
            TARGETS,
            spec,
            pairs,
            progress=lambda message: say(f"  {trace.name}: {message}"),
            pause_s=pause_s,
            calibration=out / CALIBRATION,
            journal=journal,
            around=_shown(shown, done, arrivals, pause_s),
        )
    write(report, folder)
    return report


def _shown(
    bar: Steps, done: int, arrivals_s: float, pause_s: float
) -> Callable[[int, str], AbstractContextManager[None]]:
    """Two bars: all runs, and the one that runs now with its rest."""
    took: dict[str, float] = {}
    finished = done

    @contextmanager
    def around(run: int, name: str) -> Iterator[None]:
        nonlocal finished
        guess = arrivals_s + pause_s if arrivals_s > pause_s else None
        began = time.monotonic()
        with clock(f"round {run + 1}, {name}", took.get(name) or guess):
            yield
        took[name] = time.monotonic() - began
        finished += 1
        bar.done(finished)
        say(f"    finished after {took[name] / 60:.1f} minutes")

    return around


def adopt(out: Path, key: str) -> list[str]:
    """Copy what the one large part has measured, if it still counts.

    Returns the parts that have all their rounds and only have to be judged.
    """
    old, ready = out / BEFORE_THE_SPLIT, list[str]()
    try:
        if not counts((old / "key.txt").read_text("utf-8"), key):
            return ready
    except OSError:
        return ready
    if (calibration := old / "calibration.json").exists() and not (out / CALIBRATION).exists():
        (out / CALIBRATION).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(calibration, out / CALIBRATION)
        shutil.copy2(old / "key.txt", (out / CALIBRATION).with_name("key.txt"))
    for part, trace in TRACES.items():
        folder, rounds = out / part, old / "rounds" / trace
        if folder.exists() or not rounds.exists():
            continue
        # Renamed at the end, so that an interrupted copy is never taken for a whole one.
        copy = out / f"{part}.part"
        shutil.rmtree(copy, ignore_errors=True)
        shutil.copytree(rounds, copy / "rounds" / trace)
        for file in [*old.glob(f"*-{trace}-*"), old / "key.txt"]:
            shutil.copy2(file, copy / file.name)
        copy.replace(folder)
        if _saved(folder, trace):
            ready.append(part)
    return ready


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


def _reason(verdict: Verdict, criteria: Sequence[Criterion]) -> str:
    if verdict is Verdict.PASS:
        return "Every criterion of this part of gate G1 is met."
    worst = [c for c in criteria if c.verdict is verdict]
    return "; ".join(f"{c.name}: {c.reason}" for c in worst) + "."
