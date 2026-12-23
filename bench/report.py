"""The report: all raw values as JSON, and a short summary as Markdown."""

import itertools
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from engine_app.contracts.codec import from_json, to_json
from engine_app.memory import CalibrationTable

from .calibration import describe
from .compare import Comparison, compare, drift
from .environment import UNKNOWN, Condition, Machine
from .metrics import OUTCOMES, Metrics, RunResult, measure
from .timing import StepCost
from .trace import Trace

FORMAT_VERSION = 1
SIMULATED_NOTICE = (
    "SIMULATED. Times come from an invented cost per step and memory from the fake backend. "
    "These numbers are not measurements and say nothing about real speed."
)


@dataclass(frozen=True, slots=True)
class ModelFacts:
    backend: str
    alias: str
    revision: str


@dataclass(frozen=True, slots=True)
class Environment:
    """The only part of a report that may differ between two identical simulated replays."""

    created_at: str
    machine: Machine
    conditions: tuple[Condition, ...]
    """Read just before each entry of Report.runs."""
    code: str = UNKNOWN
    """Commit of this repository, see environment.code_version."""
    pause_s: float = 0.0
    """Rest before every run, the same for every system."""


@dataclass(frozen=True, slots=True)
class Report:
    kind: Literal["simulated", "measured"]
    trace: Trace
    trace_digest: str
    model: ModelFacts
    runs: tuple[RunResult, ...]
    """In the order they ran."""
    metrics: tuple[Metrics, ...]
    comparisons: tuple[Comparison, ...]
    environment: Environment
    simulated_cost: StepCost | None = None
    notice: str = ""
    calibration: CalibrationTable | None = None
    """The measured memory table that all targets with a budget used. None if none was needed."""
    format_version: int = FORMAT_VERSION

    @property
    def run_order(self) -> tuple[tuple[int, str], ...]:
        return tuple((r.run, r.target) for r in self.runs)


def build(
    trace: Trace,
    model: ModelFacts,
    runs: Sequence[RunResult],
    environment: Environment,
    calibration: CalibrationTable | None = None,
) -> Report:
    simulated = any(r.simulated for r in runs)
    targets = list(dict.fromkeys(r.target for r in runs))
    return Report(
        kind="simulated" if simulated else "measured",
        trace=trace,
        trace_digest=trace.digest,
        model=model,
        runs=tuple(runs),
        metrics=tuple(measure(r) for r in runs),
        # The first target listed is the baseline of the later ones.
        comparisons=tuple(compare(runs, b, a) for a, b in itertools.combinations(targets, 2)),
        environment=environment,
        simulated_cost=StepCost() if simulated else None,
        notice=SIMULATED_NOTICE if simulated else "",
        calibration=calibration,
    )


def dump(report: Report) -> str:
    return json.dumps(json.loads(to_json(report)), indent=1, sort_keys=True) + "\n"


def load(path: Path) -> Report:
    report = from_json(Report, path.read_bytes())
    if report.format_version != FORMAT_VERSION:
        raise ValueError(f"report format {report.format_version} is not supported")
    return report


def comparable(report: Report) -> str:
    """Everything except the environment, for checking that two replays agree."""
    data = json.loads(to_json(report))
    del data["environment"]
    return json.dumps(data, sort_keys=True)


def write(report: Report, folder: Path) -> tuple[Path, Path]:
    """Write both files under a new name. Earlier reports are never replaced."""
    folder.mkdir(parents=True, exist_ok=True)
    stem = f"{report.kind}-{report.trace.name}"
    for number in itertools.count(1):
        path = folder / f"{stem}-{number}.json"
        try:
            with path.open("x", encoding="utf-8") as file:
                file.write(dump(report))
        except FileExistsError:
            continue
        break
    summary = path.with_suffix(".md")
    summary.write_text(markdown(report), encoding="utf-8")
    return path, summary


def _show(name: str, value: float | None) -> str:
    if value is None:
        return "none"
    if name.startswith("peak_bytes"):
        return f"{value / 1024**2:,.0f} MiB"
    if name == "padding_share":
        return f"{value:.1%}"
    return f"{value:.3f}"


def markdown(report: Report) -> str:
    m = report.environment.machine
    lines = [f"# Benchmark: {report.trace.name} ({report.kind})", ""]
    if report.notice:
        lines += [f"> **{report.notice}**", ""]
    lines += [
        f"- Model: {report.model.alias}, revision {report.model.revision}, "
        f"backend {report.model.backend}",
        f"- Machine: {m.model}, {m.processor}, {m.cores} cores, {m.memory_bytes // 1024**2:,} MiB",
        f"- System: {m.system} {m.system_version}, {m.architecture}, Python {m.python}",
        f"- Packages: {', '.join(f'{k} {v}' for k, v in sorted(m.packages.items()))}",
        f"- Code: {report.environment.code}",
        f"- Pause before every run: {report.environment.pause_s:g} s",
        f"- Trace: seed {report.trace.seed}, SHA-256 `{report.trace_digest}`",
        f"- Run order: {', '.join(f'{number}:{target}' for number, target in report.run_order)}",
        f"- Created: {report.environment.created_at}",
        *_calibration(report.calibration),
        "",
        "## Outcomes",
        "",
        f"| Run | Target | {' | '.join(OUTCOMES)} | allocation failures | power | thermal |",
        f"| --- | --- | {'---: | ' * (len(OUTCOMES) + 1)}--- | --- |",
    ]
    conditions = report.environment.conditions
    for result, metrics, state in zip(report.runs, report.metrics, conditions, strict=True):
        counts = " | ".join(str(metrics.outcomes[o]) for o in OUTCOMES)
        lines.append(
            f"| {result.run} | {result.target} | {counts} | {metrics.allocation_failures} "
            f"| {state.power_mode}, {state.power_source} | {state.thermal} |"
        )
    broken = [f"- Run {r.run}, {r.target}: {r.error}" for r in report.runs if r.error]
    lines += ["", "Broken runs:", "", *broken] if broken else []
    lines += _metric_table(report)
    for comparison in report.comparisons:
        lines += _comparison_table(comparison)
    lines += _drift_table(report)
    lines += [
        "",
        "Percentiles use the nearest-rank method. A request that did not finish counts as "
        "infinitely slow. `none` means the value could not be measured.",
        "",
    ]
    return "\n".join(lines)


def _calibration(table: CalibrationTable | None) -> list[str]:
    if table is None:
        return []
    digest = describe(table)["calibration_digest"]
    return [
        f"- Memory calibration: {len(table.points)} points, digest `{digest}`, {table.source}. "
        "Measured before the timed runs"
    ]


def _metric_table(report: Report) -> list[str]:
    names = sorted({name for m in report.metrics for name in m.values})
    heads = [f"{m.run}:{m.target}" for m in report.metrics]
    lines = ["", "## Values per run", "", f"| Value | {' | '.join(heads)} |"]
    lines.append(f"| --- | {' | '.join('---:' for _ in heads)} |")
    for name in names:
        cells = " | ".join(_show(name, m.values.get(name)) for m in report.metrics)
        lines.append(f"| {name} | {cells} |")
    return lines


def _drift_table(report: Report) -> list[str]:
    changes = {t: drift(report.runs, t) for t in dict.fromkeys(r.target for r in report.runs)}
    names = sorted({name for change in changes.values() for name in change})
    if not names:
        return []
    lines = ["", "## Drift", "", "Median of the later runs divided by the earlier ones.", ""]
    lines += [f"| Value | {' | '.join(changes)} |"]
    lines += [f"| --- | {' | '.join('---:' for _ in changes)} |"]
    for name in names:
        cells = " | ".join(f"{c[name]:.3f}" if name in c else "none" for c in changes.values())
        lines.append(f"| {name} | {cells} |")
    return lines


def _comparison_table(c: Comparison) -> list[str]:
    lines = ["", f"## {c.candidate} compared with {c.baseline}", ""]
    if not c.valid:
        return [*lines, "**Not valid.**", "", *(f"- {p}" for p in c.problems)]
    lines += ["Candidate divided by baseline, paired by run.", ""]
    lines += ["| Value | Median | Lowest | Highest |", "| --- | ---: | ---: | ---: |"]
    for name, r in sorted(c.ratios.items()):
        low, high = min(r.per_run), max(r.per_run)
        lines.append(f"| {name} | {r.median:.3f} | {low:.3f} | {high:.3f} |")
    return lines
