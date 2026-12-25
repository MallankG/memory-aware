"""One report about everything, as Markdown and as JSON."""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from engine_app.contracts.codec import to_json

from ..environment import Machine
from .part import PartResult, write_atomically
from .requirements import SPEED

NAME = "final-report"
WORDS = {"passed": "passed", "failed": "**failed**", "not_tested": "not tested"}
LONGEST = 500


@dataclass(frozen=True, slots=True)
class Facts:
    code: str
    machine: Machine
    settings: str
    quick: bool
    notes: tuple[str, ...] = ()
    """What the requirement checks found, and earlier attempts that do not count."""


def not_tested(results: Sequence[PartResult]) -> list[str]:
    """Whole parts, and the gaps inside parts that did run."""
    lines = []
    for result in results:
        if result.status == "not_tested":
            lines.append(f"{result.name}: {result.reason}")
        gaps = result.measurements.get("not_tested")
        if isinstance(gaps, Sequence) and not isinstance(gaps, str):
            lines += [f"{result.name}: {gap}" for gap in gaps]
    return lines


def write_report(
    results: Sequence[PartResult], covers: Mapping[str, str], facts: Facts, out: Path
) -> Path:
    created = datetime.now(UTC).isoformat(timespec="seconds")
    data = {
        "created_at": created,
        "facts": json.loads(to_json(facts)),
        "parts": [json.loads(to_json(r)) for r in results],
        "not_tested": not_tested(results),
    }
    write_atomically(out / f"{NAME}.json", json.dumps(data, indent=1, sort_keys=True) + "\n")
    path = out / f"{NAME}.md"
    write_atomically(path, _markdown(results, covers, facts, created))
    return path


def _markdown(
    results: Sequence[PartResult], covers: Mapping[str, str], facts: Facts, created: str
) -> str:
    m = facts.machine
    lines = ["# Final test", ""]
    if facts.quick:
        lines += ["> **Quick run. It proves nothing about speed, memory or any gate.**", ""]
    g1 = [r.status for r in results if r.name in SPEED]
    if len(g1) < len(SPEED) or set(g1) != {"passed"}:
        lines += [
            "> Gate G1 has not passed. Nothing here shows that the engine is faster than a simple "
            "queue or than MLX-LM.",
            "",
        ]
    lines += [
        f"- Machine: {m.model}, {m.processor}, {m.cores} cores, {m.memory_bytes // 1024**2:,} MiB",
        f"- System: {m.system} {m.system_version}, {m.architecture}, Python {m.python}",
        f"- Packages: {', '.join(f'{k} {v}' for k, v in sorted(m.packages.items()))}",
        f"- Code: {facts.code}",
        f"- Written: {created}",
        "",
        "| Part | Covers | Result | Reason |",
        "| --- | --- | --- | --- |",
    ]
    for r in results:
        covered = covers.get(r.name, "")
        lines.append(f"| {r.name} | {covered} | {WORDS[r.status]} | {_cell(r.reason)} |")
    lines += ["", "## Not tested", ""]
    lines += [f"- {_line(text)}" for text in not_tested(results)] or ["Nothing was left out."]
    if facts.notes:
        lines += ["", "## Notes", "", *(f"- {_line(note)}" for note in facts.notes)]
    for r in results:
        rows = [row for name, value in r.measurements.items() for row in _rows(name, value)]
        if rows:
            lines += ["", f"## {r.name}", "", "| Value | Measured |", "| --- | --- |", *rows]
    lines += ["", f"All values are in `{NAME}.json`. Raw data is in one folder per part.", ""]
    return "\n".join(lines)


def _rows(name: str, value: object) -> list[str]:
    """Nested values get names with dots. Gaps have their own section."""
    if name.rpartition(".")[2] == "not_tested":
        return []
    if isinstance(value, Mapping):
        return [row for key, inner in value.items() for row in _rows(f"{name}.{key}", inner)]
    if isinstance(value, Sequence) and not isinstance(value, str):
        text = "none" if not value else "; ".join(map(str, value))
    else:
        text = f"{value:,}" if type(value) is int else str(value)
    return [f"| {name} | {_cell(text)} |"]


def _line(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= LONGEST else f"{text[:LONGEST]} ..."


def _cell(text: str) -> str:
    return _line(text).replace("|", "\\|")
