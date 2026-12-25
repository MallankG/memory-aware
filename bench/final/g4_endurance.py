"""Gate G4, last part: 8 hours of mixed work, then memory and ledger as at the start.

The run is one piece. If it is interrupted, if the computer sleeps or if the clock jumps, it does
not count and starts again from zero. What counts as memory is explained in
tests/e2e/platforms/endurance.py. To try it for a few minutes with a tiny model:

    uv run --no-sync python -m bench.final.g4_endurance --minutes 3 --tiny
"""

import argparse
import json
from collections.abc import Mapping
from pathlib import Path

from ..environment import UNKNOWN, code_version
from .part import PartResult, Status
from .progress import say
from .real import MODEL, installed_models
from .requirements import on_reference_mac
from .tests import TestRun, run_tests

NAME = "g4_endurance"
TEST = "tests/e2e/platforms/test_endurance.py"
FULL_S = 8 * 3600.0
"""The owner chose this on 2026-12-25, instead of 24 hours. See ADR 0023."""
SHORT_S = 2 * 3600.0
"""Of g4_short_run. It can find a fault, but the gate needs the whole time."""
QUICK_S = 60.0
MOST_CHANGE_PERCENT = 2.0
"""Gate G4: the memory at the end differs by no more than this from that at the start."""
AROUND_S = 10 * 3600.0
"""Longest time for measuring the model, warming up and the readings before and after."""
KEPT = ("result.json", "progress.jsonl")


def run(out: Path, *, quick: bool) -> PartResult:
    return last(out, NAME, QUICK_S if quick else FULL_S, quick=quick)


def last(out: Path, name: str, duration: float, *, quick: bool) -> PartResult:
    """The mixed work for this long, as the part with this name."""
    models = [] if quick else installed_models()
    if not quick and not models:
        reason = f"No model is installed. Run: uv run engine pull {MODEL}"
        return PartResult(name, "not_tested", reason)
    return endure(out / name, name, duration, models[0] if models else None)


def endure(folder: Path, name: str, duration: float, model: str | None) -> PartResult:
    """Without a model, a tiny one is made. Then the run never counts."""
    folder.mkdir(parents=True, exist_ok=True)
    earlier = set_aside(folder)
    length = f"{duration / 3600:g} hours" if duration >= 3600 else f"{duration / 60:g} minutes"
    say(f"  {length} with {model or 'a tiny model'}, after some time to prepare")
    say(f"  one line per minute in {name}/progress.jsonl")
    environment = {
        "ENGINE_ENDURANCE_S": str(duration),
        "ENGINE_ENDURANCE_FOLDER": str(folder.resolve()),
        **({"ENGINE_E2E_MODEL": model} if model else {}),
    }
    tests = run_tests(
        folder / "tests", [TEST], environment, duration + AROUND_S, expected_s=duration
    )
    try:
        found = json.loads((folder / "result.json").read_text("utf-8"))
    except (OSError, ValueError):
        found = None
    return judge(
        found,
        tests,
        earlier,
        model,
        code_version(),
        on_reference_mac(),
        name=name,
        needed_s=duration,
    )


def set_aside(folder: Path) -> int:
    """Move what an interrupted run left behind. Return how many such runs there are."""
    old = [folder / name for name in KEPT if (folder / name).exists()]
    earlier = len(list(folder.glob("interrupted-*")))
    if old:
        earlier += 1
        target = folder / f"interrupted-{earlier}"
        target.mkdir()
        for file in old:
            file.replace(target / file.name)
    return earlier


def judge(
    found: Mapping[str, object] | None,
    tests: TestRun,
    earlier: int,
    model: str | None,
    commit: str,
    reference: bool,
    *,
    name: str = NAME,
    needed_s: float = FULL_S,
) -> PartResult:
    measurements: dict[str, object] = {
        "commit": commit,
        "model": model or "tiny",
        "interrupted_runs_before": earlier,
        "limit_percent": MOST_CHANGE_PERCENT,
        "run": found,
        "not_tested": ["Real memory pressure during the long run. It was simulated."],
    }
    again = f"{earlier} earlier runs were interrupted and do not count. " if earlier else ""

    def result(status: Status, reason: str) -> PartResult:
        return PartResult(name, status, again + reason, measurements)

    if found is None:
        skipped = tests.named("skipped")
        if skipped and not tests.named("failed"):
            return result("not_tested", f"The run did not start: {skipped[0].reason}")
        return result("failed", f"The run left no result. {tests.problem}".strip())
    ledger, change = found.get("ledger_empty"), change_percent(found)
    measurements["change_percent"] = change
    if ledger is False:
        return result("failed", "The ledger was not empty at the end.")
    if problem := str(found.get("problem") or ""):
        # The computer or the person ended it. Everything else is a fault of the service.
        kind: Status = "not_tested" if problem.startswith(NOT_THE_SERVICE) else "failed"
        return result(kind, f"{problem} This run does not count. A new one starts from zero.")
    if change is None or ledger is None:
        return result("failed", "The run did not measure what the gate needs.")
    text = f"Memory changed by {change:+.2f}% and the ledger was empty."
    lasted = found.get("lasted_s")
    if model is None or not isinstance(lasted, int | float) or lasted < max(needed_s, SHORT_S):
        return result("not_tested", f"A trial proves nothing. {text}")
    if abs(change) > MOST_CHANGE_PERCENT:
        return result("failed", f"{text} At most {MOST_CHANGE_PERCENT:g}% is allowed.")
    if tests.problem:
        return result("failed", f"{text} But the test failed: {tests.problem}")
    if not reference:
        return result("not_tested", f"This is not the reference Mac. {text}")
    if commit == UNKNOWN or commit.endswith("-dirty"):
        return result("not_tested", f"The code is not a clean commit, so this cannot count. {text}")
    done = f"{needed_s / 3600:g} hours of mixed work with {model}. {text}"
    if needed_s < FULL_S:
        done += f" The gate still needs {NAME}, the 8-hour run."
    return result("passed", done)


NOT_THE_SERVICE = (
    "The computer ",
    "The clock ",
    "The run was interrupted",
)
"""How such sentences of tests/e2e/platforms/endurance.py begin."""


def change_percent(found: Mapping[str, object]) -> float | None:
    before, after = found.get("before"), found.get("after")
    if not isinstance(before, dict) or not isinstance(after, dict):
        return None
    first, last = before.get("total"), after.get("total")
    if not isinstance(first, int) or not isinstance(last, int) or first <= 0:
        return None
    return round(100 * (last - first) / first, 3)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--minutes", type=float, default=3.0)
    parser.add_argument("--tiny", action="store_true", help="make a tiny model")
    parser.add_argument("--out", type=Path, default=Path("bench-results/endurance-trial"))
    chosen = parser.parse_args()
    models = [] if chosen.tiny else installed_models()
    result = endure(chosen.out, NAME, chosen.minutes * 60, models[0] if models else None)
    print(f"{result.status}: {result.reason}")


if __name__ == "__main__":
    main()
