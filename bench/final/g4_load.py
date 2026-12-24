"""Gate G4, first half: how long a decision takes with 64 running and 1,000 waiting requests.

The second half is the 24-hour run in g4_endurance.py. The gate needs both.

This part also reports how the service with real models behaves: two models with one budget, a
lower budget during a long review, a paused reply, and a scrape every second. The gate does not
ask for these, so a missing one leaves a gap in the report. But if one of them goes wrong, this
part has failed.
"""

import traceback
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path

from ..environment import UNKNOWN, code_version
from ..load.decisions import LIMIT_MS, Result, measure
from .part import PartResult, Status
from .real import MODEL, SMALL_MODEL, installed_models
from .requirements import on_reference_mac
from .tests import TestRun, run_tests

NAME = "g4_load"
SERVICE = "tests/e2e/platforms/test_load.py"
QUICK_DECISIONS = 300
TIMEOUT_S = 3 * 3600.0
RAISE_LIMITS = (
    "No default limit was raised. ADR 0023 says what has to be shown first.",
    "Victim waits under real pressure. The pressure here was simulated.",
)


def run(out: Path, *, quick: bool) -> PartResult:
    folder = out / NAME
    folder.mkdir(parents=True, exist_ok=True)
    print("  decision times", flush=True)
    decisions = measure(QUICK_DECISIONS, 5) if quick else measure()
    print(f"    p99 {decisions.decisions.p99} ms, the limit is {LIMIT_MS} ms", flush=True)
    models = [] if quick else installed_models()
    service: TestRun | None = None
    crash = ""
    if quick or models:
        print(f"  the service with {', '.join(models) or 'a tiny model'}", flush=True)
        try:
            service = run_tests(folder / "service", [SERVICE], environment(models), TIMEOUT_S)
        except OSError as error:
            (folder / "service-crash.txt").write_text(traceback.format_exc(), encoding="utf-8")
            crash = f"The tests could not start ({type(error).__name__})."
    return judge(decisions, service, crash, code_version(), on_reference_mac(), quick)


def environment(models: list[str]) -> Mapping[str, str]:
    """Without a name, the tests make a tiny model."""
    names = ("ENGINE_E2E_MODEL", "ENGINE_E2E_SECOND_MODEL")
    return dict(zip(names, models, strict=False))


def judge(
    decisions: Result,
    service: TestRun | None,
    crash: str,
    commit: str,
    reference: bool,
    quick: bool,
) -> PartResult:
    gaps = list(RAISE_LIMITS)
    if service is None:
        gaps.append(
            f"The service with a real model. Install one: uv run engine pull {MODEL}, and for the "
            f"test with two models also: uv run engine pull {SMALL_MODEL}"
        )
    else:
        gaps += [f"{r.name}: {r.reason}" for r in service.named("skipped")]
    records = service.records if service else ()
    measurements: dict[str, object] = {
        "commit": commit,
        "limit_ms": LIMIT_MS,
        "decision_time_passed": decisions.passed,
        "decision_times": asdict(decisions),
        "service": {
            r.name: {"outcome": r.outcome, "reason": r.reason, **r.properties} for r in records
        },
        "not_tested": gaps,
    }

    def result(status: Status, reason: str) -> PartResult:
        return PartResult(NAME, status, reason, measurements)

    d = decisions
    found = (
        f"99 of 100 decisions took at most {d.decisions.p99} ms with {d.active} running and "
        f"{d.waiting} waiting requests. The limit is {LIMIT_MS:g} ms."
    )
    broken = crash or _broken(service)
    if quick:
        return result("not_tested", f"Quick run. {broken or 'What ran has worked.'}")
    if not reference:
        # Neither a pass nor a failure. The gate is about the owner's computer.
        text = f"This is not the reference Mac, so the gate is still open. {found} {broken}"
        return result("failed" if broken else "not_tested", text.strip())
    if not d.passed or broken:
        return result("failed", f"{found} {broken}".strip())
    if commit == UNKNOWN or commit.endswith("-dirty"):
        return result(
            "not_tested", f"The code is not a clean commit, so this cannot count. {found}"
        )
    return result("passed", f"{found} The gate also needs {NAME.replace('load', 'endurance')}.")


def _broken(service: TestRun | None) -> str:
    """Skipped tests are gaps, not failures."""
    if service is None:
        return ""
    if failed := service.named("failed"):
        return "Beside the gate, this went wrong: " + "; ".join(
            f"{r.name}: {r.reason}" for r in failed
        )
    only_skipped = service.records and all(r.outcome == "skipped" for r in service.records)
    return "" if only_skipped else service.problem
