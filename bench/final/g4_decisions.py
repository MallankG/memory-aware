"""Gate G4, first part: how long a decision takes with 64 running and 1,000 waiting requests.

It needs no model and takes minutes. The gate also needs the 24-hour run in g4_endurance.py.
"""

from dataclasses import asdict
from pathlib import Path

from ..environment import UNKNOWN, code_version
from ..load.decisions import DECISIONS, FIRST_STATES, LIMIT_MS, Result, measure
from .part import PartResult, Status
from .progress import steps
from .requirements import on_reference_mac

NAME = "g4_decisions"
QUICK_DECISIONS = 300
RAISE_LIMITS = (
    "No default limit was raised. ADR 0023 says what has to be shown first.",
    "Victim waits under real pressure. The pressure here was simulated.",
)


def run(out: Path, *, quick: bool) -> PartResult:
    wanted, first_states = (QUICK_DECISIONS, 5) if quick else (DECISIONS, FIRST_STATES)
    with steps("measuring", wanted, "decisions") as shown:
        found = measure(
            wanted, first_states, say=lambda text: shown.done(min(wanted, int(text.split()[0])))
        )
    return judge(found, code_version(), on_reference_mac(), quick)


def judge(decisions: Result, commit: str, reference: bool, quick: bool) -> PartResult:
    measurements: dict[str, object] = {
        "commit": commit,
        "limit_ms": LIMIT_MS,
        "decision_times": asdict(decisions),
        "not_tested": list(RAISE_LIMITS),
    }

    def result(status: Status, reason: str) -> PartResult:
        return PartResult(NAME, status, reason, measurements)

    d = decisions
    found = (
        f"99 of 100 decisions took at most {d.decisions.p99} ms with {d.active} running and "
        f"{d.waiting} waiting requests. The limit is {LIMIT_MS:g} ms."
    )
    if quick:
        return result("not_tested", "Quick run. The measurement works.")
    if not reference:
        # Neither a pass nor a failure. The gate is about the owner's computer.
        text = f"This is not the reference Mac, so the gate is still open. {found}"
        return result("not_tested", text)
    if not d.passed:
        return result("failed", found)
    if commit == UNKNOWN or commit.endswith("-dirty"):
        return result(
            "not_tested", f"The code is not a clean commit, so this cannot count. {found}"
        )
    return result("passed", f"{found} The gate also needs g4_endurance.")
