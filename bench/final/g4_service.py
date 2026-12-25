"""How the service behaves with real models under load. Gate G4 does not ask for it.

Two models with one budget, a lower budget during a long review, a paused reply, and a scrape
every second. A missing model leaves a gap, and anything that goes wrong fails this part.
"""

from collections.abc import Mapping
from pathlib import Path

from .part import PartResult
from .real import MODEL, SMALL_MODEL, installed_models
from .units import run_units

NAME = "g4_service"
FILE = "tests/e2e/platforms/test_load.py"
TESTS = {
    "two_models": "test_scl_01_two_real_models_share_one_budget",
    "lower_budget": "test_ops_02_a_lower_budget_holds_during_a_long_review",
    "paused_reply": "test_ops_01_a_paused_reply_has_the_same_text",
    "scrapes": "test_obs_01_step_times_with_and_without_a_scrape",
}
TIMEOUT_S = 3 * 3600.0


def run(out: Path, *, quick: bool) -> PartResult:
    models = [] if quick else installed_models()
    if not quick and not models:
        reason = f"No model is installed. Run: uv run engine pull {MODEL}"
        return PartResult(NAME, "not_tested", reason)
    units = {name: [f"{FILE}::{test}"] for name, test in TESTS.items()}
    tests = run_units(out / NAME, units, environment(models), TIMEOUT_S)
    gaps = [f"{r.name}: {r.reason}" for r in tests.named("skipped")]
    if not quick and SMALL_MODEL not in models:
        gaps.append(f"Two models. Install the other: uv run engine pull {SMALL_MODEL}")
    measurements: dict[str, object] = {
        "models": models or ["tiny"],
        "tests": {
            r.name: {"outcome": r.outcome, "reason": r.reason, **r.properties}
            for r in tests.records
        },
        "not_tested": gaps,
    }
    if quick:
        found = tests.problem or "What ran has worked."
        return PartResult(NAME, "not_tested", f"Quick run. {found}", measurements)
    if tests.problem:
        failed = "; ".join(f"{r.name}: {r.reason}" for r in tests.named("failed"))
        return PartResult(NAME, "failed", f"{tests.problem} {failed}".strip(), measurements)
    reason = f"{len(tests.named('passed'))} tests of the service under load passed."
    return PartResult(NAME, "passed", reason, measurements)


def environment(models: list[str]) -> Mapping[str, str]:
    """Without a name, the tests make a tiny model."""
    names = ("ENGINE_E2E_MODEL", "ENGINE_E2E_SECOND_MODEL")
    return dict(zip(names, models, strict=False))
