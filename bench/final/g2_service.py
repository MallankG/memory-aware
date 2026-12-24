"""Gate G2: the whole service with the real model, and the checks of its parts on this Mac."""

from pathlib import Path

from .part import PartResult
from .real import MODEL, SERVICE_TESTS
from .tests import TestRun, run_tests

NAME = "g2_service"
PARTS = tuple(
    f"tests/{name}"
    for name in ("worker", "gateway", "config", "catalog", "cli", "ui", "platforms/common")
)
SERVICE = ("tests/e2e", "--ignore=tests/e2e/test_memory.py")
"""The memory part runs the other file."""
QUICK = ("tests/e2e/test_demonstration.py", "-k", "demonstration_4")
NEEDED = (
    "test_demonstration_1_2_3_and_6",
    "test_demonstration_4",
    "test_demonstration_5",
    "test_api_01_the_openai_client",
    "test_api_01_curl",
    "test_g2_offline",
)
"""Gate G2 names these. A skipped one is no pass."""
GAPS = (
    "An editor extension and a chat app as clients. The owner has not chosen them.",
    "Offline use with the network switched off. The test blocks downloads through a proxy and "
    "sees that the service has no connection to another machine.",
)


def run(out: Path, *, quick: bool) -> PartResult:
    folder = out / NAME
    print(f"  the service with {MODEL}. Measuring its memory comes first", flush=True)
    timeout_s = 6 * 3600.0
    service = run_tests(folder / "service", QUICK if quick else SERVICE, SERVICE_TESTS, timeout_s)
    if quick:
        found = service.problem or "It worked."
        reason = f"Quick run: one step of the demonstration. {found}"
        return PartResult(NAME, "not_tested", reason, service.measurements())
    print("  the checks of the service parts", flush=True)
    return judge(service, run_tests(folder / "parts", PARTS))


def judge(service: TestRun, parts: TestRun) -> PartResult:
    passed = {r.name for r in service.named("passed")} - {r.name for r in service.named("failed")}
    missing = [need for need in NEEDED if not any(name.startswith(need) for name in passed)]
    measured, checks = service.measurements(), parts.measurements()
    # The simulated service already runs those that need the simulated model.
    skipped = [*_list(measured.pop("not_tested")), *_list(checks.pop("not_tested"))]
    checks.pop("printed")
    measurements = {"service": measured, "parts": checks, "not_tested": [*GAPS, *skipped]}
    problems = [p for p in (service.problem, parts.problem) if p]
    if problems:
        return PartResult(NAME, "failed", " ".join(problems), measurements)
    if missing:
        reason = f"These tests did not run: {', '.join(missing)}."
        return PartResult(NAME, "not_tested", reason, measurements)
    reason = (
        "The demonstration and all checks passed on this machine, with the OpenAI Python client "
        "and curl as clients."
    )
    return PartResult(NAME, "passed", reason, measurements)


def _list(value: object) -> list[object]:
    return list(value) if isinstance(value, list) else []
