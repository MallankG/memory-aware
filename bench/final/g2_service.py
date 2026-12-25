"""Gate G2: the whole service with the real model, and the checks of its parts on this Mac.

Two real clients belong to the gate, and only the owner can try them. Each file of tests is a
piece of its own. Finished ones are kept, so a new record is judged without repeating them.
"""

from pathlib import Path

from .clients import KINDS, Client, WrongRecord, read_clients, write_template
from .part import PartResult
from .progress import say
from .real import MODEL, SERVICE_TESTS
from .tests import ROOT, TestRun, run_tests
from .units import keep, read, run_units

NAME = "g2_service"
PARTS = tuple(
    f"tests/{name}"
    for name in ("worker", "gateway", "config", "catalog", "cli", "ui", "platforms/common")
)
SERVICE = {
    file.stem.removeprefix("test_"): [f"tests/e2e/{file.name}"]
    for file in sorted((ROOT / "tests" / "e2e").glob("test_*.py"))
    if file.name != "test_memory.py"
}
"""One piece per file. The memory part and the gates G3 and G4 run the others."""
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
SERVICE_S = 6 * 3600.0
GUIDE = "docs/guide/final-test.md"
GAPS = (
    "Offline use with the network switched off. The test blocks downloads through a proxy and "
    "sees that the service has no connection to another machine.",
)


def run(out: Path, *, quick: bool) -> PartResult:
    folder = out / NAME
    if quick:
        tests = run_tests(folder / "service", QUICK, SERVICE_TESTS, SERVICE_S)
        found = tests.problem or "It worked."
        reason = f"Quick run: one step of the demonstration. {found}"
        return PartResult(NAME, "not_tested", reason, tests.measurements())
    write_template(out)

    def run_service() -> TestRun:
        say(f"  the service with {MODEL}. Its memory is measured first if that is not known yet")
        return run_units(folder / "service", SERVICE, SERVICE_TESTS, SERVICE_S, no_need_skipped)

    def run_parts() -> TestRun:
        say("  the checks of the service parts")
        return run_tests(folder / "parts", PARTS)

    # Before 2026-12-25 all pieces were one run, in this file.
    whole = read(folder / "service.json")
    service = whole if whole and (whole.problem or not not_run(whole)) else run_service()
    parts = keep(folder / "parts.json", run_parts)
    try:
        return judge(service, parts, read_clients(out))
    except WrongRecord as problem:
        return judge(service, parts, {}, str(problem))


def no_need_skipped(tests: TestRun) -> bool:
    """Whether nothing that the gate names was left out. Otherwise it may work now."""
    return not any(r.name.startswith(NEEDED) for r in tests.named("skipped"))


def not_run(service: TestRun) -> list[str]:
    passed = {r.name for r in service.named("passed")} - {r.name for r in service.named("failed")}
    return [need for need in NEEDED if not any(name.startswith(need) for name in passed)]


def judge(
    service: TestRun, parts: TestRun, clients: dict[str, Client], wrong_record: str = ""
) -> PartResult:
    measured, checks = service.measurements(), parts.measurements()
    # The simulated service already runs those that need the simulated model.
    skipped = [*_list(measured.pop("not_tested")), *_list(checks.pop("not_tested"))]
    checks.pop("printed")
    measurements = {
        "clients": {
            label: str(clients[kind]) if kind in clients else "not recorded"
            for kind, label in KINDS.items()
        },
        "service": measured,
        "parts": checks,
        "not_tested": [*GAPS, *skipped],
    }
    problems = [p for p in (service.problem, parts.problem) if p]
    problems += [
        f"The {KINDS[kind]} did not work: {client.name} {client.version}."
        for kind, client in clients.items()
        if not client.worked
    ]
    if problems:
        return PartResult(NAME, "failed", " ".join(problems), measurements)
    if missing := not_run(service):
        reason = f"These tests did not run: {', '.join(missing)}."
        return PartResult(NAME, "not_tested", reason, measurements)
    open_kinds = [label for kind, label in KINDS.items() if kind not in clients]
    if open_kinds:
        reason = wrong_record or (
            "Two real clients still have to be tried."
            if len(open_kinds) == len(KINDS)
            else f"The {open_kinds[0]} still has to be tried."
        )
        reason = f"All automatic checks passed. {reason} See {GUIDE}."
        return PartResult(NAME, "not_tested", reason, measurements)
    names = " and ".join(f"{c.name} {c.version}" for c in clients.values())
    reason = f"All automatic checks passed on this machine. The owner recorded that {names} work."
    return PartResult(NAME, "passed", reason, measurements)


def _list(value: object) -> list[object]:
    return list(value) if isinstance(value, list) else []
