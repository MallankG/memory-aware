"""Gate G2: the whole service with the real model, and the checks of its parts on this Mac.

Two real clients belong to the gate, and only the owner can try them. Finished tests are kept, so
a new record is judged at the next start without repeating them.
"""

from collections.abc import Callable
from pathlib import Path

from engine_app.contracts.codec import from_json, to_json

from .clients import KINDS, Client, WrongRecord, read_clients, write_template
from .part import PartResult, write_atomically
from .real import MODEL, SERVICE_TESTS
from .tests import TestRun, run_tests

NAME = "g2_service"
PARTS = tuple(
    f"tests/{name}"
    for name in ("worker", "gateway", "config", "catalog", "cli", "ui", "platforms/common")
)
SERVICE = (
    "tests/e2e",
    "--ignore=tests/e2e/test_memory.py",
    "--ignore=tests/e2e/platforms",  # Runs in g3_platforms.
)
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
        print(f"  the service with {MODEL}. Measuring its memory comes first", flush=True)
        return run_tests(folder / "service", SERVICE, SERVICE_TESTS, SERVICE_S)

    def run_parts() -> TestRun:
        print("  the checks of the service parts", flush=True)
        return run_tests(folder / "parts", PARTS)

    service = keep(folder / "service.json", run_service, lambda tests: not not_run(tests))
    parts = keep(folder / "parts.json", run_parts)
    try:
        return judge(service, parts, read_clients(out))
    except WrongRecord as problem:
        return judge(service, parts, {}, str(problem))


def keep(
    file: Path, run: Callable[[], TestRun], usable: Callable[[TestRun], bool] = lambda tests: True
) -> TestRun:
    """The saved tests, or new ones. An interrupted run is never saved, and a failed one stays
    failed. The runner moves the folder away for other code, another machine or --again."""
    try:
        saved = from_json(TestRun, file.read_bytes())
        if saved.problem or usable(saved):
            print(f"  {file.stem}: finished tests are used again", flush=True)
            return saved
    except (OSError, ValueError):
        pass
    tests = run()
    write_atomically(file, to_json(tests).decode())
    return tests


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
