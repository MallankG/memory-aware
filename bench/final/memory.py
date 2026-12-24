"""Real memory use of the service under mixed work, read from the running service."""

from pathlib import Path

from .part import PartResult
from .real import SERVICE_TESTS
from .tests import run_tests

NAME = "memory"
TEST = "tests/e2e/test_memory.py"


def run(out: Path, *, quick: bool) -> PartResult:
    tests = run_tests(out / NAME, [TEST], SERVICE_TESTS, 3 * 3600.0)
    measurements = tests.measurements()
    for record in tests.records:
        measurements |= record.properties
    if quick:
        found = tests.problem or "It worked."
        return PartResult(NAME, "not_tested", f"Quick run. {found}", measurements)
    if tests.problem:
        return PartResult(NAME, "failed", tests.problem, measurements)
    reason = "Memory in use stayed within the budget, and every reservation was released."
    return PartResult(NAME, "passed", reason, measurements)
