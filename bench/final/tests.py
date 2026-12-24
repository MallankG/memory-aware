"""Runs existing tests as evidence, in a process of their own."""

import json
import os
import signal
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

from . import pytest_record

ROOT = Path(__file__).parents[2]
CLEAN_UP_S = 120.0


@dataclass(frozen=True, slots=True)
class Record:
    test: str
    outcome: str
    seconds: float
    reason: str
    printed: str
    properties: Mapping[str, object]

    @property
    def name(self) -> str:
        return self.test.rpartition("::")[2]


@dataclass(frozen=True, slots=True)
class TestRun:
    __test__ = False
    records: tuple[Record, ...]
    problem: str
    """Why this run is no proof. Empty if every test that ran has passed."""

    def named(self, outcome: str) -> list[Record]:
        return [r for r in self.records if r.outcome == outcome]

    def measurements(self) -> dict[str, object]:
        return {
            "tests_passed": len(self.named("passed")),
            "tests_failed": [f"{r.name}: {r.reason}" for r in self.named("failed")],
            "not_tested": [f"{r.name}: {r.reason}" for r in self.named("skipped")],
            "printed": {r.name: r.printed for r in self.records if r.printed},
        }


def run_tests(
    folder: Path,
    tests: Sequence[str],
    environment: Mapping[str, str] | None = None,
    timeout_s: float = 3600.0,
) -> TestRun:
    """Run pytest on `tests`. The whole output stays in `folder`, only outcomes are returned."""
    folder.mkdir(parents=True, exist_ok=True)
    record = folder / "tests.jsonl"
    record.unlink(missing_ok=True)
    # Settings of the user's shell must not change what is tested.
    env = {k: v for k, v in os.environ.items() if not k.startswith("ENGINE_")}
    env |= {pytest_record.FILE: str(record.resolve()), **(environment or {})}
    command = [sys.executable, "-m", "pytest", "-p", pytest_record.__name__, "-v", *tests]
    with (folder / "pytest.log").open("wb") as log:
        process = subprocess.Popen(  # noqa: S603 - fixed arguments
            command, cwd=ROOT, env=env, stdout=log, stderr=log, start_new_session=True
        )
        try:
            code = process.wait(timeout_s)
        except subprocess.TimeoutExpired:
            code = None
        finally:
            # Also after Ctrl-C. The tests must end the services they started.
            _end(process)
    records = tuple(_read(record))
    return TestRun(records, _problem(code, records, timeout_s))


def _end(process: subprocess.Popen[bytes]) -> None:
    if process.poll() is not None:
        return
    if sys.platform == "win32":
        process.terminate()
    else:
        with suppress(ProcessLookupError):
            process.send_signal(signal.SIGINT)
    deadline = time.monotonic() + CLEAN_UP_S
    while process.poll() is None and time.monotonic() < deadline:
        time.sleep(0.1)
    process.kill()
    process.wait()


def _read(file: Path) -> list[Record]:
    if not file.exists():
        return []
    records = []
    for line in file.read_text("utf-8").splitlines():
        with suppress(ValueError):  # The last line may be cut off if the run was killed.
            records.append(Record(**json.loads(line)))
    return records


def _problem(code: int | None, records: Sequence[Record], timeout_s: float) -> str:
    failed = sum(r.outcome == "failed" for r in records)
    if code is None:
        return f"The tests took more than {timeout_s / 60:g} minutes."
    if failed:
        return f"{failed} tests failed."
    if code != 0:
        return f"The tests could not run (exit code {code}). See pytest.log."
    if not any(r.outcome == "passed" for r in records):
        return "Every test was skipped."
    return ""
