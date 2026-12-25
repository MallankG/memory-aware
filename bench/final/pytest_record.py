"""A pytest plugin that writes one JSON line per test, so nothing is lost if the run dies."""

import json
import os
from pathlib import Path

import pytest

FILE = "ENGINE_FINAL_TEST_RECORD"
NOW = ".now"
"""Added to the name of that file."""


def pytest_runtest_logreport(report: pytest.TestReport) -> None:
    if report.when != "call" and report.outcome == "passed":
        return
    reason = ""
    if isinstance(report.longrepr, tuple):  # Skipped: file, line and reason.
        reason = str(report.longrepr[2]).removeprefix("Skipped: ")
    elif report.longrepr is not None:
        crash = getattr(report.longrepr, "reprcrash", None)
        reason = str(crash.message if crash else report.longrepr).split("\n", 1)[0]
    line = {
        "test": report.nodeid,
        "outcome": report.outcome,
        "seconds": round(report.duration, 3),
        "reason": reason.replace(str(Path.home()), "~"),
        "printed": report.capstdout.strip().replace(str(Path.home()), "~"),
        "properties": dict(report.user_properties),
    }
    with Path(os.environ[FILE]).open("a", encoding="utf-8") as file:
        file.write(json.dumps(line) + "\n")


# For the progress bar. The first line is the number of tests, then one name for every start.


def pytest_collection_finish(session: pytest.Session) -> None:
    _note(str(len(session.items)))


def pytest_runtest_logstart(nodeid: str) -> None:
    _note(nodeid)


def _note(line: str) -> None:
    with Path(os.environ[FILE] + NOW).open("a", encoding="utf-8") as file:
        file.write(line + "\n")
