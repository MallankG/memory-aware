"""Gate G2 needs two real clients that the owner has tried."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from bench.final import __main__ as command
from bench.final import clients, g2_service, units
from bench.final.clients import FILE
from bench.final.g2_service import NEEDED
from bench.final.part import PartResult
from bench.final.report import Facts, write_report
from bench.final.requirements import look
from bench.final.settings import load_settings
from bench.final.tests import Record, TestRun

EDITOR = {"name": "Editor X", "version": "1.2", "date": "2026-12-31", "worked": "yes", "note": ""}
SERVICE = {"service": ["the service"]}
CHAT = {**EDITOR, "name": "Chat Y", "version": "0.9"}


def record(name: str, outcome: str = "passed") -> Record:
    return Record(f"tests/x.py::{name}", outcome, 1.0, "why", "", {})


class FakeTests:
    """Stands in for pytest and counts how often it runs."""

    def __init__(self) -> None:
        self.runs: list[str] = []
        self.service = TestRun(tuple(record(name) for name in NEEDED), "")
        self.parts: TestRun | BaseException = TestRun((record("test_part"),), "")

    def __call__(self, folder: Path, tests: Sequence[str], *more: Any) -> TestRun:
        self.runs.append(folder.name)
        if tests == SERVICE["service"]:
            return self.service
        if isinstance(self.parts, BaseException):
            raise self.parts
        return self.parts


@pytest.fixture
def tests(monkeypatch: pytest.MonkeyPatch) -> FakeTests:
    stand_in = FakeTests()
    monkeypatch.setattr(g2_service, "SERVICE", SERVICE)
    monkeypatch.setattr(g2_service, "run_tests", stand_in)
    monkeypatch.setattr(units, "run_tests", stand_in)
    monkeypatch.setattr(clients, "code_version", lambda: "a" * 40)
    return stand_in


def judge(out: Path) -> PartResult:
    return g2_service.run(out, quick=False)


def fill(
    out: Path, editor: dict[str, str] | None = None, chat: dict[str, str] | None = None
) -> None:
    """Fill in the template that the final test wrote."""
    clients.write_template(out)
    head = (out / FILE).read_text("utf-8").split("[editor_extension]")[0]
    for kind, values in (("editor_extension", editor), ("chat_app", chat)):
        head += f"[{kind}]\n" + "".join(f'{k} = "{v}"\n' for k, v in (values or {}).items())
    (out / FILE).write_text(head, "utf-8")


def test_without_a_record_the_gate_is_not_tested(tmp_path: Path, tests: FakeTests) -> None:
    result = judge(tmp_path)
    assert result.status == "not_tested"
    assert result.reason == (
        "All automatic checks passed. Two real clients still have to be tried. "
        "See docs/guide/final-test.md."
    )
    assert 'worked = ""' in (tmp_path / FILE).read_text("utf-8")
    assert judge(tmp_path).reason == result.reason, "an untouched template is no record"


def test_a_good_record_passes_without_running_the_tests_again(
    tmp_path: Path, tests: FakeTests
) -> None:
    judge(tmp_path)
    fill(tmp_path, EDITOR, CHAT)
    written = (tmp_path / FILE).read_bytes()
    result = judge(tmp_path)
    assert result.status == "passed"
    assert tests.runs == ["service", "parts"]
    assert (tmp_path / FILE).read_bytes() == written, "the record is never overwritten"
    text = write_report([result], {}, Facts("a", result.machine, "", False), tmp_path).read_text()
    assert "| clients.editor extension | Editor X 1.2, worked, 2026-12-31 |" in text
    assert "| clients.chat app | Chat Y 0.9, worked, 2026-12-31 |" in text


def test_one_client_is_not_enough(tmp_path: Path, tests: FakeTests) -> None:
    fill(tmp_path, EDITOR)
    result = judge(tmp_path)
    assert result.status == "not_tested" and "The chat app still has to be tried" in result.reason


def test_a_client_that_did_not_work_fails_the_gate(tmp_path: Path, tests: FakeTests) -> None:
    fill(tmp_path, {**EDITOR, "worked": "no", "note": "No stream"})
    result = judge(tmp_path)
    assert result.status == "failed"
    assert result.reason == "The editor extension did not work: Editor X 1.2."


@pytest.mark.parametrize("name", ["commit", "machine"])
def test_a_record_for_other_code_or_another_machine_does_not_count(
    tmp_path: Path, tests: FakeTests, name: str
) -> None:
    fill(tmp_path, EDITOR, CHAT)
    lines = (tmp_path / FILE).read_text("utf-8").splitlines()
    other = [f'{name} = "other"' if line.startswith(f"{name} =") else line for line in lines]
    (tmp_path / FILE).write_text("\n".join(other), "utf-8")
    result = judge(tmp_path)
    assert result.status == "not_tested" and f"is for another {name}" in result.reason
    assert result.measurements["clients"] == {
        "editor extension": "not recorded",
        "chat app": "not recorded",
    }


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"worked": "maybe"}, 'worked must be "yes" or "no"'),
        ({"date": "yesterday"}, "date must look like"),
        ({"version": ""}, "version is missing"),
        ({"speed": "fast"}, "unknown field speed"),
        ({"note": 'a" b'}, "cannot be read"),
    ],
)
def test_a_wrong_record_says_what_to_change(
    tmp_path: Path, tests: FakeTests, change: dict[str, str], message: str
) -> None:
    fill(tmp_path, {**EDITOR, **change}, CHAT)
    result = judge(tmp_path)
    assert result.status == "not_tested" and message in result.reason


def test_automatic_checks_come_first(tmp_path: Path, tests: FakeTests) -> None:
    fill(tmp_path, EDITOR, CHAT)
    records = tests.service.records
    tests.service = TestRun((*records[1:], record(NEEDED[0], "skipped")), "")
    assert judge(tmp_path).status == "not_tested"
    tests.service = TestRun(records, "1 tests failed.")
    assert judge(tmp_path).status == "failed", "a run with skipped tests is not kept"
    tests.service = TestRun(records, "")
    assert judge(tmp_path).status == "failed", "a failed run never turns into a pass"


def test_an_interrupted_run_is_repeated_but_not_the_finished_one(
    tmp_path: Path, tests: FakeTests
) -> None:
    fill(tmp_path, EDITOR, CHAT)
    good, tests.parts = tests.parts, KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):
        judge(tmp_path)
    tests.parts = good
    assert judge(tmp_path).status == "passed"
    assert tests.runs == ["service", "parts", "parts"]


def test_the_command_judges_a_changed_record_again(
    tmp_path: Path, tests: FakeTests, monkeypatch: pytest.MonkeyPatch
) -> None:
    state, settings = look(tmp_path), load_settings()

    def start(again: Sequence[str] = ()) -> str:
        (result,) = command.run_all(tmp_path, ["g2_service"], False, again, state, settings)
        return result.status

    assert start() == "not_tested"
    fill(tmp_path, {**EDITOR, "worked": "no"}, CHAT)
    assert start() == "failed"
    (tmp_path / FILE).unlink()
    fill(tmp_path, EDITOR, CHAT)
    assert start() == start() == "passed"
    assert tests.runs == ["service", "parts"]
    assert start(["g2_service"]) == "passed"
    assert tests.runs == ["service", "parts"] * 2
