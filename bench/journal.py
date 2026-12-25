"""Keeps the finished rounds of one benchmark on disk, so that a stopped one can continue.

A round is one run of every system. Only whole rounds are kept, because the systems of a pair
must share the state of the machine. A round that was stopped is run again from its start, and its
files stay as evidence. Which rounds count never depends on their results.

A run that broke by itself is a result like any other. It is kept and never repeated.
"""

import json
import os
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, replace
from pathlib import Path

from engine_app.contracts.codec import from_json, to_json
from engine_app.memory import CalibrationTable

from .environment import Condition
from .metrics import RunResult
from .trace import Trace


class Stopped(Exception):
    """The benchmark cannot go on now. The message says what to do. Finished rounds are safe."""


@dataclass(frozen=True, slots=True)
class Entry:
    """One run and the state of the machine around it."""

    before: Condition
    after: Condition
    slept_s: float
    """How long the machine slept during the run."""
    result: RunResult
    problem: str = ""
    """Why the round had to stop here."""


@dataclass(frozen=True, slots=True)
class Prepared:
    """Made once. Every round must use the same arrival times and the same memory prices."""

    trace: Trace
    calibration: CalibrationTable | None = None


class Journal:
    """The caller must use a new folder for another commit, machine, model or setting."""

    def __init__(
        self,
        folder: Path,
        check: Callable[[Entry], str] = lambda entry: "",
        piece: Callable[[], AbstractContextManager[None]] = nullcontext,
    ) -> None:
        self._folder = folder
        self._check = check
        """Looks at every new run and returns why the benchmark must stop, or nothing."""
        self._piece = piece
        """Is around every new round, and may raise Stopped before it starts."""

    def prepared(self) -> Prepared | None:
        try:
            return from_json(Prepared, (self._folder / "prepared.json").read_bytes())
        except (OSError, ValueError):
            return None

    def prepare(self, prepared: Prepared) -> None:
        self._folder.mkdir(parents=True, exist_ok=True)
        part = self._folder / "prepared.part"
        part.write_bytes(to_json(prepared))
        part.replace(self._folder / "prepared.json")

    def round(
        self, run: int, targets: Sequence[str], execute: Callable[[str], Entry]
    ) -> list[Entry]:
        """The saved round, or a new one."""
        tries = sorted(self._folder.glob(f"round-{run:02}-try-*.jsonl"))
        for path in tries:
            entries = _read(path)
            if _complete(entries, targets):
                return entries
        with self._piece():
            return self._run(run, len(tries) + 1, targets, execute)

    def finished_rounds(self, targets: int) -> int:
        whole = set()
        for path in self._folder.glob("round-*-try-*.jsonl"):
            if sum(not e.problem for e in _read(path)) == targets:
                whole.add(path.name[: len("round-00")])
        return len(whole)

    def _run(
        self, run: int, attempt: int, targets: Sequence[str], execute: Callable[[str], Entry]
    ) -> list[Entry]:
        entries = []
        with (self._folder / f"round-{run:02}-try-{attempt:02}.jsonl").open("xb") as file:
            for target in targets:
                entry = execute(target)
                entry = replace(entry, problem=self._check(entry))
                file.write(json.dumps(json.loads(to_json(entry))).encode() + b"\n")
                file.flush()
                os.fsync(file.fileno())
                if entry.problem:
                    raise Stopped(entry.problem)
                entries.append(entry)
        return entries

    def stopped_rounds(self, targets: int) -> list[str]:
        """Every round that does not count, for the report."""
        found = []
        for path in sorted(self._folder.glob("round-*-try-*.jsonl")):
            entries = _read(path)
            done = sum(not e.problem for e in entries)
            if done < targets:
                why = next((e.problem for e in entries if e.problem), "The test was interrupted.")
                found.append(f"{path.stem}: {done} of {targets} runs were done. {why}")
        return found


def _read(path: Path) -> list[Entry]:
    entries = []
    for line in path.read_bytes().splitlines():
        try:
            entries.append(from_json(Entry, line))
        except ValueError:  # Cut off by a crash.
            break
    return entries


def _complete(entries: Sequence[Entry], targets: Sequence[str]) -> bool:
    names = [e.result.target for e in entries if not e.problem]
    return names == list(targets)
