"""Existing tests in pieces. Each finished piece is saved, so a part can take many starts."""

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from engine_app.contracts.codec import from_json, to_json

from . import sitting
from .part import write_atomically
from .progress import say
from .tests import TestRun, run_tests

type Usable = Callable[[TestRun], bool]


def keep(file: Path, run: Callable[[], TestRun], usable: Usable = lambda tests: True) -> TestRun:
    """The saved tests, or new ones. An interrupted run is never saved, and a failed one stays
    failed. The runner moves the folder away for another program, another machine or --again."""
    saved = read(file)
    if saved is not None and (saved.problem or usable(saved)):
        say(f"  {file.stem}: already done")
        return saved
    with sitting.current.piece():
        tests = run()
    write_atomically(file, to_json(tests).decode())
    return tests


def read(file: Path) -> TestRun | None:
    try:
        return from_json(TestRun, file.read_bytes())
    except (OSError, ValueError):
        return None


def run_units(
    folder: Path,
    units: Mapping[str, Sequence[str]],
    environment: Mapping[str, str],
    timeout_s: float,
    usable: Usable = lambda tests: True,
) -> TestRun:
    """All pieces as one run. Raises Paused when it is time to stop."""
    done = []
    for number, (name, tests) in enumerate(units.items(), 1):

        def run(name: str = name, tests: Sequence[str] = tests, number: int = number) -> TestRun:
            say(f"  piece {number} of {len(units)}: {name}")
            return run_tests(folder / name, tests, environment, timeout_s)

        done.append(keep(folder / f"{name}.json", run, usable))
    return join(done)


def join(runs: Sequence[TestRun]) -> TestRun:
    records = tuple(record for run in runs for record in run.records)
    # A piece without a single passed test is fine if another piece has some.
    skipped = "Every test was skipped."
    problems = [run.problem for run in runs if run.problem and run.problem != skipped]
    if not problems and runs and not any(r.outcome == "passed" for r in records):
        problems = [skipped]
    return TestRun(records, " ".join(dict.fromkeys(problems)))
