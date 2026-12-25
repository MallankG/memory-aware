"""The final tests, one by one. Without a name, this shows all of them and starts nothing:

    uv run python -m bench.final

    uv run python -m bench.final g1_uniform

A long test pauses after about an hour. The same command continues it. Finished work is kept as
long as the engine, the machine and the settings are the same.
"""

import argparse
import hashlib
import importlib
import importlib.util
import os
import pkgutil
import re
import subprocess
import sys
import time
import traceback
from collections.abc import Collection, Iterator, Sequence
from contextlib import contextmanager, suppress
from pathlib import Path

from filelock import FileLock, Timeout

import bench.final as package
from engine_app.contracts.codec import to_json

from ..environment import UNKNOWN
from . import sitting
from .part import PartResult, counts, load, result_path, save
from .progress import log_to, say
from .report import Facts, write_report
from .requirements import State, check, look
from .settings import FinalSettings, load_settings
from .sitting import DEFAULT_MINUTES, Paused, Sitting
from .speed import CALIBRATION, TRACES, adopt, rounds_done

OUT = Path("bench-results/final")
COVERS = {
    "g4_decisions": "Gate G4: decision times under load",
    "correctness": "Output correctness",
    "memory": "Real memory use of the service",
    "pressure": "Pressure, overload and recovery",
    "g1_padding": "Gate G1: peak memory of prompts with different lengths",
    "g1_uniform": "Gate G1: speed with many equal jobs",
    "g1_mixed": "Gate G1: waiting times beside a long review",
    "g2_service": "Gate G2: the service, its clients, recovery, offline use",
    "g3_platforms": "Gate G3: three operating systems",
    "g4_service": "The service under load: two models, a lower budget, a pause",
    "g4_short_run": "Two hours of mixed work, to find leaks early",
    "g4_endurance": "Gate G4: 8 hours of mixed work",
}
"""In this order, short tests first and the 8-hour run at the end."""
TIMES = {
    "g4_decisions": "minutes",
    "g1_mixed": "about 40 min a round, 5 rounds",
    "g4_short_run": "2 h and preparation, in one piece",
    "g4_endurance": "8 h and preparation, in one piece",
}
"""Estimates. The others have not been timed yet. A measured time replaces these."""
IN_PIECES = {*TRACES, "g2_service", "g3_platforms", "g4_service"}
"""These can pause."""
LONGEST = "g4_endurance"
ALWAYS_ASKED = {"g2_service"}
"""Its result follows the owner's record of clients. It keeps its own finished tests."""
SECONDS = "seconds.txt"
WORTH_NOTING_S = 10.0
"""Judging finished measurements again is quicker, and says nothing about the test."""


def part_names() -> list[str]:
    """The parts above, then any other gate module in this folder."""
    found = [m.name for m in pkgutil.iter_modules(package.__path__)]
    return [*COVERS, *(n for n in sorted(found) if re.match(r"g\d_", n) and n not in COVERS)]


def run_part(name: str, out: Path, quick: bool) -> PartResult:
    """A part that breaks has failed. It never stops the others."""
    module = f"{package.__name__}.{name}"
    if importlib.util.find_spec(module) is None:
        return PartResult(name, "not_tested", "This part is not in this version of the code.")
    folder = out / name
    folder.mkdir(parents=True, exist_ok=True)
    try:
        result = importlib.import_module(module).run(out, quick=quick)
        if not isinstance(result, PartResult) or result.name != name:
            raise TypeError("the part returned no result of its own")
    except Paused as pause:
        return PartResult(name, "not_tested", str(pause))
    except Exception as error:
        # The text may hold a path, so the report names the type only.
        text = traceback.format_exc()
        (folder / "crash.txt").write_text(text, encoding="utf-8")
        print(text, file=sys.stderr)
        reason = f"The part crashed ({type(error).__name__}). See {name}/crash.txt."
        return PartResult(name, "failed", reason)
    if quick and result.status != "not_tested":
        reason = f"Quick run, {result.status}: {result.reason}"
        return PartResult(name, "not_tested", reason, result.measurements, result.machine)
    return result


def set_aside(out: Path, name: str) -> None:
    """Move everything of this part to a new name. Data is never deleted or mixed."""
    folder, result = out / name, result_path(out, name)
    if not folder.exists() and not result.exists():
        return
    number = 1
    while (old := out / f"{name}.old-{number}").exists():
        number += 1
    folder.mkdir(exist_ok=True)
    if result.exists():
        result.replace(folder / "result.json")
    folder.replace(old)


def claim(out: Path, name: str, key: str, again: bool) -> None:
    """Make sure that the raw data in the folder of this part belongs to `key`."""
    mark = out / name / "key.txt"
    if again or not mark.exists() or not counts(mark.read_text("utf-8"), key):
        set_aside(out, name)
        mark.parent.mkdir(parents=True, exist_ok=True)
        mark.write_text(key, encoding="utf-8")


def key_of(state: State, settings: FinalSettings, quick: bool) -> str:
    facts = f"{to_json(state.machine).decode()}\n{settings.text}\n{quick}"
    return f"{state.code} {hashlib.sha256(facts.encode()).hexdigest()[:16]}"


def run_all(
    out: Path,
    parts: Sequence[str],
    quick: bool,
    again: Collection[str],
    state: State,
    settings: FinalSettings,
    notes: Sequence[str] = (),
) -> list[PartResult]:
    """Run what is missing and write the report after every part."""
    key = key_of(state, settings, quick)
    results: dict[str, PartResult] = {}

    def report() -> None:
        shown = []
        for name in part_names():
            saved = results.get(name) or load(out, name, key)
            shown.append(saved or PartResult(name, "not_tested", "Not run yet.", {}, state.machine))
        old = [f"{p.name} holds an earlier attempt that does not count here." for p in _old(out)]
        facts = Facts(state.code, state.machine, settings.text, quick, (*notes, *old))
        write_report(shown, COVERS, facts, out)

    report()
    claim(out, CALIBRATION.parts[0], key, again=False)
    for number, name in enumerate(parts, 1):
        if number > 1 and sitting.current.is_over():
            say(f"Enough for now. Not started: {', '.join(parts[number - 1 :])}")
            break
        say(f"[{number}/{len(parts)}] {name}: {COVERS.get(name, '')}")
        saved = None if name in again else load(out, name, key)
        # A part that could not be tested may work now.
        if saved is None or saved.status == "not_tested" or name in ALWAYS_ASKED:
            claim(out, name, key, name in again)
            with timed(out / name / SECONDS):
                saved = run_part(name, out, quick)
            save(saved, out, key)
        else:
            say("  already done")
        results[name] = saved
        say(f"  {saved.status.replace('_', ' ')}: {saved.reason}")
        report()
    return list(results.values())


@contextmanager
def timed(file: Path) -> Iterator[None]:
    """Add the time to what earlier starts of this part took."""
    began = time.monotonic()
    try:
        yield
    finally:
        took = time.monotonic() - began
        if took >= WORTH_NOTING_S:
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text(f"{_seconds(file) + took:.0f}\n", encoding="utf-8")


def _seconds(file: Path) -> float:
    with suppress(OSError, ValueError):
        return float(file.read_text("utf-8"))
    return 0.0


def overview(out: Path, names: Sequence[str], key: str) -> str:
    """Every test, how long it takes and how far it is."""
    rows = [("Test", "Time", "State", "What it checks")]
    for name in names:
        saved = load(out, name, key)
        folder = out / name
        with suppress(OSError):
            if not counts((folder / "key.txt").read_text("utf-8"), key):
                folder = out / "none"
        rounds = rounds_done(folder, name)
        if saved and saved.status != "not_tested":
            state = str(saved.status)
        elif rounds:
            state = rounds
        else:
            state = "open, see report" if saved else "started" if folder.exists() else "not started"
        length = TIMES.get(name, "not known yet")
        if (folder / SECONDS).exists():
            length = f"took {_length(_seconds(folder / SECONDS))}"
        rows.append((name, length, state, COVERS.get(name, "")))
    widths = [max(len(row[column]) for row in rows) for column in range(3)]
    lines = [
        "  ".join([*(cell.ljust(w) for cell, w in zip(row, widths, strict=False)), row[3]])
        for row in rows
    ]
    return "\n".join(lines)


def _length(seconds: float) -> str:
    return f"{seconds / 3600:.1f} h" if seconds >= 3600 else f"{max(1, round(seconds / 60))} min"


def _old(out: Path) -> list[Path]:
    return sorted(out.glob("*.old-*"))


@contextmanager
def awake() -> Iterator[None]:
    """Keep a Mac from sleeping by itself. Closing the lid still puts it to sleep."""
    if sys.platform != "darwin":
        yield
        return
    process = subprocess.Popen(["/usr/bin/caffeinate", "-ims", "-w", str(os.getpid())])  # noqa: S603
    try:
        yield
    finally:
        process.terminate()


def main(arguments: Sequence[str] | None = None) -> int:
    names = part_names()
    parser = argparse.ArgumentParser(
        prog="python -m bench.final",
        description="Run the named tests. Without a name, show all of them and start nothing.",
    )
    parser.add_argument("parts", nargs="*", metavar="TEST", help="which tests to run")
    parser.add_argument(
        "--minutes",
        type=float,
        default=DEFAULT_MINUTES,
        help="start nothing more after about this time (default: %(default)g)",
    )
    parser.add_argument("--long", action="store_true", help=f"confirms the 8 hours of {LONGEST}")
    parser.add_argument("--again", action="store_true", help="repeat these tests from the start")
    parser.add_argument("--quick", action="store_true", help="only try the tests, prove nothing")
    parser.add_argument("--out", type=Path, default=OUT, help=f"default: {OUT}")
    args = parser.parse_args(arguments)
    if unknown := [name for name in args.parts if name not in names]:
        parser.error(f"there is no test {unknown[0]!r}. Choose from: {', '.join(names)}")
    out: Path = args.out / "quick" if args.quick else args.out
    parts = [name for name in names if name in args.parts]
    try:
        settings = load_settings()
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        return 2
    state = look(out)
    if not parts:
        return show(out, names, state, settings, args.quick)
    if LONGEST in parts and not (args.long or args.quick):
        print(
            f"{LONGEST} runs for more than 8 hours in one piece. To start it, add: --long\n"
            "g4_short_run does the same work for 2 hours.",
            file=sys.stderr,
        )
        return 2
    findings = check(state, settings, parts, args.quick)
    for finding in findings:
        print(f"{'Fix this' if finding.blocks else 'Note'}: {finding.text}", file=sys.stderr)
    if any(finding.blocks for finding in findings):
        print("Nothing was started.", file=sys.stderr)
        return 2
    out.mkdir(parents=True, exist_ok=True)
    log_to(out)
    sitting.current = Sitting(args.minutes * 60)
    try:
        with FileLock(out / ".lock", timeout=0), awake():
            adopt(out, key_of(state, settings, args.quick))
            say(f"Started with: {', '.join(parts)}")
            for name in parts:
                pause = "can pause" if name in IN_PIECES else "runs in one piece"
                say(f"  {name}: {TIMES.get(name, 'time not known yet')}, {pause}")
            notes = [finding.text for finding in findings]
            again = parts if args.again else []
            results = run_all(out, parts, args.quick, again, state, settings, notes)
    except Timeout:
        print("Another final test is using this folder.", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        say("Stopped. Start the same command again to continue.")
        return 130
    print(f"Report: {out / 'final-report.md'}")
    return 0 if len(results) == len(parts) and all(r.status == "passed" for r in results) else 1


def show(
    out: Path, names: Sequence[str], state: State, settings: FinalSettings, quick: bool
) -> int:
    key = key_of(state, settings, quick)
    if out.exists():
        with suppress(Timeout), FileLock(out / ".lock", timeout=0):
            # Finished measurements from before the split only need to be judged.
            ready = adopt(out, key)
            if ready:
                run_all(out, ready, quick, [], state, settings)
                print()
    if state.code == UNKNOWN or state.code.endswith("-dirty"):
        print("The code is not a clean commit, so no earlier result counts now. See: git status\n")
    print(overview(out, names, key))
    print("\nStart one:  uv run python -m bench.final TEST")
    print(f"Report:     {out / 'final-report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
