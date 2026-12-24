"""The final heavy test. One command, one report:

    uv run python -m bench.final

Start the same command again after an interruption. Finished parts are kept if the commit, the
machine and the settings are the same.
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
import traceback
from collections.abc import Collection, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

from filelock import FileLock, Timeout

import bench.final as package
from engine_app.contracts.codec import to_json

from .part import PartResult, load, result_path, save
from .report import Facts, write_report
from .requirements import State, check, look
from .settings import FinalSettings, load_settings

OUT = Path("bench-results/final")
COVERS = {
    "correctness": "Output correctness",
    "g1_proof": "Gate G1: speed and peak memory against two baselines",
    "g2_service": "Gate G2: the service, its clients, recovery, offline use",
    "memory": "Real memory use of the service",
    "pressure": "Pressure, overload and recovery",
    "g3_platforms": "Gate G3: three operating systems",
    "g4_load": "Gate G4, first half: decision times under load",
    "g4_endurance": "Gate G4, second half: the 24-hour run",
}
"""In this order. Speed comes early, and the 24-hour run at the end."""
ALWAYS_ASKED = {"g2_service"}
"""Its result follows the owner's record of clients. It keeps its own finished tests."""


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
    if again or not mark.exists() or mark.read_text("utf-8") != key:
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
    for number, name in enumerate(parts, 1):
        print(f"[{number}/{len(parts)}] {name}", flush=True)
        saved = None if name in again else load(out, name, key)
        # A part that could not be tested may work now.
        if saved is None or saved.status == "not_tested" or name in ALWAYS_ASKED:
            claim(out, name, key, name in again)
            saved = run_part(name, out, quick)
            save(saved, out, key)
        else:
            print("  already done", flush=True)
        results[name] = saved
        print(f"  {saved.status}: {saved.reason}", flush=True)
        report()
    return list(results.values())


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
        prog="python -m bench.final", description="Run every heavy test and write one report."
    )
    parser.add_argument("--out", type=Path, default=OUT, help=f"default: {OUT}")
    parser.add_argument("--quick", action="store_true", help="try each part, prove nothing")
    parser.add_argument("--parts", nargs="+", choices=names, metavar="PART", help="only these")
    parser.add_argument("--skip", nargs="+", choices=names, metavar="PART", help="not these")
    parser.add_argument(
        "--again", nargs="+", choices=names, metavar="PART", help="repeat a finished part"
    )
    parser.add_argument("--list", action="store_true", help="list the parts and stop")
    args = parser.parse_args(arguments)
    if args.list:
        for name in names:
            print(f"{name:14} {COVERS.get(name, '')}")
        return 0
    out: Path = args.out / "quick" if args.quick else args.out
    skipped = args.skip or []
    parts = [n for n in names if n in (args.parts or names) and n not in skipped]
    try:
        settings = load_settings()
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        return 2
    state = look(out)
    findings = check(state, settings, parts, args.quick)
    for finding in findings:
        print(f"{'Fix this' if finding.blocks else 'Note'}: {finding.text}", file=sys.stderr)
    if any(finding.blocks for finding in findings):
        print("Nothing was started.", file=sys.stderr)
        return 2
    out.mkdir(parents=True, exist_ok=True)
    try:
        with FileLock(out / ".lock", timeout=0), awake():
            notes = [finding.text for finding in findings]
            results = run_all(out, parts, args.quick, args.again or [], state, settings, notes)
    except Timeout:
        print("Another final test is using this folder.", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\nStopped. Start the same command again to continue.", file=sys.stderr)
        return 130
    print(f"Report: {out / 'final-report.md'}")
    return 0 if all(r.status == "passed" for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
