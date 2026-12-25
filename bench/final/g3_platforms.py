"""Gate G3: the service on macOS, Linux and Windows.

One computer can only show its own system, so a single run never passes the gate. Run the final
test on all three, with the same commit. Then put their result files together:

    uv run --no-sync python -m bench.final.g3_platforms macos.json linux.json windows.json

Each file is `g3_platforms.json` from the output folder of one computer.
"""

import json
import re
import subprocess
import sys
import traceback
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

from engine_app import discovery
from engine_app.catalog import CatalogError
from engine_app.cli import wiring
from engine_app.contracts.codec import from_json, to_json
from engine_app.contracts.errors import ApiError
from engine_app.contracts.platform import Platform
from engine_app.platforms.common.system_clock import SystemClock

from ..environment import UNKNOWN, code_version
from . import pressure_marks, sitting
from .part import PartResult, Status, save, write_atomically
from .progress import say
from .tests import ROOT, TestRun, run_tests

NAME = "g3_platforms"
COMBINED = "g3_combined"
SYSTEMS = {"darwin": "macos", "linux": "linux", "win32": "windows"}
MODEL = "coder-1.5b"
"""The smallest in the catalog, so that every supported computer can run it."""
DEMONSTRATION = "tests/e2e/platforms"
STEPS = (
    "test_demonstration_1_2_3_and_6",
    "test_demonstration_4",
    "test_demonstration_5",
    "test_plt_01",
)
"""All must pass. A skipped one is no pass."""
FOR_OTHER_SYSTEMS = re.compile(
    r"^(for the other systems|POSIX only|needs (macOS|Linux|Windows)"
    r"|the stand-in needs POSIX files|the real system is tested there)$"
)
"""Reasons of tests that say nothing about this system. Leaving them out is no gap."""
BY_HAND = (
    "What happens to the worker when the GPU fails or runs out of memory.",
    "The installation from written steps on a clean computer.",
)
_OS_NAMES = re.compile(
    r"\b(sys\.platform|os\.name|platform\.system|darwin|macos|linux|win32|windows)\b", re.IGNORECASE
)
_PROBE = (
    "import json; from engine_app.discovery import backends; p = backends()['llamacpp'].probe(); "
    "print(json.dumps([p.ok, p.reason]))"
)


@dataclass(frozen=True, slots=True)
class Check:
    name: str
    status: Status
    reason: str
    gate: bool = True
    """Gate G3 needs it. The others are reported only, but none may fail."""
    crashed: bool = False
    measurements: Mapping[str, object] = field(default_factory=dict)


def run(out: Path, *, quick: bool) -> PartResult:
    system = SYSTEMS.get(sys.platform)
    if system is None:
        return PartResult(NAME, "not_tested", "This system is not one of the three.")
    folder = out / NAME
    folder.mkdir(parents=True, exist_ok=True)
    checks = []
    for name, gate, work in plan(system, folder, quick):
        say(f"  {name}")
        checks.append(replace(_kept(name, folder, work), gate=gate))
        say(f"    {checks[-1].status}: {checks[-1].reason}")
    return judge(system, code_version(), checks, quick)


type Work = Callable[[], Check]


def plan(system: str, folder: Path, quick: bool) -> list[tuple[str, bool, Work]]:
    """Name, whether the gate needs it, and what to do. Pressure comes last, and never quickly."""

    def tests(name: str, *paths: str, **environment: str) -> Work:
        return lambda: suite(name, run_tests(folder / name, paths, environment))

    platform_tests = f"tests/platforms/{system}"
    found: list[tuple[str, bool, Work]] = [
        ("policy", True, policy),
        (
            "platform_conformance",
            True,
            tests(
                "platform_conformance",
                f"{platform_tests}/test_{system}_platform.py::TestNative",
            ),
        ),
        ("llamacpp_conformance", True, tests("llamacpp_conformance", _tiny("llamacpp"))),
    ]
    if system != "windows":  # MLX has no supported build for Windows, see PRD section 4.
        found.append(("mlx_conformance", True, tests("mlx_conformance", _tiny("mlx"))))
    if quick:
        found.append(
            ("demonstration", True, tests("demonstration", DEMONSTRATION, "-k", "demonstration_4"))
        )
        return found
    return [
        *found,
        ("platform_details", False, tests("platform_details", platform_tests)),
        ("backend_on_gpu", True, lambda: backend_on_gpu(system, folder)),
        ("demonstration", True, lambda: demonstration(folder)),
        ("pressure_marks", False, lambda: marks(system, folder)),
    ]


def _tiny(backend: str) -> str:
    return f"tests/backends/{backend}/test_{backend}_conformance.py::TestTinyModel"


def _kept(name: str, folder: Path, work: Work) -> Check:
    """The saved check, or a new one. One that could not be tested may work now."""
    file = folder / f"{name}-check.json"
    with suppress(OSError, ValueError):
        saved = from_json(Check, file.read_bytes())
        if saved.status != "not_tested":
            return saved
    with sitting.current.piece():
        check = _guarded(name, folder, work)
    write_atomically(file, to_json(check).decode())
    return check


def _guarded(name: str, folder: Path, work: Work) -> Check:
    """A check that breaks has failed. It never stops the others."""
    try:
        return replace(work(), name=name)
    except Exception as error:
        (folder / f"{name}-crash.txt").write_text(traceback.format_exc(), encoding="utf-8")
        reason = f"It crashed ({type(error).__name__}). See {NAME}/{name}-crash.txt."
        return Check(name, "failed", reason, crashed=True)


# Checks


def suite(name: str, tests: TestRun, needed: Sequence[str] = ()) -> Check:
    """Passed only if nothing failed and nothing that concerns this system was skipped."""
    values = tests.measurements()
    for r in tests.records:
        if r.properties:
            values.setdefault("values", {})[r.name] = dict(r.properties)  # type: ignore[index]
    skipped = [r for r in tests.named("skipped") if not FOR_OTHER_SYSTEMS.match(r.reason)]
    values["not_tested"] = [f"{r.name}: {r.reason}" for r in skipped]
    passed = tests.named("passed")
    if tests.problem and not (skipped and not passed and not tests.named("failed")):
        return Check(name, "failed", tests.problem, measurements=values)
    missing = [need for need in needed if not any(r.name.startswith(need) for r in passed)]
    if skipped or missing:
        why = f"{len(skipped)} tests were skipped: {skipped[0].reason}." if skipped else ""
        reason = why or f"These tests did not run: {', '.join(missing)}."
        return Check(name, "not_tested", reason, measurements=values)
    return Check(name, "passed", f"{len(passed)} tests passed.", measurements=values)


def policy(folder: Path = ROOT / "src" / "engine_app" / "policy") -> Check:
    """The gate allows no rule for a single operating system."""
    files = sorted(folder.rglob("*.py"))
    naming = [f.name for f in files if _OS_NAMES.search(f.read_text(encoding="utf-8"))]
    if naming or not files:
        return Check("", "failed", f"The policy names an operating system: {', '.join(naming)}.")
    return Check("", "passed", f"None of the {len(files)} policy files names an operating system.")


def llamacpp_gpu() -> tuple[bool, str]:
    """Whether llama.cpp uses a GPU here, and why not. Asked in a process of its own, because
    the answer can keep a part of the GPU memory."""
    done = subprocess.run(  # noqa: S603 - fixed arguments
        [sys.executable, "-c", _PROBE], cwd=ROOT, capture_output=True, text=True, timeout=300
    )
    if done.returncode != 0:
        return False, "llama.cpp could not be asked for a GPU"
    ok, reason = json.loads(done.stdout.splitlines()[-1])
    return ok and not reason, reason


def model_path(backend: str) -> Path:
    """Installs the model if it is missing. Checked in full by the catalog after the download."""
    catalog = wiring.catalog(wiring.platform())
    try:
        return catalog.resolve(MODEL, backend).path
    except ApiError:
        say(f"    downloading {MODEL} for {backend}")
        return catalog.pull(MODEL, backend).path


def backend_on_gpu(system: str, folder: Path) -> Check:
    """The whole test folder of the backend that this system uses, on its GPU, real model too."""
    if system != "macos":
        gpu, why = llamacpp_gpu()
        if not gpu:
            return Check("", "not_tested", f"{why[:1].upper()}{why[1:]}.")
    backend = "mlx" if system == "macos" else "llamacpp"
    try:
        model = model_path(backend)
    except CatalogError as error:
        return Check("", "not_tested", f"The model could not be installed. {error}")
    prefix = f"ENGINE_TEST_{backend.upper()}"
    environment = {f"{prefix}_DEVICE": "gpu", f"{prefix}_MODEL": str(model)}
    tests = run_tests(folder / "backend_on_gpu", [f"tests/backends/{backend}"], environment)
    return suite("", tests)


def demonstration(folder: Path) -> Check:
    """On the GPU if there is one, because that is what the service does by itself."""
    from engine_app.catalog import default_backend

    try:
        model_path(default_backend())
    except CatalogError as error:
        return Check("", "not_tested", f"The model could not be installed. {error}")
    tests = run_tests(
        folder / "demonstration", [DEMONSTRATION], {"ENGINE_E2E_MODEL": MODEL}, 4 * 3600.0
    )
    return suite("", tests, STEPS)


def marks(system: str, folder: Path) -> Check:
    platform = _native_platform(system, folder)
    try:
        recording, proposal = pressure_marks.measure(
            folder / "pressure_marks", platform, SystemClock()
        )
    except pressure_marks.NotMeasured as problem:
        return Check("", "not_tested", str(problem))
    values = pressure_marks.summary(recording, proposal)
    p, s = proposal.marks, proposal.shipped
    if recording.source != "native":
        reason = "The system gives no pressure signal here, so only available memory was recorded."
        return Check("", "not_tested", reason, measurements=values)
    reason = (
        f"Proposed marks: low {p.low}%, critical {p.critical}%, recover {p.recover}%. "
        f"In use: {s.low}%, {s.critical}%, {s.recover}%. Nothing was changed."
    )
    return Check("", "passed", reason, measurements=values)


def _native_platform(system: str, folder: Path) -> Platform:
    plugin = discovery.platforms()[system]
    if system == "macos" and plugin.create().pressure_source != "native":
        from engine_app.platforms.macos.adapter import MacPlatform

        helper = folder / "engine-pressure-helper"
        script = str(ROOT / "native" / "macos" / "build.sh")
        subprocess.run(["/bin/sh", script, str(helper)], timeout=300, check=False)  # noqa: S603
        if helper.exists():
            return MacPlatform(helper=helper)
    return plugin.create()


# Results


def judge(system: str, commit: str, checks: Sequence[Check], quick: bool) -> PartResult:
    failed = [c for c in checks if c.status == "failed"]
    open_here = [c for c in checks if c.gate and c.status != "passed"]
    clean = commit != UNKNOWN and not commit.endswith("-dirty")
    complete = not quick and not failed and not open_here and bool(checks) and clean
    others = [name for name in SYSTEMS.values() if name != system]
    gaps = [f"{system}, {c.name}: {c.reason}" for c in checks if c.status == "not_tested"]
    for c in checks:
        skipped = c.measurements.get("not_tested")
        gaps += [f"{system}, {c.name}: {s}" for s in skipped] if isinstance(skipped, list) else []
    gaps += [f"{system}: {text}" for text in BY_HAND]
    gaps += [f"{name}: nothing was tested on this system." for name in others]
    measurements: dict[str, object] = {
        "commit": commit,
        "system": system,
        "complete": complete,
        "checks": {c.name: asdict(c) for c in checks},
        "not_tested": gaps,
    }

    def result(status: Status, reason: str) -> PartResult:
        return PartResult(NAME, status, reason, measurements)

    named = "; ".join(f"{c.name}: {c.reason}" for c in failed)
    if quick and not any(c.crashed for c in failed):
        return result("not_tested", f"Quick run on {system}. {named or 'What ran has passed.'}")
    if failed:
        return result("failed", f"On {system}, {named}")
    still = f"Still open: {' and '.join(others)}."
    if open_here:
        text = "; ".join(f"{c.name}: {c.reason}" for c in open_here)
        return result("not_tested", f"Not everything ran on {system}. {text} {still}")
    if not clean:
        return result(
            "not_tested", f"The code is not a clean commit, so this cannot count. {still}"
        )
    return result("not_tested", f"Everything the gate needs passed on {system}. {still}")


def combine(results: Sequence[PartResult]) -> PartResult:
    """The gate itself. Every system must be complete, all with the same commit."""
    found = {str(r.measurements.get("system")): r for r in results if r.name == NAME}
    commits = {str(r.measurements.get("commit")) for r in found.values()}
    reasons = {name: r.reason for name, r in found.items()}
    machines = {name: asdict(r.machine) for name, r in found.items()}
    values = {"systems": reasons, "commits": sorted(commits), "machines": machines}
    if len(found) != len(results):
        text = "Give one result of this part for each system, not two of the same."
        return PartResult(COMBINED, "not_tested", text, values)
    if failed := [name for name, r in found.items() if r.status == "failed"]:
        return PartResult(COMBINED, "failed", f"Failed on {', '.join(failed)}.", values)
    still = [
        name
        for name in SYSTEMS.values()
        if name not in found or found[name].measurements.get("complete") is not True
    ]
    if still:
        return PartResult(COMBINED, "not_tested", f"Still open: {', '.join(still)}.", values)
    if len(commits) != 1:
        return PartResult(COMBINED, "not_tested", "The results are of different commits.", values)
    return PartResult(COMBINED, "passed", "Complete on macOS, Linux and Windows.", values)


def main(arguments: Sequence[str]) -> int:
    if not arguments:
        print(__doc__)
        return 2
    try:
        results = [from_json(PartResult, Path(name).read_bytes()) for name in arguments]
    except (OSError, ValueError, TypeError) as error:
        print(f"A result file cannot be read: {error}", file=sys.stderr)
        return 2
    result = combine(results)
    path = save(result, Path.cwd())
    print(f"{result.status}: {result.reason}\nWritten to {path.name}")
    return 0 if result.status == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
