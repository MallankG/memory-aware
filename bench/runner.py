"""Replays a trace on every target, in alternating order."""

import hashlib
import multiprocessing
import sys
import time
import traceback
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import suppress
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

from .environment import code_version, condition, machine
from .metrics import RunResult
from .report import Environment, ModelFacts, Report, build
from .target import Recorder, Target, moments
from .targets import SetupError, Spec, create
from .timing import BenchClock, RealClock, VirtualClock
from .trace import Trace, resolve


def replay(target: Target, trace: Trace, clock: BenchClock, name: str, run: int) -> RunResult:
    """One replay in this process. A crash becomes a failed run that keeps what was seen."""
    recorder = Recorder(trace, clock)
    settings, digest, error = {}, "", ""
    try:
        target.prepare(trace)
        settings, digest = dict(target.settings()), target.prompt_digest
        clock.start()
        target.run(clock, recorder)
    except Exception as problem:
        # The message may hold a path, so only the type goes into the report.
        traceback.print_exc(file=sys.stderr)
        error = type(problem).__name__
    finally:
        # Closing a broken target may fail too. The first error is the useful one.
        with suppress(Exception):
            target.close()
    return RunResult(
        target=name,
        run=run,
        simulated=clock.simulated,
        requests=recorder.records,
        memory=tuple(recorder.memory_samples),
        layout=tuple(recorder.layout_samples),
        allocation_failures=recorder.allocation_failures,
        prompt_digest=digest,
        settings=settings,
        error=error,
    )


def run_here(spec: Spec, trace: Trace, run: int) -> RunResult:
    clock: BenchClock = VirtualClock() if spec.simulated else RealClock()
    return replay(create(spec), trace, clock, spec.target, run)


def run_in_process(spec: Spec, trace: Trace, run: int) -> RunResult:
    """A fresh process per run, so no cache, compiled code or memory carries over."""
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=1, mp_context=context) as pool:
        try:
            return pool.submit(run_here, spec, trace, run).result()
        except BrokenProcessPool:
            records = Recorder(trace, RealClock()).records
            return RunResult(spec.target, run, spec.simulated, records, error="process died")


def order(targets: Sequence[str], runs: int) -> list[tuple[int, str]]:
    """Forward in even runs, backward in odd ones."""
    return [
        (run, target)
        for run in range(runs)
        for target in (targets if run % 2 == 0 else list(reversed(targets)))
    ]


def model_revision(path: Path) -> str:
    """Identifies local model files without naming their folder."""
    try:
        sha = hashlib.sha256((path / "config.json").read_bytes())
        for file in sorted(path.glob("*.safetensors")):
            sha.update(f"{file.name}:{file.stat().st_size};".encode())
    except OSError as error:
        raise SetupError("the model folder has no readable config.json") from error
    return f"files-{sha.hexdigest()[:16]}"


def benchmark(
    trace: Trace,
    targets: Sequence[str],
    spec: Spec,
    runs: int,
    progress: Callable[[str], None] = lambda message: None,
    pause_s: float = 0.0,
) -> Report:
    """`pause_s` is a rest before every run, so that no system starts on a hotter machine."""
    if not targets or len(set(targets)) != len(targets) or runs < 1:
        raise SetupError("needs at least one run and one or more different targets")
    execute = run_here if spec.simulated else run_in_process
    specs = {name: replace(spec, target=name) for name in targets}
    for name in targets:
        create(specs[name]).close()
    if trace.resolution and trace.resolution.simulated and not spec.simulated:
        raise SetupError("this trace was resolved in simulated time, use the original trace")

    def probe(part: Trace) -> dict[str, float]:
        progress(f"measuring arrival times on {targets[0]}")
        return moments(execute(specs[targets[0]], part, 0).requests)

    code = code_version()
    trace = resolve(trace, targets[0], spec.simulated, probe)
    results, conditions = [], []
    for run, name in order(targets, runs):
        if pause_s:
            progress(f"pausing for {pause_s:g} s")
            time.sleep(pause_s)
        progress(f"run {run + 1} of {runs}: {name}")
        conditions.append(condition())
        results.append(execute(specs[name], trace, run))
    environment = Environment(
        datetime.now(UTC).isoformat(timespec="seconds"),
        machine(),
        tuple(conditions),
        code,
        pause_s,
    )
    facts = ModelFacts(spec.backend, spec.alias, spec.revision)
    return build(trace, facts, results, environment)
