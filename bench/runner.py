"""Replays a trace on every target, in alternating order."""

import hashlib
import multiprocessing
import sys
import time
import traceback
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import AbstractContextManager, nullcontext, suppress
from dataclasses import replace
from datetime import UTC, datetime
from functools import partial
from itertools import count
from pathlib import Path

from engine_app import discovery
from engine_app.engine.calibration import calibrate, warm_up
from engine_app.memory import CalibrationTable
from engine_app.worker.calibration import calibration_source, device_of

from .calibration import sizes
from .environment import code_version, condition, machine
from .journal import Entry, Journal, Prepared
from .metrics import RunResult
from .report import Environment, ModelFacts, Report, build
from .target import Recorder, Target, build_prompt, moments
from .targets import PRICED, TARGETS, SetupError, Spec, budgets, create, create_backend
from .timing import BenchClock, RealClock, VirtualClock
from .trace import Trace, resolve

CLEAR = "\r\x1b[K"
"""Wipes a progress bar that the parent process has drawn on this line."""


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


def in_child[**P, T](work: Callable[P, T], *args: P.args, **kwargs: P.kwargs) -> T:
    """Only a child imports a model library. MLX-LM lowers the open-file limit, for example."""
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=1, mp_context=context) as pool:
        return pool.submit(work, *args, **kwargs).result()


def run_in_process(spec: Spec, trace: Trace, run: int) -> RunResult:
    """A fresh process per run, so no cache, compiled code or memory carries over."""
    try:
        return in_child(run_here, spec, trace, run)
    except BrokenProcessPool:
        records = Recorder(trace, RealClock()).records
        return RunResult(spec.target, run, spec.simulated, records, error="process died")


def _check(spec: Spec) -> None:
    create(spec).close()


def calibrate_here(spec: Spec, trace: Trace, file: Path | None = None) -> CalibrationTable:
    """Measure what this trace needs, on top of what the file already holds."""
    backend, model = create_backend(spec)
    source = calibration_source(model, device_of(discovery.backends()[spec.backend].probe()))
    table = CalibrationTable(source)
    if file is not None and file.exists():
        try:
            table = CalibrationTable.from_json(file.read_bytes())
        except (OSError, ValueError) as error:
            raise SetupError("the calibration file cannot be read") from error
        if table.source != source:
            raise SetupError(
                "the calibration file is for another machine, model or library version. "
                f"It says: {table.source}. Needed: {source}. Choose a new file"
            )

    def save(table: CalibrationTable) -> None:
        if file is not None:
            file.parent.mkdir(parents=True, exist_ok=True)
            part = file.with_name(f"{file.name}.part")
            part.write_bytes(table.to_json())
            part.replace(file)

    limits, memory = spec.limits, budgets(spec, backend)
    try:
        info = backend.load(model, memory)
        prompt = build_prompt(trace.requests[0], backend.tokenizer().render)
        warm_up(backend, prompt, limits.chunk_tokens)
        wanted = sizes(trace, limits, info, backend.capabilities().max_rows_per_group)
        # Every size is measured with 1, 2, 4 ... rows. Known ones are skipped.
        most, begun = sum((s.most_rows - 1).bit_length() + 1 for s in wanted), count(1)
        return calibrate(
            backend,
            info,
            memory,
            wanted,
            limits.chunk_tokens,
            table,
            progress=lambda message: print(
                f"{CLEAR if sys.stderr.isatty() else ''}    {message} "
                f"({next(begun)} of at most {most})",
                file=sys.stderr,
                flush=True,
            ),
            save=save,
        )
    finally:
        backend.close()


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
        if path.suffix == ".gguf" or any(path.glob("*.gguf")):
            return _gguf_revision(path)
        sha = hashlib.sha256((path / "config.json").read_bytes())
        for file in sorted(path.glob("*.safetensors")):
            sha.update(f"{file.name}:{file.stat().st_size};".encode())
    except OSError as error:
        raise SetupError("the model folder has no readable config.json") from error
    return f"files-{sha.hexdigest()[:16]}"


def _gguf_revision(path: Path) -> str:
    """Such a file starts with its settings and vocabulary, so there is no config.json."""
    sha = hashlib.sha256()
    for file in [path] if path.is_file() else sorted(path.glob("*.gguf")):
        with file.open("rb") as data:
            sha.update(data.read(2**20))
        sha.update(f"{file.name}:{file.stat().st_size};".encode())
    return f"files-{sha.hexdigest()[:16]}"


def benchmark(
    trace: Trace,
    targets: Sequence[str],
    spec: Spec,
    runs: int,
    progress: Callable[[str], None] = lambda message: None,
    pause_s: float = 0.0,
    calibration: Path | None = None,
    journal: Journal | None = None,
    around: Callable[[int, str], AbstractContextManager[object]] = lambda run, name: nullcontext(),
) -> Report:
    """A real model is calibrated first, in its own process, if a target has a budget.

    `calibration` is a file that keeps the table, so later runs measure only what is missing.
    `pause_s` is a rest before every run, so that no system starts on a hotter machine.
    `journal` keeps finished rounds, so that calling this again continues.
    `around` is entered in this process around every run and its rest, to show progress.
    """
    if not targets or len(set(targets)) != len(targets) or runs < 1:
        raise SetupError("needs at least one run and one or more different targets")
    if unknown := [name for name in targets if name not in TARGETS]:
        raise SetupError(f"unknown target {unknown[0]!r}, choose from {', '.join(TARGETS)}")
    if trace.resolution and trace.resolution.simulated and not spec.simulated:
        raise SetupError("this trace was resolved in simulated time, use the original trace")
    prepared = journal.prepared() if journal else None
    if prepared:
        trace, spec = prepared.trace, replace(spec, calibration=prepared.calibration)
    elif not spec.simulated and spec.calibration is None and set(targets) & set(PRICED):
        progress("measuring temporary memory, before any timed run")
        try:
            table = in_child(calibrate_here, spec, trace, calibration)
        except BrokenProcessPool as error:
            raise SetupError("the process that measures memory died. Was memory full?") from error
        spec = replace(spec, calibration=table)
    execute = run_here if spec.simulated else run_in_process
    specs = {name: replace(spec, target=name) for name in targets}
    for name in targets:
        if spec.simulated:
            _check(specs[name])
        else:
            in_child(_check, specs[name])

    def probe(part: Trace) -> dict[str, float]:
        progress(f"measuring arrival times on {targets[0]}")
        return moments(execute(specs[targets[0]], part, 0).requests)

    code = code_version()
    trace = resolve(trace, targets[0], spec.simulated, probe)
    if journal and not prepared:
        journal.prepare(Prepared(trace, spec.calibration))

    def attempt(run: int, name: str) -> Entry:
        with around(run, name):
            return timed(run, name)

    def timed(run: int, name: str) -> Entry:
        if pause_s:
            progress(f"pausing for {pause_s:g} s")
            time.sleep(pause_s)
        progress(f"run {run + 1} of {runs}: {name}")
        before, wall, awake = condition(), time.time(), time.perf_counter()
        result = execute(specs[name], trace, run)
        # Only the wall clock goes on while a Mac sleeps.
        slept = (time.time() - wall) - (time.perf_counter() - awake)
        return Entry(before, condition(), max(0.0, slept), result)

    entries: list[Entry] = []
    for run in range(runs):
        names = [name for number, name in order(targets, runs) if number == run]
        if journal:
            entries += journal.round(run, names, partial(attempt, run))
        else:
            entries += [attempt(run, name) for name in names]
    environment = Environment(
        datetime.now(UTC).isoformat(timespec="seconds"),
        machine(),
        tuple(entry.before for entry in entries),
        code,
        pause_s,
    )
    facts = ModelFacts(spec.backend, spec.alias, spec.revision)
    return build(trace, facts, [entry.result for entry in entries], environment, spec.calibration)
