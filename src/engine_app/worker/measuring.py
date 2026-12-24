"""Measures the temporary memory of one model in a process of its own.

The child owns the model and never touches a file. It sends every finished group to the caller,
which saves it, so a crash loses at most the group that was running.
"""

import multiprocessing
import time
from collections.abc import Callable, Sequence
from contextlib import suppress
from dataclasses import dataclass
from multiprocessing.connection import Connection

from engine_app import discovery
from engine_app.config.budget import budget_bytes
from engine_app.config.errors import SettingsError
from engine_app.contracts.errors import AllocationFailed, BackendError
from engine_app.contracts.memory import HOST, MIB, Bytes, PoolCapacity
from engine_app.contracts.requests import ChatMessage, Limits, ModelRef
from engine_app.engine.calibration import calibrate_service, warm_up
from engine_app.memory import CalibrationTable

from .calibration import calibration_source, device_of

_STOP_WAIT_S = 5.0


class MeasuringFailed(Exception):
    """The message is safe to show. It never holds a path."""


class WrongTable(MeasuringFailed):
    """The table was measured under other conditions."""


@dataclass(frozen=True, slots=True)
class MeasureJob:
    """Sent to a child process, so it must pickle."""

    model: ModelRef
    budgets: Bytes
    limits: Limits
    seconds: float | None = None
    """No new group starts after this long. A group that runs is finished."""
    automatic: bool = False
    """Nobody chose the budgets, so a GPU found by the backend gets its automatic one."""


@dataclass(frozen=True, slots=True)
class Measured:
    table: CalibrationTable
    complete: bool
    """False if time ran out. Running the same job again continues."""


def check_source(table: CalibrationTable, source: str) -> None:
    """Raise WrongTable unless the table was measured under these conditions."""
    if table.source != source:
        raise WrongTable(
            "The saved measurements are for another machine, device, model or library version. "
            f"They say: {table.source}. Now: {source}."
        )


def _budgets(job: MeasureJob, devices: Sequence[PoolCapacity]) -> Bytes:
    """The budgets the worker would use. Only the backend can name the pools of a GPU."""
    if not devices:
        return job.budgets
    chosen = {pool: size // MIB for pool, size in job.budgets.items() if pool != HOST}
    try:
        return budget_bytes(None if job.automatic else chosen, devices)
    except SettingsError as error:
        raise MeasuringFailed(str(error)) from None


def measure(
    job: MeasureJob,
    table: CalibrationTable | None = None,
    progress: Callable[[str], None] = lambda message: None,
    save: Callable[[CalibrationTable], None] = lambda table: None,
) -> Measured:
    """Load the model here and add what `table` lacks. Use measure_in_child for a real model."""
    plugin = discovery.backends().get(job.model.backend)
    if plugin is None or not (available := plugin.probe()).ok:
        raise MeasuringFailed(f"The {job.model.backend} backend is not available here.")
    source = calibration_source(job.model, device_of(available))
    if table is None:
        table = CalibrationTable(source)
    check_source(table, source)
    stopped = False
    backend = plugin.create()
    try:
        budgets = _budgets(job, backend.device_pools())
        progress("loading the model")
        info = backend.load(job.model, budgets)
        prompt = backend.tokenizer().render([ChatMessage("user", "warm up")])
        warm_up(backend, prompt, job.limits.chunk_tokens)
        started = time.monotonic()

        def stop() -> bool:
            nonlocal stopped
            stopped = job.seconds is not None and time.monotonic() - started >= job.seconds
            return stopped

        table = calibrate_service(backend, info, budgets, job.limits, table, progress, save, stop)
    except AllocationFailed:
        raise MeasuringFailed("The model does not fit its memory budget.") from None
    except BackendError as error:
        # The text of a library error may hold a path.
        raise MeasuringFailed(
            f"The model could not be loaded or run ({type(error).__name__})."
        ) from None
    finally:
        backend.close()
    return Measured(table, complete=not stopped)


def measure_in_child(
    job: MeasureJob,
    table: CalibrationTable | None = None,
    progress: Callable[[str], None] = lambda message: None,
    save: Callable[[CalibrationTable], None] = lambda table: None,
) -> Measured:
    """Raise MeasuringFailed or WrongTable. The child never outlives this call."""
    context = multiprocessing.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    child = context.Process(target=_child, args=(job, table, sender), daemon=True)
    child.start()
    sender.close()  # Otherwise the end of the child would not end the pipe.
    finished = False
    try:
        while True:
            message = _receive(receiver.recv)
            match message:
                case str():
                    progress(message)
                case CalibrationTable():
                    save(message)
                case Measured():
                    finished = True
                    return message
                case MeasuringFailed():
                    finished = True
                    raise message
    finally:
        receiver.close()
        if finished:
            child.join(_STOP_WAIT_S)
        if child.is_alive():
            child.kill()
        child.join()


def _receive(receive: Callable[[], object]) -> object:
    try:
        return receive()
    except (EOFError, OSError):
        raise MeasuringFailed(
            "The process that measures memory died. Memory may have run out. Finished sizes are "
            "kept. Close other programs or choose a lower budget, then run it again."
        ) from None


def _child(job: MeasureJob, table: CalibrationTable | None, sender: Connection) -> None:
    # Ctrl-C reaches both processes. A closed pipe means that the caller is gone.
    with suppress(KeyboardInterrupt, BrokenPipeError):
        try:
            result: Measured | MeasuringFailed = measure(job, table, sender.send, sender.send)
        except MeasuringFailed as error:
            result = error
        except Exception as error:
            result = MeasuringFailed(f"Measuring memory failed ({type(error).__name__}).")
        sender.send(result)
