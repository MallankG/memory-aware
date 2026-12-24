"""Starts the worker process, watches it, restarts it and stops it."""

import asyncio
import logging
import subprocess
import sys
from asyncio.subprocess import PIPE, Process
from collections.abc import AsyncIterator, Awaitable, Callable, Collection, Sequence
from dataclasses import dataclass
from typing import Any

from engine_app.contracts.enums import ReasonCode, WorkerState
from engine_app.contracts.errors import ProtocolError
from engine_app.contracts.memory import Bytes
from engine_app.contracts.messages import (
    ApplyBudget,
    Control,
    FrameReader,
    Hello,
    Load,
    Reply,
    RequestEvent,
    Submit,
    ToWorker,
    check_version,
    decode_for_gateway,
    encode,
)
from engine_app.contracts.platform import Clock
from engine_app.contracts.requests import Limits, ModelRef, RequestId
from engine_app.contracts.status import StatusReport
from engine_app.worker.protocol import EXIT_PROTOCOL, EXIT_REFUSED

from .link import WorkerLink

_log = logging.getLogger(__name__)
CHECK_S = 1.0
PROBE_S = 5.0
EXIT_WAIT_S = 5.0
NUMBERS_PER_START = 1_000_000
RANGES = 1_000
"""See first_number."""


@dataclass(frozen=True, slots=True)
class Supervision:
    """When to give up on a worker, in seconds. Too patient is better than too strict."""

    silence_s: float = 60.0
    """No message at all, not even a heartbeat, from a loaded worker."""
    engine_s: float = 300.0
    """The process is alive, but its engine thread does not answer. One step may be slow."""
    load_s: float = 900.0
    """Until ready. Heartbeats do not count here, because loading may hold them up."""
    first_backoff_s: float = 1.0
    longest_backoff_s: float = 60.0
    stable_s: float = 60.0
    """After this long without a failure, the next restart is quick again."""
    load_attempts: int = 5
    """Stop trying after this many starts in a row that never became ready."""
    drain_margin_s: float = 10.0
    """Extra time after the grace period, because a step cannot be interrupted."""


class WorkerFailed(Exception):
    """The model cannot be served, or its process cannot be ended. Safe to show."""


@dataclass(frozen=True, slots=True)
class _End:
    loaded: bool
    lived_s: float = 0.0
    """Time since it became ready."""
    permanent: bool = False


def first_number(starts: int) -> int:
    """Where process number `starts` begins to count its groups and settings.

    Every start has a range of its own, so an edit made before a restart never matches
    something new. docs/adr/0028.
    """
    return 1 + ((starts - 1) % RANGES) * NUMBERS_PER_START


def worker_command(platform: str | None = None) -> tuple[str, ...]:
    """The default lets the worker find the platform. "fake" has to be asked for."""
    command = (sys.executable, "-m", "engine_app.worker")
    return command if platform is None else (*command, "--platform", platform)


class SupervisedWorker:
    """One model and the process that runs it. Implements WorkerClient, also across restarts."""

    def __init__(
        self,
        *,
        model: ModelRef,
        limits: Limits,
        budget: Callable[[], Bytes | None],
        link: WorkerLink,
        clock: Clock,
        command: Sequence[str],
        timing: Supervision | None = None,
        victim_order: int = 0,
        applied: Callable[[Bytes], None] | None = None,
        load_turn: asyncio.Lock | None = None,
    ) -> None:
        """`budget` is called before every Load, so a restart can get a different share.

        It returns bytes per pool, or None for automatic. See worker_command for `command`.
        `applied` hears of every budget that the worker accepted while running.
        Workers with the same `load_turn` never load at the same time, also after a crash.
        """
        self.link = link
        self._model = model
        self._limits = limits
        self._budget = budget
        self._clock = clock
        self._command = command
        self._victim_order = victim_order
        self._applied = applied
        self._load_turn = load_turn
        self._has_turn = False
        self._starts = 0
        self._timing = timing or Supervision()
        self._stopping = asyncio.Event()
        self._process: Process | None = None
        self._task: asyncio.Task[None] | None = None
        self._settled = asyncio.Event()
        """The first load has worked, or it never will."""
        self._problem: str | None = None
        self._protocol_problem = ""

    # WorkerClient

    @property
    def state(self) -> WorkerState:
        return self.link.state

    @property
    def models(self) -> Sequence[str]:
        return self.link.models

    def submit(self, request: Submit) -> AsyncIterator[RequestEvent]:
        return self.link.submit(request)

    async def cancel(self, request_id: RequestId, reason: ReasonCode) -> None:
        await self.link.cancel(request_id, reason)

    async def status(self) -> StatusReport:
        return await self.link.status()

    @property
    def status_at(self) -> float | None:
        return self.link.status_at

    async def control(self, command: Control) -> Reply:
        reply = await self.link.control(command)
        if isinstance(command, ApplyBudget) and reply.error is None and self._applied is not None:
            self._applied(command.budgets)
        return reply

    # Starting and stopping

    @property
    def starts(self) -> int:
        """Processes started so far. Raised before the budget of a start is asked for."""
        return self._starts

    @property
    def restarts(self) -> int:
        return max(0, self._starts - 1)

    @property
    def ended(self) -> bool:
        """No process is left and none will follow. False before start()."""
        return self._task is not None and self._task.done() and self._process is None

    @property
    def pid(self) -> int | None:
        return self._process.pid if self._process is not None else None

    def clients(self) -> set[str]:
        """Clients with open requests."""
        return self.link.clients()

    def cancel_clients(self, clients: Collection[str], reason: ReasonCode) -> None:
        self.link.cancel_clients(clients, reason)

    async def start(self) -> None:
        """Start the first process. Loading goes on after this returns."""
        self._task = asyncio.create_task(self._run(), name="supervisor")

    async def wait_started(self) -> None:
        """Until the model is ready for the first time. Raise WorkerFailed if it never will."""
        await self._settled.wait()
        if self._problem is not None:
            raise WorkerFailed(self._problem)

    async def stop(self, grace_s: float) -> None:
        """Let running work finish for `grace_s`, then end the process. Safe to call twice.

        Returns only when the process has ended. Raises WorkerFailed if that is not certain.
        """
        self._stopping.set()
        self.link.drain(grace_s)
        if self._task is None:
            return
        if not await self._within(asyncio.shield(self._task), grace_s + self._margin(grace_s)):
            _log.warning("the worker did not stop in time")
            self.kill()
            if not await self._within(asyncio.shield(self._task), EXIT_WAIT_S):
                raise WorkerFailed("The model process could not be stopped.")

    def kill(self) -> None:
        """End the process now. There is no milder way left: draining was the polite request."""
        if self._process is not None and self._process.returncode is None:
            try:
                self._process.kill()
            except ProcessLookupError:
                return  # It ended just now.

    def _margin(self, grace_s: float) -> float:
        return self._timing.drain_margin_s if grace_s > 0 else CHECK_S

    # Restarting

    async def _run(self) -> None:
        try:
            problem = await self._keep_alive()
        except Exception as error:
            _log.error("the supervisor failed: %s", type(error).__name__)
            problem = "The model process cannot be supervised."
            self.link.show(WorkerState.FAILED, problem)
        self._settle(problem)

    async def _keep_alive(self) -> str:
        """Return why there is no worker any more."""
        timing = self._timing
        delay, failed_loads = timing.first_backoff_s, 0
        while not self._stopping.is_set():
            self.link.show(WorkerState.STARTING)
            end = await self._run_once()
            if self._stopping.is_set():
                break
            failed_loads = 0 if end.loaded else failed_loads + 1
            if end.lived_s >= timing.stable_s:
                delay = timing.first_backoff_s
            if end.permanent or failed_loads >= timing.load_attempts:
                reason = (
                    self.link.reason
                    or self._protocol_problem
                    or "The model process stops every time it starts."
                )
                self.link.show(WorkerState.FAILED, reason)
                _log.error("the worker is not started again: %s", reason)
                return reason
            _log.warning("the worker stopped, starting again in %.0f s", delay)
            self.link.show(WorkerState.FAILED, "The model process stopped and will restart.")
            await self._within(self._stopping.wait(), delay)
            delay = min(delay * 2, timing.longest_backoff_s)
        return "The service was stopped."

    async def _run_once(self) -> _End:
        """One process, from start to end. Returns only when it has certainly ended."""
        await self._take_turn()
        try:
            if self._stopping.is_set():
                return _End(loaded=False)
            return await self._run_process()
        finally:
            self._pass_turn()

    async def _take_turn(self) -> None:
        """Wait until no other worker loads, or until this one is stopped."""
        turn = self._load_turn
        if turn is None:
            return
        taking = asyncio.create_task(turn.acquire())
        stopping = asyncio.create_task(self._stopping.wait())
        try:
            await asyncio.sleep(0)  # Enough to take a turn that is free.
            if not taking.done():
                self.link.show(WorkerState.STARTING, "Another model is loading first.")
            await asyncio.wait({taking, stopping}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            stopping.cancel()
            # Not yet done means canceled below, so the turn stays with the others.
            self._has_turn = taking.done()
            taking.cancel()
        self.link.show(WorkerState.STARTING)

    def _pass_turn(self) -> None:
        if self._has_turn and self._load_turn is not None:
            self._has_turn = False
            self._load_turn.release()

    async def _run_process(self) -> _End:
        self._starts += 1
        self._protocol_problem = ""
        try:
            process = await asyncio.create_subprocess_exec(
                *self._command, stdin=PIPE, stdout=PIPE, **_own_group()
            )
        except OSError as error:
            _log.error("the worker cannot be started: %s", type(error).__name__)
            return _End(loaded=False)
        self._process = process
        watch = _Watch()
        watchdog: asyncio.Task[None] | None = None
        try:
            if self._stopping.is_set():  # Before the link could tell it to drain.
                self.kill()
            stdin = process.stdin
            assert stdin is not None

            def send(message: ToWorker) -> None:
                stdin.write(encode(message))

            self.link.attach(send)
            send(Hello())
            first = first_number(self._starts)
            send(
                Load(
                    model=self._model,
                    budgets=self._own_budget(),
                    limits=self._limits,
                    first_generation=first,
                    first_group_id=first,
                    victim_order=self._victim_order,
                )
            )
            watchdog = asyncio.create_task(self._watch(watch), name="watchdog")
            await self._read(process)
        finally:
            if watchdog is not None:
                watchdog.cancel()
            loaded = self.link.ready
            self.link.detach()
            code = await self._reap(process)
            self._process = None
        if code == EXIT_PROTOCOL and not self._protocol_problem:
            self._protocol_problem = "The model process does not fit this service."
        permanent = not loaded and (code == EXIT_REFUSED or bool(self._protocol_problem))
        return _End(loaded, watch.ready_s, permanent)

    def _own_budget(self) -> dict[str, int] | None:
        budget = self._budget()
        return None if budget is None else dict(budget)

    async def _read(self, process: Process) -> None:
        """Pass on messages until the pipe closes, which is when the process has ended."""
        frames = FrameReader()
        assert process.stdout is not None
        while data := await process.stdout.read(65536):
            if self._protocol_problem:
                continue  # Only empties the pipe, so that the process can end.
            try:
                for body in frames.feed(data):
                    message = decode_for_gateway(body)
                    check_version(message)
                    self.link.receive(message)
                    if self.link.ready:
                        self._pass_turn()
                        self._settle(None)
            except ProtocolError as error:
                _log.error("the worker does not fit this gateway: %s", error)
                self._protocol_problem = f"The model process does not fit this service: {error}."
                self.kill()

    async def _reap(self, process: Process) -> int:
        if process.stdin is not None:
            process.stdin.close()
        if not await self._within(process.wait(), EXIT_WAIT_S):
            self.kill()
        return await process.wait()

    def _settle(self, problem: str | None) -> None:
        if not self._settled.is_set():
            self._problem = problem
            self._settled.set()

    # Watching

    async def _watch(self, watch: "_Watch") -> None:
        """Kill a worker that is stuck.

        Time is counted in checks, not read from a clock. A computer that slept, or a gateway
        that was busy itself, then does not look like a silent worker.
        """
        link, timing = self.link, self._timing
        while True:
            await self._clock.sleep(CHECK_S)
            if not link.ready:
                watch.loading_s += CHECK_S
                if watch.loading_s > timing.load_s:
                    self._give_up_on("did not finish loading")
                    return
                continue
            watch.ready_s += CHECK_S
            watch.quiet_s = 0.0 if link.heard else watch.quiet_s + CHECK_S
            link.heard = False
            if link.probe is not None and link.probe is watch.probe:
                watch.probe_s += CHECK_S
            else:
                watch.probe, watch.probe_s = link.probe, 0.0
                if link.probe is None and watch.ready_s % PROBE_S < CHECK_S:
                    watch.probe = link.ask_status()
            if watch.quiet_s > timing.silence_s:
                self._give_up_on("went silent")
                return
            if watch.probe_s > timing.engine_s:
                self._give_up_on("is stuck in one step")
                return

    def _give_up_on(self, why: str) -> None:
        _log.error("the worker %s and is stopped", why)
        self.kill()

    async def _within(self, work: Awaitable[Any], seconds: float) -> bool:
        """Wait for `work`, but not longer. On a timeout it is canceled."""
        task = asyncio.ensure_future(work)
        timer = asyncio.ensure_future(self._clock.sleep(seconds))
        try:
            await asyncio.wait({task, timer}, return_when=asyncio.FIRST_COMPLETED)
            return task.done()
        finally:
            timer.cancel()
            task.cancel()


@dataclass(slots=True)
class _Watch:
    loading_s: float = 0.0
    ready_s: float = 0.0
    quiet_s: float = 0.0
    probe: object = None
    probe_s: float = 0.0


def _own_group() -> dict[str, Any]:
    """Keep Ctrl+C in the terminal away from the worker. The gateway decides when it stops."""
    if sys.platform == "win32":
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    return {"process_group": 0}
