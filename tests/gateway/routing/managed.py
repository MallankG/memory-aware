"""TEST ONLY. Stand-ins for the supervised worker of WP-09, and a machine that counts memory."""

import asyncio
from collections.abc import AsyncGenerator, Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal

from engine_app.contracts.enums import ReasonCode, WorkerState
from engine_app.contracts.errors import ErrorCode
from engine_app.contracts.memory import Bytes
from engine_app.contracts.messages import (
    ApplyBudget,
    Control,
    Drain,
    PreviewBudget,
    Reply,
    RequestEvent,
    Submit,
)
from engine_app.contracts.requests import ModelRef
from engine_app.contracts.status import GroupStatus, StatusReport
from engine_app.gateway.fake import FakeWorkerClient
from engine_app.worker.fake import Script
from engine_app.worker.registry import Share, WorkerRegistry, WorkerSpec


def ref(alias: str) -> ModelRef:
    return ModelRef(alias, "fake", Path("x"), "0")


@dataclass
class Machine:
    """What the processes really use. It checks the budgets without asking the ledger."""

    budgets: Bytes = field(default_factory=dict)
    registry: WorkerRegistry | None = None
    """Set once it exists, so that changed budgets count."""
    used: dict[str, Share] = field(default_factory=dict)
    checks: int = 0

    def take(self, process: str, share: Bytes) -> None:
        self.used[process] = dict(share)
        self.check()

    def give_back(self, process: str) -> None:
        self.used.pop(process, None)
        self.check()

    def check(self) -> None:
        self.checks += 1
        limits = self.registry.budgets if self.registry else self.budgets
        for pool, limit in limits.items():
            total = sum(share.get(pool, 0) for share in self.used.values())
            assert total <= limit, f"{total} bytes used in pool {pool} of {limit}"


type Outcome = Literal["ok", "refuse", "lost_before", "lost_after", "restart", "hang"]


class SimWorker:
    """A worker in this process whose failures are chosen by the test."""

    def __init__(
        self,
        spec: WorkerSpec,
        share: Callable[[], Share],
        machine: Machine,
        script: Callable[[Submit], Script] | None = None,
    ) -> None:
        self.alias = spec.alias
        self.spec = spec
        self.machine = machine
        self.starts = 0
        self.shown: WorkerState | None = None
        """Overrides the state."""
        self.outcomes: list[Outcome] = []
        """What happens to the next budget commands. "ok" when empty."""
        self.stop_error: Exception | None = None
        self.start_error: Exception | None = None
        self.status_error: Exception | None = None
        self.silent = False
        self.status_at: float | None = None
        self.groups: tuple[GroupStatus, ...] = ()
        self.commands: list[Control] = []
        self.log: list[tuple[str, Share]] = []
        self._share = share
        self._script = script
        self._client: FakeWorkerClient | None = None
        self._gave_up = False

    # ManagedWorker

    @property
    def ended(self) -> bool:
        return self._gave_up

    async def start(self) -> None:
        self._begin()
        await asyncio.sleep(0)
        if self.start_error is not None:
            raise self.start_error

    async def stop(self, grace_s: float) -> None:
        if self._client is not None:
            self._client._route(self._client.worker.handle(Drain(grace_s=grace_s)))
        await asyncio.sleep(0)
        if self.stop_error is not None:
            raise self.stop_error
        self._end()

    def give_up(self) -> None:
        """The process is gone and no other follows."""
        self._end()
        self._gave_up = True

    def restart(self) -> None:
        """A crash, noticed and repaired. The old process is gone before the next starts."""
        self._end()
        self._begin()

    def _begin(self) -> None:
        self.starts += 1
        self.machine.take(self.alias, self._share())
        self._client = FakeWorkerClient(self.spec.model, self._script)

    def _end(self) -> None:
        self.machine.give_back(self.alias)
        self._client = None

    # WorkerClient

    @property
    def client(self) -> FakeWorkerClient:
        assert self._client is not None
        return self._client

    @property
    def state(self) -> WorkerState:
        if self.shown is not None:
            return self.shown
        return self._client.state if self._client else WorkerState.FAILED

    @property
    def models(self) -> Sequence[str]:
        return self._client.models if self._client else []

    async def submit(self, request: Submit) -> AsyncGenerator[RequestEvent]:
        events = self.client.submit(request)
        try:
            async for event in events:
                yield event
        finally:
            await events.aclose()

    async def cancel(self, request_id: str, reason: ReasonCode) -> None:
        await self.client.cancel(request_id, reason)

    async def status(self) -> StatusReport:
        if self.silent:
            await asyncio.Event().wait()
        if self.status_error is not None:
            raise self.status_error
        return replace(await self.client.status(), groups=self.groups, state=self.state)

    async def control(self, command: Control) -> Reply:
        self.commands.append(command)
        if isinstance(command, PreviewBudget):
            return Reply(call_id=command.call_id, projected={p: 1 for p in command.budgets})
        if not isinstance(command, ApplyBudget):
            return Reply(call_id=command.call_id)
        await asyncio.sleep(0)
        outcome = self.outcomes.pop(0) if self.outcomes else "ok"
        if outcome == "refuse":
            return Reply(
                call_id=command.call_id,
                error=ErrorCode.UNSAFE_BUDGET,
                message="too small",
                blockers=("busy",),
            )
        if outcome in ("ok", "lost_after"):
            self.log.append((self.alias, dict(command.budgets)))
            self.machine.take(self.alias, command.budgets)
        if outcome == "restart":
            self.restart()
        if outcome == "hang":
            await asyncio.Event().wait()
        if outcome in ("lost_before", "lost_after"):
            raise ConnectionError("the pipe is closed")
        return Reply(call_id=command.call_id)


@dataclass
class Fleet:
    """A registry on simulated workers."""

    specs: Sequence[WorkerSpec]
    budgets: Bytes
    highest: Bytes | None = None
    script: Callable[[Submit], Script] | None = None

    def __post_init__(self) -> None:
        self.machine = Machine(self.budgets)
        self.workers: dict[str, SimWorker] = {}
        self.create_error: Exception | None = None
        self.start_errors: dict[str, Exception] = {}
        self.registry = WorkerRegistry(self.specs, self.budgets, self._create, highest=self.highest)
        self.machine.registry = self.registry

    def _create(self, spec: WorkerSpec, share: Callable[[], Share]) -> SimWorker:
        if self.create_error is not None:
            raise self.create_error
        worker = SimWorker(spec, share, self.machine, self.script)
        worker.start_error = self.start_errors.get(spec.alias)
        self.workers[spec.alias] = worker
        return worker


def fleet(
    *aliases: str,
    budget: int = 1000,
    script: Callable[[Submit], Script] | None = None,
    highest: int = 10_000,
) -> Fleet:
    specs = [WorkerSpec(ref(alias)) for alias in aliases]
    return Fleet(specs, {"unified": budget}, {"unified": highest}, script)
