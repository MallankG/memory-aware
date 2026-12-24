"""Which workers exist, and which part of every memory pool each may use.

Runs in the gateway process, so it imports contracts only. It never looks inside a worker.

The rule that keeps the machine safe: a share counts as used from before a worker may use it
until it is certain that no process can. Losing contact with a worker proves nothing.
"""

import asyncio
import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial
from typing import Protocol

from engine_app.contracts.enums import WorkerState
from engine_app.contracts.errors import ApiError, ErrorCode
from engine_app.contracts.gateway import WorkerClient
from engine_app.contracts.memory import MIB, Bytes, PoolId
from engine_app.contracts.requests import ModelRef

_log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class WorkerSpec:
    """One model the service was told to run."""

    model: ModelRef
    minimum: Bytes = field(default_factory=dict)
    """What the model needs in each pool before it can answer anything."""
    weight: int = 1
    """Its part of whatever is left after every minimum, relative to the other models."""

    def __post_init__(self) -> None:
        if self.weight < 1 or any(size < 0 for size in self.minimum.values()):
            raise ValueError("a weight must be positive and a minimum cannot be negative")

    @property
    def alias(self) -> str:
        return self.model.alias


class ManagedWorker(WorkerClient, Protocol):
    """One worker and its supervisor. It may replace a crashed process by itself.

    It must be certain that the old process has ended before it starts the next one, and must
    ask for the share again before every Load.
    """

    @property
    def starts(self) -> int:
        """Processes started so far. Raised before the share is asked for."""
        ...

    @property
    def ended(self) -> bool:
        """It was started, no process is left, and it will not start another by itself."""
        ...

    @property
    def status_at(self) -> float | None:
        """Monotonic time of the report that status() returns now. None if it has none."""
        ...

    async def start(self) -> None:
        """Start the first process. Loading may continue after this returns."""
        ...

    async def stop(self, grace_s: float) -> None:
        """Drain, then end the process. Safe to call twice.

        Returns only when no process of this worker is left. Raises if that is not certain.
        """
        ...


type Share = dict[PoolId, int]
type WorkerFactory = Callable[[WorkerSpec, Callable[[], Share]], ManagedWorker]
"""Creates a worker without starting it. The second argument returns its current share."""


def divide(budgets: Bytes, specs: Sequence[WorkerSpec]) -> dict[str, Share]:
    """Give every model its minimum, then split the rest by weight.

    Rounds down, so a few bytes may stay unused but the sum never exceeds a budget. Raises
    ApiError(UNSAFE_BUDGET) if the minimums alone do not fit.
    """
    shares: dict[str, Share] = {spec.alias: {} for spec in specs}
    weights = sum(spec.weight for spec in specs)
    for pool, budget in budgets.items():
        needed = sum(spec.minimum.get(pool, 0) for spec in specs)
        if needed > budget:
            raise ApiError(
                ErrorCode.UNSAFE_BUDGET,
                f"These models need at least {-(-needed // MIB):,} MiB in pool {pool}. "
                f"The budget is {budget // MIB:,} MiB.",
            )
        for spec in specs:
            extra = (budget - needed) * spec.weight // weights
            shares[spec.alias][pool] = spec.minimum.get(pool, 0) + extra
    return shares


class OverBudget(RuntimeError):
    """The shares would add up to more than a pool. Nothing changed."""


class ShareLedger:
    """What each worker may be using at most. The sum never exceeds the budgets."""

    def __init__(self, budgets: Bytes) -> None:
        self._budgets = dict(budgets)
        self._held: dict[str, Share] = {}

    @property
    def budgets(self) -> Share:
        return dict(self._budgets)

    def held(self, alias: str) -> Share:
        return dict(self._held.get(alias, {}))

    def hold(self, alias: str, share: Bytes) -> None:
        """Replace what `alias` holds. Lower it only after the worker has confirmed."""
        self._replace(self._budgets, {**self._held, alias: dict(share)})

    def release(self, alias: str) -> None:
        self._held.pop(alias, None)

    def set_budgets(self, budgets: Bytes) -> None:
        self._replace(dict(budgets), self._held)

    def _replace(self, budgets: Share, held: dict[str, Share]) -> None:
        for pool in {pool for share in held.values() for pool in share}:
            sizes = [share.get(pool, 0) for share in held.values()]
            if min(sizes) < 0 or sum(sizes) > budgets.get(pool, 0):
                raise OverBudget(f"the shares of pool {pool} do not fit its budget")
        self._budgets, self._held = budgets, held


@dataclass(slots=True)
class _Entry:
    spec: WorkerSpec
    share: Share
    """What it gets at its next start."""
    worker: ManagedWorker | None = None
    stopping: bool = False
    """Stays true if stopping failed, because a process may be left."""
    runs: int = 0
    past_restarts: int = 0
    """Of workers that were dropped, so that the total never goes down."""
    idle_state: WorkerState = WorkerState.STARTING
    """Shown while there is no worker."""


def _restarts(worker: ManagedWorker) -> int:
    return max(0, worker.starts - 1)


class WorkerRegistry:
    """The workers of one service. The set of models is fixed when the service starts."""

    def __init__(
        self,
        specs: Sequence[WorkerSpec],
        budgets: Bytes,
        create: WorkerFactory,
        *,
        highest: Bytes | None = None,
    ) -> None:
        """`budgets` covers every pool of the machine. `highest` is the most each may become.

        Automatic budgets must be worked out before this. Two workers that each chose their
        own would together take twice the intended memory.
        """
        if not specs or len({spec.alias for spec in specs}) != len(specs):
            raise ValueError("every worker needs its own alias")
        self._highest = dict(budgets if highest is None else highest)
        self._specs = tuple(specs)
        self._create = create
        shares = self.plan(budgets, known=budgets)
        self._ledger = ShareLedger(budgets)
        self._entries = {spec.alias: _Entry(spec, shares[spec.alias]) for spec in specs}
        self._generation = 1
        self.lock = asyncio.Lock()
        """Held while a budget changes and while a worker is added or marked as stopping."""

    # What there is

    @property
    def aliases(self) -> tuple[str, ...]:
        return tuple(self._entries)

    @property
    def budgets(self) -> Share:
        return self._ledger.budgets

    @property
    def generation(self) -> int:
        """Goes up with every change of the budgets."""
        return self._generation

    def held(self, alias: str) -> Share:
        """The most this worker may be using now. Empty once it has certainly ended."""
        self._collect(alias)
        return self._ledger.held(alias)

    def worker(self, alias: str) -> ManagedWorker | None:
        """None if the alias is unknown or its worker is stopped."""
        entry = self._entries.get(alias)
        return entry.worker if entry else None

    def state(self, alias: str) -> WorkerState:
        """Raise KeyError for an unknown alias. A stopped worker shows as draining."""
        entry = self._entries[alias]
        if entry.stopping:
            return WorkerState.DRAINING
        return entry.worker.state if entry.worker else entry.idle_state

    def incarnation(self, alias: str) -> tuple[int, int]:
        """Changes whenever a new process starts for this alias."""
        entry = self._entries[alias]
        return entry.runs, entry.worker.starts if entry.worker else 0

    @property
    def restarts(self) -> int:
        """Processes that replaced a lost one, of all models since the service started."""
        return sum(
            entry.past_restarts + (_restarts(entry.worker) if entry.worker else 0)
            for entry in self._entries.values()
        )

    def _collect(self, alias: str) -> None:
        """Free the share of a worker that gave up, because no process of it is left."""
        worker = self.worker(alias)
        if worker is not None and worker.ended:
            self._ledger.release(alias)

    # Starting and stopping

    async def start(self, alias: str) -> None:
        """Raise ApiError(INVALID_STATE) if a process of this worker may still exist."""
        async with self.lock:
            entry = self._entry(alias)
            if entry.worker is not None:
                raise ApiError(ErrorCode.INVALID_STATE, f"Model {alias} is not stopped.")
            self._ledger.hold(alias, entry.share)
            try:
                worker = self._create(entry.spec, partial(self.held, alias))
            except BaseException:
                self._ledger.release(alias)
                entry.idle_state = WorkerState.FAILED
                raise
            entry.worker = worker
            entry.runs += 1
        try:
            await worker.start()
        except Exception:
            # It may have got far enough to hold memory, so end it like any other.
            entry.idle_state = WorkerState.FAILED
            await self._stop(entry, 0.0, WorkerState.FAILED)
            raise

    async def start_all(self) -> None:
        """Start every model that is not running. One failure does not stop the others."""
        aliases = [alias for alias, entry in self._entries.items() if entry.worker is None]
        for alias, result in zip(
            aliases,
            await asyncio.gather(*map(self.start, aliases), return_exceptions=True),
            strict=True,
        ):
            if isinstance(result, BaseException):
                _log.error("model %s did not start: %s", alias, type(result).__name__)

    async def stop(self, alias: str, grace_s: float) -> None:
        """Drain and end one worker. The others keep running and keep their shares.

        If the worker cannot say that its process is gone, this raises and the share stays
        used. Call it again to retry.
        """
        await self._stop(self._entry(alias), grace_s, WorkerState.DRAINING)

    async def stop_all(self, grace_s: float) -> None:
        """Stop every worker at the same time. Raise the first failure after all have ended."""
        results = await asyncio.gather(
            *(self.stop(alias, grace_s) for alias in self._entries), return_exceptions=True
        )
        for result in results:
            if isinstance(result, BaseException):
                raise result

    async def _stop(self, entry: _Entry, grace_s: float, afterwards: WorkerState) -> None:
        async with self.lock:
            worker = entry.worker
            if worker is None:
                return
            entry.stopping = True
        await worker.stop(grace_s)
        if entry.worker is worker:
            entry.past_restarts += _restarts(worker)
            entry.worker, entry.stopping, entry.idle_state = None, False, afterwards
            self._ledger.release(entry.spec.alias)

    def _entry(self, alias: str) -> _Entry:
        entry = self._entries.get(alias)
        if entry is None:
            raise ApiError(ErrorCode.MODEL_NOT_FOUND, "There is no model with this name.")
        return entry

    # Changing budgets. The caller holds the lock. See gateway/routing/budgets.py.

    def plan(self, budgets: Bytes, known: Bytes | None = None) -> dict[str, Share]:
        """Shares for new budgets. Raises ApiError if they are not allowed."""
        for pool, budget in budgets.items():
            if pool not in (self.budgets if known is None else known):
                raise ApiError(ErrorCode.INVALID_REQUEST, "There is no such memory pool.")
            highest = self._highest.get(pool, 0)
            if not 0 < budget <= highest:
                raise ApiError(
                    ErrorCode.INVALID_REQUEST,
                    f"The budget of pool {pool} can be at most {highest // MIB:,} MiB.",
                )
        return divide(budgets, self._specs)

    def settled(self) -> Mapping[str, ManagedWorker]:
        """Workers that can change their share now. Raise ApiError if any is in between.

        A worker that is stopped or gave up needs no message. It has no share any more.
        """
        running = {}
        for alias, entry in self._entries.items():
            self._collect(alias)
            if entry.worker is None or entry.worker.ended:
                continue
            if self.state(alias) not in _SETTLED:
                raise ApiError(
                    ErrorCode.INVALID_STATE,
                    f"Model {alias} is starting, stopping or restarting. Try again later.",
                )
            running[alias] = entry.worker
        return running

    def hold(self, alias: str, share: Bytes) -> None:
        """Raise it before telling the worker, and lower it after the worker has confirmed."""
        self._ledger.hold(alias, share)

    def commit(self, budgets: Bytes, shares: Mapping[str, Share]) -> None:
        """Make new budgets the current ones. Every worker must hold no more than allowed."""
        self._ledger.set_budgets(budgets)
        for alias, entry in self._entries.items():
            entry.share = dict(shares[alias])
        self._generation += 1


_SETTLED = (WorkerState.READY, WorkerState.CONSTRAINED, WorkerState.CRITICAL)
