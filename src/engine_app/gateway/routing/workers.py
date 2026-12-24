"""Several supervised workers, started, stopped and cleaned up as one."""

import asyncio
import logging
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from typing import Protocol

from engine_app.contracts.enums import ReasonCode
from engine_app.contracts.gateway import RequestRegistry
from engine_app.contracts.memory import Bytes
from engine_app.contracts.requests import ModelRef
from engine_app.gateway.app.supervisor import SupervisedWorker, WorkerFailed
from engine_app.worker.registry import Share, WorkerRegistry, WorkerSpec

from .client import RoutingClient

_log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class SharedModels:
    """Models that divide one budget, the most important first."""

    specs: Sequence[WorkerSpec]
    budgets: Bytes
    """Bytes for every pool of the machine. Never automatic, or each worker would choose."""
    highest: Bytes
    """The most each budget may become."""


class Supervise(Protocol):
    def __call__(
        self, one: ModelRef, budget: Callable[[], Bytes | None], victim_order: int
    ) -> SupervisedWorker: ...


class SharedWorkers:
    def __init__(
        self, models: SharedModels, requests: RequestRegistry, supervise: Supervise
    ) -> None:
        # The least important model gives memory back first, so it does not wait.
        orders = {spec.alias: n for n, spec in enumerate(reversed(models.specs))}
        self._workers: dict[str, SupervisedWorker] = {}

        def create(spec: WorkerSpec, share: Callable[[], Share]) -> SupervisedWorker:
            worker = supervise(spec.model, share, orders[spec.alias])
            self._workers[spec.alias] = worker
            return worker

        self.registry = WorkerRegistry(models.specs, models.budgets, create, highest=models.highest)
        self.client = RoutingClient(self.registry, requests)

    async def start(self) -> None:
        await self.registry.start_all()

    async def wait_started(self) -> None:
        """Until every model is ready or has failed for good.

        One bad model does not stop the service. Raise WorkerFailed if none can be served.
        """
        workers = dict(self._workers)
        results = await asyncio.gather(
            *(worker.wait_started() for worker in workers.values()), return_exceptions=True
        )
        problems = []
        for alias, result in zip(workers, results, strict=True):
            if isinstance(result, WorkerFailed):
                _log.error("model %s cannot be served: %s", alias, result)
                problems.append(f"{alias}: {result}")
            elif isinstance(result, BaseException):
                raise result
        if len(problems) == len(self.registry.aliases):
            raise WorkerFailed(" ".join(problems))

    async def stop(self, grace_s: float) -> None:
        """All at the same time, so the grace period counts once."""
        await self.registry.stop_all(grace_s)

    def kill(self) -> None:
        for worker in self._workers.values():
            worker.kill()

    def clients(self) -> set[str]:
        return {client for worker in self._workers.values() for client in worker.clients()}

    def cancel_clients(self, clients: Collection[str], reason: ReasonCode) -> None:
        for worker in self._workers.values():
            worker.cancel_clients(clients, reason)
