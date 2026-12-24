"""Previews and applies a pool budget that several workers share.

No message reaches two workers at once, so the order matters. First every worker gives up
what it will lose. Only when all have confirmed does any worker get more. Therefore the shares
fit the pools at every moment, also if a worker or a reply is lost halfway.
"""

import asyncio
import logging
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field

from engine_app.contracts.errors import ApiError, ErrorCode
from engine_app.contracts.messages import ApplyBudget, PreviewBudget, Reply
from engine_app.worker.registry import ManagedWorker, Share, WorkerRegistry

_log = logging.getLogger(__name__)

type _Command = type[PreviewBudget] | type[ApplyBudget]


@dataclass(slots=True)
class BudgetControl:
    registry: WorkerRegistry
    timeout_s: float = 10.0
    """For one answer. A worker answers between two model steps."""
    _tasks: set[asyncio.Task[Reply]] = field(default_factory=set)

    async def handle(self, command: PreviewBudget | ApplyBudget) -> Reply:
        # A caller that goes away must not leave the change half done.
        task = asyncio.create_task(self._handle(command))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return await asyncio.shield(task)

    async def _handle(self, command: PreviewBudget | ApplyBudget) -> Reply:
        async with self.registry.lock:
            try:
                reply = await self._run(command)
            except ApiError as error:
                reply = Reply(call_id="", error=error.code, message=error.message)
        return reply.model_copy(
            update={"call_id": command.call_id, "generation": self.registry.generation}
        )

    async def _run(self, command: PreviewBudget | ApplyBudget) -> Reply:
        registry = self.registry
        if command.generation != registry.generation:
            raise ApiError(ErrorCode.STALE_VERSION, "The settings have changed. Reload them.")
        budgets = {**registry.budgets, **command.budgets}
        shares = registry.plan(budgets)
        workers = registry.settled()
        previews = await asyncio.gather(
            *(self._send(PreviewBudget, a, w, shares[a]) for a, w in workers.items())
        )
        result = _merge(previews)
        if result.error is not None or isinstance(command, PreviewBudget):
            return result
        refused = await self._shrink(workers, shares)
        if refused is not None:
            return refused
        registry.commit(budgets, shares)
        return await self._grow(workers, shares) or result

    async def _shrink(
        self, workers: Mapping[str, ManagedWorker], shares: Mapping[str, Share]
    ) -> Reply | None:
        """Take back what each worker will lose. Undo everything if one does not confirm."""
        before = {alias: self.registry.held(alias) for alias in workers}
        asked = []
        for alias, worker in workers.items():
            smaller = {pool: min(size, shares[alias][pool]) for pool, size in before[alias].items()}
            if smaller == before[alias]:
                continue
            asked.append(alias)
            reply = await self._send(ApplyBudget, alias, worker, smaller)
            if reply.error is None:
                self.registry.hold(alias, smaller)
                continue
            for other in asked:
                # Including the one that failed: only its answer may have been lost.
                self.registry.hold(other, before[other])
                await self._send(ApplyBudget, other, workers[other], before[other])
            return reply
        return None

    async def _grow(
        self, workers: Mapping[str, ManagedWorker], shares: Mapping[str, Share]
    ) -> Reply | None:
        failed = None
        for alias, worker in workers.items():
            if self.registry.held(alias) == shares[alias]:
                continue
            self.registry.hold(alias, shares[alias])
            reply = await self._send(ApplyBudget, alias, worker, shares[alias])
            if reply.error is not None:
                # Safe: it uses less than it may. It gets the full share when it restarts.
                failed = reply.model_copy(
                    update={
                        "error": ErrorCode.INVALID_STATE,
                        "message": f"The new budget applies, but model {alias} did not take "
                        "its larger share. Stop and start this model.",
                    }
                )
        return failed

    async def _send(
        self, command: _Command, alias: str, worker: ManagedWorker, share: Share
    ) -> Reply:
        """Ask one worker. An answer from a process that is gone counts as no answer."""
        starts = worker.starts
        try:
            async with asyncio.timeout(self.timeout_s):
                generation = (await worker.status()).generation
                reply = await worker.control(
                    command(call_id=uuid.uuid4().hex, budgets=share, generation=generation)
                )
        except Exception as error:
            _log.warning("model %s did not answer a budget change: %s", alias, type(error).__name__)
        else:
            if worker.starts == starts:
                return reply
        return Reply(
            call_id="",
            error=ErrorCode.DEVICE_UNAVAILABLE,
            message=f"Model {alias} did not confirm the change.",
        )


def _merge(replies: list[Reply]) -> Reply:
    """The first error, all blockers, and the projected use of all workers together."""
    projected: Share = {}
    for reply in replies:
        for pool, size in reply.projected.items():
            projected[pool] = projected.get(pool, 0) + size
    first = next((reply for reply in replies if reply.error is not None), None)
    return Reply(
        call_id="",
        error=first.error if first else None,
        message=first.message if first else "",
        projected=projected,
        blockers=tuple(blocker for reply in replies for blocker in reply.blockers),
    )
