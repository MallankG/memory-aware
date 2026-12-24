"""Previews and applies a pool budget that several workers share.

No message reaches two workers at once, so the order matters. First every worker gives up
what it will lose. Only when all have confirmed does any worker get more. Therefore the shares
fit the pools at every moment, also if a worker or a reply is lost halfway.

No change of several processes can be all or nothing. docs/adr/0020 lists what can be left
over when something fails halfway. It is always less use than allowed, never more.
"""

import asyncio
import logging
import uuid
from collections.abc import Mapping, Sequence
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
        shrunk = await self._shrink(workers, shares)
        if isinstance(shrunk, Reply):
            return shrunk
        again = budgets == registry.budgets
        if not again:
            registry.commit(budgets, shares)
        # What a worker did counts, not what its preview expected.
        applied = [
            shrunk.get(a, p.model_copy(update={"message": ""}))
            for a, p in zip(workers, previews, strict=True)
        ]
        return await self._grow(workers, shares, again) or _merge(applied)

    async def _shrink(
        self, workers: Mapping[str, ManagedWorker], shares: Mapping[str, Share]
    ) -> dict[str, Reply] | Reply:
        """Take back what each worker will lose. Undo everything if one does not confirm.

        Returns the answers by alias, or the one answer that stopped the change.
        """
        before = {alias: self.registry.held(alias) for alias in workers}
        asked = []
        done = {}
        for alias, worker in workers.items():
            smaller = {pool: min(size, shares[alias][pool]) for pool, size in before[alias].items()}
            if smaller == before[alias]:
                continue
            asked.append(alias)
            reply = await self._send(ApplyBudget, alias, worker, smaller)
            if reply.error is None:
                self.registry.hold(alias, smaller)
                done[alias] = reply
                continue
            kept = True
            for other in asked:
                # Including the one that failed: only its answer may have been lost.
                self.registry.hold(other, before[other])
                undo = await self._send(ApplyBudget, other, workers[other], before[other])
                kept = kept and undo.error is None
            text = f"{reply.message} The old budget stays."
            if not kept:
                text += " A model may work with less. Apply the old budget again."
            return reply.model_copy(update={"message": text})
        return done

    async def _grow(
        self, workers: Mapping[str, ManagedWorker], shares: Mapping[str, Share], again: bool
    ) -> Reply | None:
        """`again` sends every share, because a worker may have missed it the last time."""
        failed = None
        for alias, worker in workers.items():
            if self.registry.held(alias) == shares[alias] and not again:
                continue
            self.registry.hold(alias, shares[alias])
            reply = await self._send(ApplyBudget, alias, worker, shares[alias])
            if reply.error is not None:
                # Safe: it uses less than it may. It gets the full share when it restarts.
                failed = reply.model_copy(
                    update={
                        "error": ErrorCode.INVALID_STATE,
                        "message": f"The new budget applies, but model {alias} did not take "
                        "its larger share and works with less. Apply the same budget again.",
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
                reply = await self._ask(command, worker, share, (await worker.status()).generation)
                if reply.error is ErrorCode.STALE_VERSION and reply.generation is not None:
                    # A busy worker shows its last report, which can be older than its settings.
                    reply = await self._ask(command, worker, share, reply.generation)
        except Exception as error:
            _log.warning("model %s did not answer a budget change: %s", alias, type(error).__name__)
        else:
            if worker.starts == starts:
                text = f"{alias}: {reply.message}" if reply.message else ""
                return reply.model_copy(update={"message": text})
        return Reply(
            call_id="",
            error=ErrorCode.DEVICE_UNAVAILABLE,
            message=f"Model {alias} did not confirm the change.",
        )

    @staticmethod
    async def _ask(
        command: _Command, worker: ManagedWorker, share: Share, generation: int
    ) -> Reply:
        return await worker.control(
            command(call_id=uuid.uuid4().hex, budgets=share, generation=generation)
        )


def _merge(replies: Sequence[Reply]) -> Reply:
    """The first error or all messages, all blockers, and the projected use of all together."""
    projected: Share = {}
    for reply in replies:
        for pool, size in reply.projected.items():
            projected[pool] = projected.get(pool, 0) + size
    first = next((reply for reply in replies if reply.error is not None), None)
    return Reply(
        call_id="",
        error=first.error if first else None,
        message=first.message if first else " ".join(r.message for r in replies if r.message),
        projected=projected,
        blockers=tuple(blocker for reply in replies for blocker in reply.blockers),
    )
