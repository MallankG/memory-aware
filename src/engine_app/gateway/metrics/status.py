"""Asks the worker for its status, rarely and without waiting long.

The engine answers between two steps. However many scrapers there are, it gets at most one
question at a time and at most one per second.
"""

import asyncio
from dataclasses import dataclass

from engine_app.contracts.enums import WorkerState
from engine_app.contracts.gateway import WorkerClient
from engine_app.contracts.platform import Clock
from engine_app.contracts.status import StatusReport
from engine_app.gateway.operator.worker_calls import measured_at

REUSE_S = 1.0
WAIT_S = 1.0
"""A scrape waits this long. The question stays open, and its answer serves the next one."""
MAX_AGE_S = 10.0
"""An older report would look like the present, so it is dropped."""
GIVE_UP_S = 30.0

_SILENT = (WorkerState.STARTING, WorkerState.LOADING, WorkerState.FAILED)
"""A worker in these states has nothing to report or cannot answer."""


@dataclass(frozen=True, slots=True)
class Reading:
    at: float
    """When the report was made, which can be long before it arrived."""
    report: StatusReport


class StatusSource:
    def __init__(self, worker: WorkerClient, clock: Clock, wait_s: float = WAIT_S) -> None:
        self._worker = worker
        self._clock = clock
        self._wait_s = wait_s
        self._last: Reading | None = None
        self._arrived = 0.0
        self._question: asyncio.Task[None] | None = None

    async def read(self) -> Reading | None:
        """A recent report, or None. Never raises because of the worker."""
        if self._worker.state in _SILENT:
            self._forget()
            return None
        if self._last is not None and self._clock.monotonic() - self._arrived < REUSE_S:
            return self._recent()
        if self._question is None or self._question.done():
            self._question = asyncio.create_task(self._ask())
        # Unlike wait_for, this leaves the question open when time is up.
        await asyncio.wait({self._question}, timeout=self._wait_s)
        return self._recent()

    def _recent(self) -> Reading | None:
        last = self._last
        if last is None or self._clock.monotonic() - last.at > MAX_AGE_S:
            return None
        return last

    def _forget(self) -> None:
        """What the last process said does not describe the next one."""
        self._last = None
        if self._question is not None:
            self._question.cancel()
            self._question = None

    async def _ask(self) -> None:
        try:
            async with asyncio.timeout(GIVE_UP_S):
                report = await self._worker.status()
        except Exception:
            # The scrape shows that there is no status. The text could quote private data.
            return
        self._last = Reading(measured_at(self._worker, self._clock), report)
        self._arrived = self._clock.monotonic()
