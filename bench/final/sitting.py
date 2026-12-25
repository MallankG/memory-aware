"""Splits long tests into pieces, so that one start takes about as long as the owner wants.

Finished pieces are saved. When the next one would probably go past the limit, the test pauses.
The same command continues later. At least one piece runs at every start.
"""

import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from math import inf

from ..journal import Stopped

DEFAULT_MINUTES = 60.0


class Paused(Stopped):
    """Enough for now. Everything that has finished is saved."""


class Sitting:
    def __init__(self, limit_s: float = inf, now: Callable[[], float] = time.monotonic) -> None:
        self._limit_s, self._now = limit_s, now
        self._began = now()
        self._longest: float | None = None

    def is_over(self) -> bool:
        return self._now() - self._began >= self._limit_s

    @contextmanager
    def piece(self) -> Iterator[None]:
        began = self._now()
        if self._longest is not None and began - self._began + self._longest > self._limit_s:
            raise Paused(
                "Paused, everything so far is saved. Start it again to go on, without --again."
            )
        yield
        self._longest = max(self._longest or 0.0, self._now() - began)


current = Sitting()
"""Of the command that runs now."""
