"""The wait before the first victim of a critical phase. The rules are in docs/adr/0026.

Workers that share memory wait for different times. If an earlier one gives enough memory
back, pressure ends and the later ones lose no request.
"""

import json
import logging
from collections.abc import Mapping
from dataclasses import dataclass

from engine_app.contracts.memory import PoolId

_log = logging.getLogger(__name__)
STEP_S = 0.5
"""One place in the order."""


@dataclass(slots=True)
class VictimWait:
    """One wait. It also stays after its end, until a victim was taken or pressure eased."""

    order: int
    began_at: float
    available: Mapping[PoolId, int]
    """Free bytes per pool when it began."""
    over: bool = False

    def __post_init__(self) -> None:
        self._note("started", order=self.order, available=dict(self.available))

    @property
    def until(self) -> float:
        return self.began_at + self.order * STEP_S

    def end(self, now: float, why: str, available: Mapping[PoolId, int]) -> None:
        """Harmless if it is over already."""
        if self.over:
            return
        self.over = True
        self._note(
            "ended",
            order=self.order,
            waited_s=round(now - self.began_at, 3),
            why=why,
            available_at_start=dict(self.available),
            available=dict(available),
        )

    @staticmethod
    def _note(what: str, **facts: object) -> None:
        # The final load test reads these lines to judge the marks in ADR 0026. A worker logs
        # warnings only, and critical pressure is one.
        _log.warning("victim wait %s %s", what, json.dumps(facts))
