"""TEST ONLY. The harness with the real policy, memory model and ledger."""

from dataclasses import dataclass

from engine.harness import Harness

import engine_app.policy
from engine_app.contracts.backend import ModelInfo
from engine_app.contracts.memory import MIB, UNIFIED, PoolId
from engine_app.contracts.policy import Policy
from engine_app.engine import LearningModel, Ledger
from engine_app.memory import LayoutMemoryModel, ReservationLedger, synthetic_table


@dataclass
class RealHarness(Harness):
    policy: Policy = engine_app.policy
    other_groups: int = 256 * MIB
    """The fake copies the cache of every group when one grows."""

    def _memory(self, info: ModelInfo) -> tuple[LearningModel, Ledger]:
        table = synthetic_table(
            info.geometry, max_rows=8, max_positions=8192, other_groups_bytes=self.other_groups
        )
        cells = info.geometry.layout == "cells"
        model = LayoutMemoryModel(info.geometry, table, UNIFIED if cells else None)
        self.books = ReservationLedger(model)
        return model, self.books

    def assert_books_balance(self) -> None:
        """The ledger matches the groups, live cache is inside it, and all fits the budget."""
        expected: dict[PoolId, int] = {}
        groups = self.engine.report().groups
        for group in groups:
            for pool, size in group.reserved.items():
                expected[pool] = expected.get(pool, 0) + size
        assert self.books.reserved() == expected
        assert {group.id for group in groups} == self.backend.groups == set(self.books.group_ids)
        memory = self.backend.peek()
        for pool, live in memory.live_cache.items():
            assert live <= expected.get(pool, 0)
        for pool, budget in self.budget.items():
            assert memory.active.get(pool, 0) + memory.pooled.get(pool, 0) <= budget

    def assert_baseline(self) -> None:
        assert self.books.reservations() == () and self.books.reserved() == {}
        assert self.backend.groups == set()
        report = self.engine.report()
        assert report.requests == () and report.groups == ()
        assert self.backend.peek().active == self.idle
