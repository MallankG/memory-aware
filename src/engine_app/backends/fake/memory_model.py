"""A small MemoryModel, so the policy can be built before engine_app.memory exists."""

from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction

from engine_app.contracts.memory import (
    MIB,
    Bytes,
    CacheGeometry,
    GroupShape,
    Operation,
    PoolFacts,
    PoolId,
    RowShape,
)


@dataclass(frozen=True, slots=True)
class FakeMemoryModel:
    geometry: CacheGeometry
    transient_bytes: int = 256 * MIB
    margin_floor: int = 384 * MIB

    def _capacity(self, row: RowShape) -> int:
        block = self.geometry.block_tokens
        return -(-row.positions // block) * block

    def reserved(self, shape: GroupShape) -> Bytes:
        capacities = [self._capacity(row) for row in shape.rows]
        if self.geometry.layout == "dense":
            positions = len(capacities) * max(capacities, default=0)
        else:
            positions = sum(capacities)
        return {self.geometry.pool: positions * self.geometry.bytes_per_token}

    def transient(self, op: Operation) -> Bytes:
        return {self.geometry.pool: self.transient_bytes}

    def padding_share(self, shape: GroupShape) -> Fraction:
        capacities = [self._capacity(row) for row in shape.rows]
        if self.geometry.layout == "cells" or not capacities:
            return Fraction(0)
        return 1 - Fraction(sum(capacities), len(capacities) * max(capacities))

    def projected_peak(
        self, facts: Mapping[PoolId, PoolFacts], reserved: Bytes, transient: Bytes
    ) -> Bytes:
        result = {}
        for pool, fact in facts.items():
            if pool.startswith("cells:"):
                # A fixed supply: nothing temporary is allocated and no margin is needed.
                result[pool] = reserved.get(pool, 0)
                continue
            cache = reserved.get(pool, 0)
            margin = max(self.margin_floor, -(-fact.budget // (10 * MIB)) * MIB)
            result[pool] = (
                max(fact.baseline + cache, fact.in_use + max(0, cache - fact.live_cache))
                + transient.get(pool, 0)
                + margin
            )
        return result
