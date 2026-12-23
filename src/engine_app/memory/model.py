"""Prices group layouts for both cache layouts. See PRD section 7."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from fractions import Fraction

from engine_app.contracts.backend import BackendMemory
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

from .calibration import OPERATION_KINDS, CalibrationTable

MARGIN_FLOOR = 384 * MIB


def safety_margin(budget: int) -> int:
    """H: the larger of 384 MiB or 10% of the budget, rounded up to whole MiB."""
    return max(MARGIN_FLOOR, -(-budget // (10 * MIB)) * MIB)


@dataclass(frozen=True, slots=True)
class LayoutMemoryModel:
    """Implements MemoryModel. A pure value: `observe` returns a new model."""

    geometry: CacheGeometry
    calibration: CalibrationTable
    device_pool: PoolId | None = None
    """Pool for temporary memory. Required for cells, where it differs from the cache pool."""

    def __post_init__(self) -> None:
        if self.geometry.block_tokens < 1 or self.geometry.bytes_per_token < 0:
            raise ValueError("the cache geometry needs a positive block and a size per token")
        if self.geometry.layout == "cells":
            if self.device_pool in (None, self.geometry.pool):
                raise ValueError("a cells layout needs device_pool, separate from the cells pool")
        elif self.device_pool not in (None, self.geometry.pool):
            raise ValueError("a dense layout uses its cache pool for temporary memory")

    @property
    def temporary_pool(self) -> PoolId:
        return self.device_pool or self.geometry.pool

    def reserved(self, shape: GroupShape) -> Bytes:
        capacities = self._capacities(shape)
        if self.geometry.layout == "dense":
            positions = len(capacities) * max(capacities, default=0)
        else:
            positions = sum(capacities)
        return {self.geometry.pool: positions * self.geometry.bytes_per_token}

    def transient(self, op: Operation) -> Bytes:
        return {self.temporary_pool: self.calibration.transient(op)}

    def padding_share(self, shape: GroupShape) -> Fraction:
        capacities = self._capacities(shape)
        if self.geometry.layout == "cells" or not capacities:
            return Fraction(0)
        return 1 - Fraction(sum(capacities), len(capacities) * max(capacities))

    def projected_peak(
        self, facts: Mapping[PoolId, PoolFacts], reserved: Bytes, transient: Bytes
    ) -> Bytes:
        result = {}
        for pool, fact in facts.items():
            cache = reserved.get(pool, 0)
            if self._is_cells(pool):
                result[pool] = cache
            else:
                temporary = transient.get(pool, 0)
                result[pool] = _base(fact, cache) + temporary + safety_margin(fact.budget)
        return result

    def minimum_budget(
        self, facts: Mapping[PoolId, PoolFacts], shape: RowShape, chunk_tokens: int
    ) -> Bytes:
        """Smallest whole-MiB budgets that let this request run alone on an idle engine.

        Covers every operation in the life of the request. Raises UncalibratedShape.
        """
        empty, alone = GroupShape(), GroupShape((shape,))
        reserved = self.reserved(alone)
        temporary = max(
            self.calibration.transient(
                Operation(
                    kind,
                    before=empty if kind == "join" else alone,
                    after=empty if kind == "remove" else alone,
                    chunk_tokens=chunk_tokens,
                )
            )
            for kind in OPERATION_KINDS
        )
        result = {}
        for pool, fact in facts.items():
            cache = reserved.get(pool, 0)
            if self._is_cells(pool):
                result[pool] = cache
                continue
            needed = fact.baseline + cache + (temporary if pool == self.temporary_pool else 0)
            mib = -(-needed // MIB)
            # A budget of b MiB leaves min(b - 384, floor(9b / 10)) MiB after the margin.
            result[pool] = max(mib + MARGIN_FLOOR // MIB, -(-10 * mib // 9)) * MIB
        return result

    def observe(
        self,
        op: Operation,
        facts: Mapping[PoolId, PoolFacts],
        reserved: Bytes,
        before: BackendMemory,
        after: BackendMemory,
    ) -> "Observation":
        """Compare one finished operation with its prediction.

        `facts` and `reserved` are the values the operation was approved with. `before` and
        `after` are the measure() results directly around it. Use the returned model from
        then on: after a low estimate it prices similar and larger operations higher.
        """
        pool = self.temporary_pool
        base = _base(facts[pool], reserved.get(pool, 0))
        predicted = base + self.calibration.transient(op)
        measured = after.peak.get(pool, 0)
        # Memory that was in use anyway is not temporary. Rows that finished during the step
        # are missing from `after`, so take the higher side.
        steady = min(base, max(before.active.get(pool, 0), after.active.get(pool, 0)))
        temporary = max(0, measured - steady)

        point = self.calibration.find(op)
        table = self.calibration
        if temporary > point.observed:
            table = table.record(replace(point, observed=temporary))
        # Reusable buffers count as in use and can hide a low estimate in the total. They may be
        # released before the next operation, so compare the temporary memory by itself too.
        corrected = measured > predicted or temporary > self.calibration.transient(op)
        if corrected:
            table = table.raised(op, temporary)
        model = self if table is self.calibration else replace(self, calibration=table)
        return Observation(model, predicted, measured, temporary, corrected)

    def _is_cells(self, pool: PoolId) -> bool:
        """A fixed supply: nothing temporary is allocated there and it needs no margin."""
        return self.geometry.layout == "cells" and pool == self.geometry.pool

    def _capacities(self, shape: GroupShape) -> list[int]:
        block = self.geometry.block_tokens
        return [-(-row.positions // block) * block for row in shape.rows]


@dataclass(frozen=True, slots=True)
class Observation:
    """Predicted against measured memory, in the pool that holds temporary memory."""

    model: LayoutMemoryModel
    """Use this model from now on."""
    predicted: int
    """Expected peak without the safety margin."""
    measured: int
    temporary: int
    corrected: bool
    """The estimate was too low and has been raised."""

    @property
    def overestimate(self) -> int:
        return max(0, self.predicted - self.measured)


def _base(fact: PoolFacts, cache: int) -> int:
    return max(fact.baseline + cache, fact.in_use + max(0, cache - fact.live_cache))
