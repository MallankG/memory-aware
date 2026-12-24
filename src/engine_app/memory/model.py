"""Prices group layouts for both cache layouts. See PRD section 7."""

from bisect import bisect_left
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from fractions import Fraction
from functools import lru_cache

from engine_app.contracts.backend import BackendMemory
from engine_app.contracts.memory import (
    MIB,
    Bytes,
    CacheGeometry,
    GroupShape,
    MemoryModel,
    Operation,
    OperationKind,
    PoolFacts,
    PoolId,
    RowShape,
)

from .calibration import OPERATION_KINDS, CalibrationTable

MARGIN_FLOOR = 384 * MIB
MOST_PRICES = 4096
"""Prices one model remembers, more than a table and the limits of a service can ask for."""


@lru_cache(maxsize=64)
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
    _prices: dict[tuple[OperationKind, int, int, int], int] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    """Prices found before. A corrected model is a new object, so it starts without any."""
    _sizes: tuple[int, ...] = field(default=(), init=False, repr=False, compare=False)
    """Measured row lengths, shortest first. A row is priced as the next one that covers it."""

    def __post_init__(self) -> None:
        if self.geometry.block_tokens < 1 or self.geometry.bytes_per_token < 0:
            raise ValueError("the cache geometry needs a positive block and a size per token")
        if self.geometry.layout == "cells":
            if self.device_pool in (None, self.geometry.pool):
                raise ValueError("a cells layout needs device_pool, separate from the cells pool")
        elif self.device_pool not in (None, self.geometry.pool):
            raise ValueError("a dense layout uses its cache pool for temporary memory")
        sizes = sorted({point.positions for point in self.calibration.points})
        object.__setattr__(self, "_sizes", tuple(sizes))

    @property
    def cache_pool(self) -> PoolId:
        return self.geometry.pool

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
        rows = op.after.rows
        longest = max((row.positions for row in rows), default=0)
        return {self.temporary_pool: self.temporary(op.kind, len(rows), longest, op.chunk_tokens)}

    def temporary(self, kind: OperationKind, rows: int, longest: int, chunk: int) -> int:
        """As `transient`, in bytes, for a group of this size after the operation."""
        longest = self._covering(longest)
        key = kind, rows, longest, chunk
        price = self._prices.get(key)
        if price is None:
            price = self.calibration.price(kind, rows, longest, chunk)
            if len(self._prices) >= MOST_PRICES:
                self._prices.clear()
            self._prices[key] = price
        return price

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
        if model is not self and not corrected:
            # Only `observed` has changed, and no price depends on that.
            object.__setattr__(model, "_prices", self._prices)
        return Observation(model, predicted, measured, temporary, corrected)

    # For the policy, which asks for many prices that differ in one row or not at all

    def prices_like(self, other: MemoryModel) -> bool:
        """True if `other` gives the same answers, because only a note in its table differs."""
        return isinstance(other, LayoutMemoryModel) and other._prices is self._prices

    def same_price(self, row: RowShape) -> RowShape:
        """One row that stands for all with the same price, in every group and beside any row.

        A price depends on the capacity of a row and on the measured size that covers it. The
        longest row with both the same has the same price.
        """
        end = _capacity(row, self.geometry.block_tokens)
        covering = self._covering(row.positions)
        longest = min(end, covering)
        return RowShape(longest - 1, 1) if longest > 1 else row

    def _covering(self, positions: int) -> int:
        """The measured length that sets the price, or the length itself if none covers it."""
        at = bisect_left(self._sizes, positions)
        return self._sizes[at] if at < len(self._sizes) else positions

    def extend(self, group: GroupShape) -> "_Extension":
        capacities = self._capacities(group)
        return _Extension(
            self,
            len(capacities) + 1,
            sum(capacities),
            max(capacities, default=0),
            max((row.positions for row in group.rows), default=0),
        )

    def peaks(self, facts: Mapping[PoolId, PoolFacts], least: Bytes) -> "_Peaks":
        """`projected_peak` for facts that stay the same, with at least `least` reserved."""
        pools: list[tuple[int, int, int] | None] = []
        for pool, fact in facts.items():
            if self._is_cells(pool):
                pools.append(None)
                continue
            margin = safety_margin(fact.budget)
            if fact.live_cache <= least.get(pool, 0):
                # K is never below L, so W + K and A + K - L grow alike and one of them is higher.
                base = max(fact.baseline, fact.in_use - fact.live_cache)
                pools.append((base + margin, 0, 0))
            else:
                pools.append((fact.baseline + margin, fact.in_use + margin, fact.live_cache))
        return _Peaks(tuple(pools))

    def _is_cells(self, pool: PoolId) -> bool:
        """A fixed supply: nothing temporary is allocated there and it needs no margin."""
        return self.geometry.layout == "cells" and pool == self.geometry.pool

    def _capacities(self, shape: GroupShape) -> list[int]:
        block = self.geometry.block_tokens
        return [_capacity(row, block) for row in shape.rows]


@dataclass(frozen=True, slots=True)
class _Extension:
    """Prices of one group with one more row, from a few sums over the rows it has now."""

    model: LayoutMemoryModel
    rows: int
    """With the new one."""
    capacities: int
    largest: int
    longest: int

    def padding_share(self, row: RowShape) -> Fraction:
        geometry = self.model.geometry
        if geometry.layout == "cells":
            return Fraction(0)
        capacity = _capacity(row, geometry.block_tokens)
        whole = self.rows * max(self.largest, capacity)
        return Fraction(whole - self.capacities - capacity, whole)

    def cost(
        self, kinds: Sequence[OperationKind], row: RowShape, chunk_tokens: int
    ) -> tuple[int, int]:
        """Reserved cache, and the highest temporary memory of these operations."""
        geometry = self.model.geometry
        capacity = _capacity(row, geometry.block_tokens)
        if geometry.layout == "dense":
            positions = self.rows * max(self.largest, capacity)
        else:
            positions = self.capacities + capacity
        longest = max(self.longest, row.positions)
        price = self.model.temporary
        temporary = max([price(kind, self.rows, longest, chunk_tokens) for kind in kinds])
        return positions * geometry.bytes_per_token, temporary


@dataclass(frozen=True, slots=True)
class _Peaks:
    """The formula of PRD section 7. Equal values give equal peaks."""

    pools: tuple[tuple[int, int, int] | None, ...]
    """W, A and L, the first two with the margin. None for cells, where the cache is all."""

    def __call__(self, reserved: Sequence[int], transient: Sequence[int]) -> list[int]:
        return [
            cache
            if pool is None
            else max(pool[0] + cache, pool[1] + max(0, cache - pool[2])) + temporary
            for pool, cache, temporary in zip(self.pools, reserved, transient, strict=False)
        ]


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


def _capacity(row: RowShape, block: int) -> int:
    return -(-row.positions // block) * block


def _base(fact: PoolFacts, cache: int) -> int:
    return max(fact.baseline + cache, fact.in_use + max(0, cache - fact.live_cache))
