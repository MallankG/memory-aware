"""Pool arithmetic, and prices that stay the same from one plan to the next.

A price depends on the memory model, the limits, the chunk size and the rows. None of these change
in most steps, so `Prices` remembers what it was told. It belongs to exactly one memory model and
one set of limits: a corrected calibration is a new model and starts empty. What also depends on
budgets and memory in use belongs to a `Pricer`, which holds for one set of those. Everything
remembered has a fixed number of entries, and nothing here changes a decision.
"""

import threading
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import replace
from fractions import Fraction
from operator import add
from typing import TYPE_CHECKING, Protocol, cast

from engine_app.contracts.enums import ServiceClass
from engine_app.contracts.memory import (
    Bytes,
    GroupShape,
    MemoryModel,
    Operation,
    OperationKind,
    PoolFacts,
    PoolId,
    RowShape,
    UncalibratedShape,
)
from engine_app.contracts.requests import Limits

if TYPE_CHECKING:
    from .ledger import Ledger

type Facts = Mapping[PoolId, PoolFacts]
type Sizes = tuple[int, ...]
"""Bytes for each pool, in the order of `Prices.pools`. Much faster to add than mappings."""
type PeakOf = Callable[[Sizes, Sizes], Iterable[int]]
"""Projected peak of each pool for reserved cache and temporary memory, with fixed facts."""

MOST_MODELS = 4
"""Normal and small chunks, each with the model before and after a correction."""
MOST_PRICERS = 4
"""Now, after buffers are released, and both once more for the step before."""
MOST_LAYOUTS = 64
MOST_ROWS = 1024
MOST_PEAKS = 8 * MOST_ROWS


class Extension(Protocol):
    """A group with one more row. Every answer equals that of the MemoryModel for all rows."""

    def padding_share(self, row: RowShape) -> Fraction: ...

    def cost(
        self, kinds: Sequence[OperationKind], row: RowShape, chunk_tokens: int
    ) -> tuple[int, int]:
        """Reserved cache, and the highest temporary memory of these operations.

        In `cache_pool` and `temporary_pool` of the model. Raises UncalibratedShape.
        """
        ...


class QuickMemoryModel(MemoryModel, Protocol):
    """What a MemoryModel can offer beyond the contract to be asked less often.

    Models without these methods work as well, only slower.
    """

    @property
    def cache_pool(self) -> PoolId:
        """The only pool that `reserved` names."""
        ...

    @property
    def temporary_pool(self) -> PoolId:
        """The only pool that `transient` names."""
        ...

    def prices_like(self, other: MemoryModel) -> bool:
        """`other` is certain to give the same answers. False if unsure."""
        ...

    def same_price(self, row: RowShape) -> RowShape:
        """One row that stands for all with the same price, in every group and beside any row."""
        ...

    def extend(self, group: GroupShape) -> Extension: ...

    def peaks(self, facts: Facts, least: Bytes) -> PeakOf:
        """`projected_peak` for these facts, with sizes in their order.

        At least `least` will be reserved. Results that are equal always give the same peaks.
        """
        ...


def quick(memory: MemoryModel) -> QuickMemoryModel | None:
    return cast(QuickMemoryModel, memory) if hasattr(memory, "same_price") else None


def idle(facts: Facts) -> Facts:
    """The same pools with no request running."""
    return {pool: replace(f, in_use=f.baseline, live_cache=0) for pool, f in facts.items()}


class Peak:
    """Projected peak of one plan."""

    __slots__ = ("bytes", "fits", "tightness")

    def __init__(self, sizes: Sizes, pricer: "Pricer", measured: bool) -> None:
        budgets = pricer.budgets
        self.bytes: Bytes = dict(zip(pricer.pools, sizes, strict=True))
        self.fits = measured and all(map(int.__le__, sizes, budgets))
        """A pool that is needed but was not measured never fits."""
        self.tightness = sorted(map(int.__mul__, sizes, pricer.shares), reverse=True)
        """Used share of each budget, fullest pool first. Compares plans over several pools.

        The shares have one common denominator, the product of all budgets, so whole numbers do.
        """


class Pricer:
    """Peaks for one set of budgets and measurements."""

    def __init__(self, memory: MemoryModel, facts: Facts, peak_of: PeakOf) -> None:
        self.pools = tuple(facts)
        self.budgets = tuple(fact.budget for fact in facts.values())
        self.peak_of = peak_of
        whole = 1
        for budget in self.budgets:
            whole *= max(1, budget)
        self.shares = tuple(whole // max(1, budget) for budget in self.budgets)
        self._peaks: dict[tuple[Sizes, Sizes], Peak] = {}
        self.ledgers: tuple[Ledger, ...] = ()
        """The last ones with these prices, without any change by a plan."""

    def peak(self, reserved: Sizes, transient: Sizes) -> Peak:
        key = reserved, transient
        found = self._peaks.get(key)
        if found is None:
            sizes = tuple(self.peak_of(reserved, transient))
            found = Peak(sizes, self, measured=not reserved[-1])
            keep(self._peaks, key, found, MOST_PEAKS)
        return found


    def is_comfortable(self, peak: Peak, percent: int) -> bool:
        return all(
            size * 100 <= budget * percent
            for size, budget in zip(peak.bytes.values(), self.budgets, strict=True)
        )


def _plain_peaks(memory: MemoryModel, facts: Facts) -> PeakOf:
    pools = tuple(facts)

    def peak(reserved: Sizes, transient: Sizes) -> Iterable[int]:
        found = memory.projected_peak(
            facts,
            dict(zip(pools, reserved, strict=False)),
            dict(zip(pools, transient, strict=False)),
        )
        return [found.get(pool, 0) for pool in pools]

    return peak


class Row:
    """All waiting requests of a class that always get the same answer."""

    __slots__ = ("alone", "interactive", "servable", "service_class", "shape")

    def __init__(self, service_class: ServiceClass, shape: RowShape, idle: "Idle") -> None:
        self.service_class = service_class
        self.interactive = service_class is ServiceClass.INTERACTIVE
        self.shape = shape
        self.alone: Bytes | None = None
        """The peak on an idle engine, or None if it does not fit there."""
        self.servable = False
        """It would fit there and also leave the interactive reserve free."""
        prices = idle.prices
        if (cost := prices.new_group.cost(self)) is not None:
            peak = idle.pricer.peak(*cost)
            if peak.fits:
                self.alone = peak.bytes
                self.servable = self.interactive or prices.keeps_reserve(
                    idle.pricer, prices.nothing, *cost
                )


class Layout:
    """What one set of rows costs, now and with one more."""

    def __init__(self, prices: "Prices", rows: tuple[RowShape, ...], is_group: bool) -> None:
        self._prices = prices
        self._kinds: tuple[OperationKind, ...] = ("prefill", "decode")
        if is_group:
            self._kinds = ("prefill", "decode", "join")
        self._shape = shape = GroupShape(rows)
        self.reserved = prices.sizes(prices.memory.reserved(shape))
        fast = quick(prices.memory)
        self._more = fast.extend(shape) if fast else None
        self._steps: dict[tuple[OperationKind, int], Sizes | None] = {}
        self._padding: dict[Row, tuple[Fraction, bool]] = {}
        self._costs: dict[Row, tuple[Sizes, Sizes] | None] = {}

    def step(self, kind: OperationKind, chunk: int) -> Sizes | None:
        """None if it is not calibrated."""
        key = kind, chunk
        if key not in self._steps:
            prices = self._prices
            try:
                operation = Operation(kind, self._shape, self._shape, chunk)
                self._steps[key] = prices.sizes(prices.memory.transient(operation))
            except UncalibratedShape:
                self._steps[key] = None
        return self._steps[key]

    def lifetime(self, prefilling: bool) -> Sizes:
        """Temporary memory of every kind of step the group still needs."""
        decode = self.step("decode", self._prices.chunk)
        prefill = self.step("prefill", self._prices.chunk) if prefilling else decode
        if decode is None or prefill is None:
            return self._prices.nothing  # It cannot run, so it must not hold back other groups.
        return tuple(map(max, decode, prefill))

    def padding(self, row: Row) -> tuple[Fraction, bool]:
        """The share after a join, and whether it is allowed."""
        found = self._padding.get(row)
        if found is None:
            share = (
                self._more.padding_share(row.shape)
                if self._more
                else self._prices.memory.padding_share(self._with(row))
            )
            found = share, share * 100 <= self._prices.limits.max_padding_percent
            keep(self._padding, row, found, MOST_ROWS)
        return found

    def cost(self, row: Row) -> tuple[Sizes, Sizes] | None:
        """Cache of the group with this row, and the most temporary memory of all later steps
        and the join itself. None if it is not calibrated."""
        try:
            return self._costs[row]
        except KeyError:
            pass
        try:
            found = self._cost(row)
        except UncalibratedShape:
            found = None
        keep(self._costs, row, found, MOST_ROWS)
        return found

    def _cost(self, row: Row) -> tuple[Sizes, Sizes]:
        prices = self._prices
        if self._more is not None:
            cache, temporary = self._more.cost(self._kinds, row.shape, prices.chunk)
            return prices.in_cache(cache), prices.in_temporary(temporary)
        after, highest = self._with(row), prices.nothing
        for kind in self._kinds:
            before = self._shape if kind == "join" else after
            size = prices.memory.transient(Operation(kind, before, after, prices.chunk))
            highest = tuple(map(max, highest, prices.sizes(size)))
        return prices.sizes(prices.memory.reserved(after)), highest

    def _with(self, row: Row) -> GroupShape:
        return GroupShape((*self._shape.rows, row.shape))


class Idle:
    """What fits an engine without requests, for one set of baselines and budgets."""

    def __init__(self, prices: "Prices", facts: Facts) -> None:
        self.facts = facts
        self.prices = prices
        self.pricer = Pricer(prices.memory, facts, prices.peaks(facts, prices.nothing))
        self._rows: dict[ServiceClass, dict[RowShape, Row]] = {c: {} for c in ServiceClass}
        self._standing: dict[ServiceClass, dict[RowShape, Row]] = {c: {} for c in ServiceClass}

    def row(self, service_class: ServiceClass, shape: RowShape) -> Row:
        rows = self._rows[service_class]
        row = rows.get(shape)
        if row is None:
            fast = quick(self.prices.memory)
            like = fast.same_price(shape) if fast else shape
            standing = self._standing[service_class]
            row = standing.get(like)
            if row is None:
                row = Row(service_class, like, self)
                keep(standing, like, row, MOST_ROWS)
            keep(rows, shape, row, 4 * MOST_ROWS)
        return row


class Prices:
    """Prices of one memory model with one set of limits, one chunk size and one set of pools."""

    def __init__(
        self, memory: MemoryModel, limits: Limits, chunk: int, pools: tuple[PoolId, ...]
    ) -> None:
        self.memory = memory
        self.limits = limits
        self.chunk = chunk
        self.pools = pools
        """Sizes have one more entry, for cache in a pool that was not measured."""
        self.nothing: Sizes = (0,) * (len(pools) + 1)
        fast = quick(memory)
        self.in_cache = self._only(fast.cache_pool if fast else "")
        self.in_temporary = self._only(fast.temporary_pool if fast else "")
        self.new_group = Layout(self, (), is_group=False)
        self._layouts: dict[tuple[RowShape, ...], Layout] = {}
        self._pricers: tuple[Pricer, ...] = ()
        self._idle: Idle | None = None

        reference = RowShape(limits.reserve_prompt_tokens, limits.reserve_output_tokens)
        self.reference = self.sizes(memory.reserved(GroupShape((reference,))))
        self._reference_lifetime: Sizes | None = None
        alone = Layout(self, (reference,), is_group=True)
        if alone.step("prefill", chunk) is not None and alone.step("decode", chunk) is not None:
            self._reference_lifetime = alone.lifetime(prefilling=True)

    def sizes(self, found: Bytes) -> Sizes:
        known = tuple([found.get(pool, 0) for pool in self.pools])
        return (*known, sum(found.values()) - sum(known))

    def _only(self, pool: PoolId) -> Callable[[int], Sizes]:
        """Makes sizes that are zero except in one pool."""
        at = self.pools.index(pool) if pool in self.pools else len(self.pools)
        before, after = self.nothing[:at], self.nothing[at + 1 :]
        return lambda size: (*before, size, *after)

    def layout(self, rows: tuple[RowShape, ...]) -> Layout:
        # Taken out and put back, so that the first one is always the one not used for longest.
        found = self._layouts.pop(rows, None) or Layout(self, rows, is_group=True)
        keep(self._layouts, rows, found, MOST_LAYOUTS)
        return found

    def idle(self, facts: Facts) -> Idle:
        empty = idle(facts)
        if self._idle is None or self._idle.facts != empty:
            self._idle = Idle(self, empty)
        return self._idle

    def peaks(self, facts: Facts, least: Sizes) -> PeakOf:
        fast = quick(self.memory)
        if fast is None:
            return _plain_peaks(self.memory, facts)
        return fast.peaks(facts, dict(zip(self.pools, least, strict=False)))

    def pricer(self, facts: Facts, least: Sizes) -> Pricer:
        """For these facts, if at least `least` is reserved in every plan."""
        peak_of = self.peaks(facts, least)
        budgets = tuple(fact.budget for fact in facts.values())
        for found in self._pricers:
            if found.peak_of == peak_of and found.budgets == budgets:
                break
        else:
            found = Pricer(self.memory, facts, peak_of)
        self._pricers = _first(found, self._pricers, MOST_PRICERS)
        return found

    def keeps_reserve(
        self, pricer: Pricer, interactive: Sizes, other: Sizes, transient: Sizes
    ) -> bool:
        """A reference interactive request would still fit.

        Running interactive work uses the reserve first, so only the rest is kept free.
        """
        if self._reference_lifetime is None:
            return False
        reserved = tuple(map(add, other, map(max, interactive, self.reference)))
        return pricer.peak(reserved, tuple(map(max, transient, self._reference_lifetime))).fits


def keep[K, V](found: dict[K, V], key: K, value: V, most: int) -> None:
    """Add an entry, and forget the oldest if there are too many."""
    if len(found) >= most:
        del found[next(iter(found))]
    found[key] = value


def _first[T](item: T, items: tuple[T, ...], most: int) -> tuple[T, ...]:
    """The item in front of the others, and no more than `most` in total."""
    if items and items[0] is item:
        return items
    return (item, *(other for other in items if other is not item))[:most]


class _Remembered(threading.local):
    """One per thread, because every engine decides on a thread of its own."""

    prices: tuple[Prices, ...] = ()


_remembered = _Remembered()


def prices_for(
    memory: MemoryModel, limits: Limits, chunk: int, pools: tuple[PoolId, ...]
) -> Prices:
    """What is known about exactly this model. Models are pure values, so the object decides."""
    known, fast = _remembered.prices, quick(memory)
    for prices in known:
        same = prices.memory is memory or (fast is not None and fast.prices_like(prices.memory))
        if same and prices.chunk == chunk and prices.pools == pools and prices.limits == limits:
            break
    else:
        prices = Prices(memory, limits, chunk, pools)
    _remembered.prices = _first(prices, known, MOST_MODELS)
    return prices


def forget() -> None:
    """Start again without any price, for measurements and tests."""
    _remembered.prices = ()


def check_alone(shape: RowShape, facts: Facts, limits: Limits, memory: MemoryModel) -> Bytes | None:
    """None if the request fits an idle engine, else the minimum budget it needs.

    An empty mapping means that no budget helps, because the shape is not calibrated.
    """
    group = GroupShape((shape,))
    empty_engine = idle(facts)
    kinds: tuple[OperationKind, ...] = ("prefill", "decode")
    transient: dict[PoolId, int] = {}
    try:
        for kind in kinds:
            operation = Operation(kind, group, group, limits.chunk_tokens)
            for pool, size in memory.transient(operation).items():
                transient[pool] = max(transient.get(pool, 0), size)
        reserved = memory.reserved(group)
    except UncalibratedShape:
        return {}

    def peak(facts: Facts) -> Bytes:
        # Sorted, so that saved plans are identical byte for byte.
        return dict(sorted(memory.projected_peak(facts, reserved, transient).items()))

    alone = peak(empty_engine)
    if all(alone.get(pool, 0) <= fact.budget for pool, fact in facts.items()):
        return None

    # The safety margin grows with the budget. Repeat until the budget covers its own margin.
    budget: Bytes = dict.fromkeys(facts, 0)
    for _ in range(100):
        needed = peak({pool: replace(f, budget=budget[pool]) for pool, f in empty_engine.items()})
        if needed == budget:
            break
        budget = needed
    return budget
