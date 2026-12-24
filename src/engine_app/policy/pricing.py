"""Pool arithmetic, and prices that stay the same from one plan to the next.

A price depends on the memory model, the limits, the chunk size and the rows. None of these change
in most steps, so `Prices` remembers what it was told. It belongs to exactly one memory model and
one set of limits: a corrected calibration is a new model and starts empty. Prices of an idle engine
also depend on baseline and budget, so `Idle` belongs to exactly one set of those. Everything
remembered has a fixed number of entries, and nothing here changes a decision.
"""

import threading
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import Protocol, cast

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

type Facts = Mapping[PoolId, PoolFacts]
type PeakOf = Callable[[Bytes, Bytes], Bytes]
"""Projected peak for reserved cache and temporary memory, with fixed facts."""

MOST_MODELS = 4
"""Normal and small chunks, each with the model before and after a correction."""
MOST_LAYOUTS = 64
MOST_ROWS = 1024


class Extension(Protocol):
    """A group with one more row. Every answer equals that of the MemoryModel for all rows."""

    def reserved(self, row: RowShape) -> Bytes: ...

    def padding_share(self, row: RowShape) -> Fraction: ...

    def transient(self, kind: OperationKind, row: RowShape, chunk_tokens: int) -> Bytes:
        """Raises UncalibratedShape."""
        ...


class QuickMemoryModel(MemoryModel, Protocol):
    """What a MemoryModel can offer beyond the contract to be asked less often.

    Models without these methods work as well, only slower.
    """

    def prices_like(self, other: MemoryModel) -> bool:
        """`other` is certain to give the same answers. False if unsure."""
        ...

    def same_price(self, row: RowShape) -> RowShape:
        """One row that stands for all with the same price, in every group and beside any row."""
        ...

    def extend(self, group: GroupShape) -> Extension: ...

    def peaks(self, facts: Facts) -> PeakOf:
        """`projected_peak` for these facts. The pools of a result are in the order of `facts`."""
        ...


@dataclass(frozen=True, slots=True)
class _PlainExtension:
    memory: MemoryModel
    before: GroupShape

    def _after(self, row: RowShape) -> GroupShape:
        return GroupShape((*self.before.rows, row))

    def reserved(self, row: RowShape) -> Bytes:
        return self.memory.reserved(self._after(row))

    def padding_share(self, row: RowShape) -> Fraction:
        return self.memory.padding_share(self._after(row))

    def transient(self, kind: OperationKind, row: RowShape, chunk_tokens: int) -> Bytes:
        after = self._after(row)
        before = self.before if kind == "join" else after
        return self.memory.transient(Operation(kind, before, after, chunk_tokens))


def quick(memory: MemoryModel) -> QuickMemoryModel | None:
    return cast(QuickMemoryModel, memory) if hasattr(memory, "same_price") else None


def add(first: Bytes, second: Bytes) -> Bytes:
    if not first or not second:
        return first or second
    result = dict(first)
    for pool, size in second.items():
        result[pool] = result.get(pool, 0) + size
    return result


def highest(first: Bytes, second: Bytes) -> Bytes:
    if not first or not second:
        return first or second
    result = dict(first)
    for pool, size in second.items():
        if size > result.get(pool, 0):
            result[pool] = size
    return result


def idle(facts: Facts) -> Facts:
    """The same pools with no request running."""
    return {pool: replace(f, in_use=f.baseline, live_cache=0) for pool, f in facts.items()}


class Pricer:
    """Peaks for one set of facts."""

    def __init__(self, memory: MemoryModel, facts: Facts) -> None:
        # Sorted, so that saved plans are identical byte for byte.
        self.facts = facts = dict(sorted(facts.items()))
        self._budgets = [(pool, fact.budget) for pool, fact in facts.items()]
        fast = quick(memory)
        self.peak: PeakOf = (
            fast.peaks(facts)
            if fast
            else lambda reserved, transient: dict(
                sorted(memory.projected_peak(facts, reserved, transient).items())
            )
        )
        whole = 1
        for _, budget in self._budgets:
            whole *= max(1, budget)
        self._shares = [(pool, whole // max(1, budget)) for pool, budget in self._budgets]

    def fits(self, reserved: Bytes, peak: Bytes) -> bool:
        """A pool that is needed but was not measured never fits."""
        for pool, budget in self._budgets:
            if peak.get(pool, 0) > budget:
                return False
        return all(pool in self.facts for pool, size in reserved.items() if size)

    def is_comfortable(self, peak: Bytes, percent: int) -> bool:
        return all(peak.get(pool, 0) * 100 <= budget * percent for pool, budget in self._budgets)

    def tightness(self, peak: Bytes) -> list[int]:
        """Used share of each budget, fullest pool first. Compares plans over several pools.

        The shares have one common denominator, the product of all budgets, so whole numbers do.
        """
        return sorted((peak.get(pool, 0) * scale for pool, scale in self._shares), reverse=True)


class Row:
    """All waiting requests of a class that always get the same answer."""

    __slots__ = ("alone", "interactive", "servable", "service_class", "shape")

    def __init__(self, service_class: ServiceClass, shape: RowShape, idle: "Idle") -> None:
        self.service_class = service_class
        self.interactive = service_class is ServiceClass.INTERACTIVE
        self.shape = shape
        self.alone, self.servable = idle.price(shape, self.interactive)
        """The peak on an idle engine, or None if it does not fit there."""


@dataclass(frozen=True, slots=True)
class Joined:
    """The price of a group after one more row."""

    reserved: Bytes
    lifetime: Bytes
    """Temporary memory of the join and of every later step."""


class Layout:
    """What one set of rows costs, now and with one more."""

    def __init__(self, prices: "Prices", rows: tuple[RowShape, ...], is_group: bool) -> None:
        self._prices = prices
        self._is_group = is_group
        self._shape = shape = GroupShape(rows)
        memory = prices.memory
        self.reserved = memory.reserved(shape)
        fast = quick(memory)
        self._more: Extension = fast.extend(shape) if fast else _PlainExtension(memory, shape)
        self._steps: dict[tuple[OperationKind, int], Bytes | None] = {}
        self._padding: dict[RowShape, tuple[Fraction, bool]] = {}
        self._joined: dict[RowShape, Joined | None] = {}

    def step(self, kind: OperationKind, chunk: int) -> Bytes | None:
        """None if it is not calibrated."""
        key = kind, chunk
        if key not in self._steps:
            try:
                operation = Operation(kind, self._shape, self._shape, chunk)
                self._steps[key] = self._prices.memory.transient(operation)
            except UncalibratedShape:
                self._steps[key] = None
        return self._steps[key]

    def lifetime(self, prefilling: bool) -> Bytes:
        """Temporary memory of every kind of step the group still needs."""
        decode = self.step("decode", self._prices.chunk)
        prefill = self.step("prefill", self._prices.chunk) if prefilling else decode
        if decode is None or prefill is None:
            return {}  # It cannot run, so it must not hold back other groups.
        return highest(decode, prefill)

    def padding(self, row: RowShape) -> tuple[Fraction, bool]:
        """The share after a join, and whether it is allowed."""
        found = self._padding.get(row)
        if found is None:
            share = self._more.padding_share(row)
            found = share, share * 100 <= self._prices.limits.max_padding_percent
            _keep(self._padding, row, found, MOST_ROWS)
        return found

    def joined(self, row: RowShape) -> Joined | None:
        """None if it is not calibrated."""
        try:
            return self._joined[row]
        except KeyError:
            pass
        more, chunk = self._more, self._prices.chunk
        found = None
        try:
            lifetime = highest(
                more.transient("prefill", row, chunk), more.transient("decode", row, chunk)
            )
            if self._is_group:
                lifetime = highest(lifetime, more.transient("join", row, chunk))
            found = Joined(more.reserved(row), lifetime)
        except UncalibratedShape:
            pass
        _keep(self._joined, row, found, MOST_ROWS)
        return found


class Idle:
    """What fits an engine without requests, for one set of baselines and budgets."""

    def __init__(self, prices: "Prices", facts: Facts) -> None:
        self.facts = facts
        self._prices = prices
        self._pricer = Pricer(prices.memory, facts)
        self._rows: dict[ServiceClass, dict[RowShape, Row]] = {c: {} for c in ServiceClass}
        self._found: dict[ServiceClass, dict[RowShape, Row]] = {c: {} for c in ServiceClass}

    def row(self, service_class: ServiceClass, shape: RowShape) -> Row:
        rows = self._rows[service_class]
        row = rows.get(shape)
        if row is None:
            fast = quick(self._prices.memory)
            standing = fast.same_price(shape) if fast else shape
            found = self._found[service_class]
            row = found.get(standing)
            if row is None:
                row = Row(service_class, standing, self)
                _keep(found, standing, row, MOST_ROWS)
            _keep(rows, shape, row, 4 * MOST_ROWS)
        return row

    def price(self, shape: RowShape, interactive: bool) -> tuple[Bytes | None, bool]:
        """The peak if a new group with this row fits, and if it also leaves the reserve free."""
        pricer, after = self._pricer, self._prices.new_group.joined(shape)
        if after is None:
            return None, False
        peak = pricer.peak(after.reserved, after.lifetime)
        if not pricer.fits(after.reserved, peak):
            return None, False
        return peak, interactive or self._prices.keeps_reserve(
            pricer, {}, after.reserved, after.lifetime
        )


class Prices:
    """Prices of one memory model with one set of limits and one chunk size."""

    def __init__(self, memory: MemoryModel, limits: Limits, chunk: int) -> None:
        self.memory = memory
        self.limits = limits
        self.chunk = chunk
        self.new_group = Layout(self, (), is_group=False)
        self._layouts: dict[tuple[RowShape, ...], Layout] = {}
        self._idle: Idle | None = None
        reference = RowShape(limits.reserve_prompt_tokens, limits.reserve_output_tokens)
        self.reference = memory.reserved(GroupShape((reference,)))
        found = self.new_group.joined(reference)
        self._reference_lifetime = found.lifetime if found else None

    def layout(self, rows: tuple[RowShape, ...]) -> Layout:
        # Taken out and put back, so that the first one is always the one not used for longest.
        found = self._layouts.pop(rows, None) or Layout(self, rows, is_group=True)
        _keep(self._layouts, rows, found, MOST_LAYOUTS)
        return found

    def idle(self, facts: Facts) -> Idle:
        empty = idle(facts)
        if self._idle is None or self._idle.facts != empty:
            self._idle = Idle(self, empty)
        return self._idle

    def keeps_reserve(
        self, pricer: Pricer, interactive: Bytes, other: Bytes, transient: Bytes
    ) -> bool:
        """A reference interactive request would still fit.

        Running interactive work uses the reserve first, so only the rest is kept free.
        """
        if self._reference_lifetime is None:
            return False
        reserved = add(other, highest(interactive, self.reference))
        peak = pricer.peak(reserved, highest(transient, self._reference_lifetime))
        return pricer.fits(reserved, peak)


def _keep[K, V](found: dict[K, V], key: K, value: V, most: int) -> None:
    """Add an entry, and forget the oldest if there are too many."""
    if len(found) >= most:
        del found[next(iter(found))]
    found[key] = value


class _Memory(threading.local):
    """One per thread, because every engine decides on a thread of its own."""

    def __init__(self) -> None:
        self.prices: Sequence[Prices] = ()


_remembered = _Memory()


def prices_for(memory: MemoryModel, limits: Limits, chunk: int) -> Prices:
    """What is known about exactly this model. Models are pure values, so the object decides."""
    known, fast = _remembered.prices, quick(memory)
    for prices in known:
        same = prices.memory is memory or (fast is not None and fast.prices_like(prices.memory))
        if same and prices.chunk == chunk and prices.limits == limits:
            break
    else:
        prices = Prices(memory, replace(limits), chunk)
        known = known[: MOST_MODELS - 1]
    if not known or known[0] is not prices:
        _remembered.prices = (prices, *(p for p in known if p is not prices))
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
    kinds: Iterable[OperationKind] = ("prefill", "decode")
    transient: Bytes = {}
    try:
        for kind in kinds:
            transient = highest(
                transient, memory.transient(Operation(kind, group, group, limits.chunk_tokens))
            )
        reserved = memory.reserved(group)
    except UncalibratedShape:
        return {}
    peak = Pricer(memory, empty_engine).peak(reserved, transient)
    if all(peak.get(pool, 0) <= fact.budget for pool, fact in facts.items()):
        return None

    # The safety margin grows with the budget. Repeat until the budget covers its own margin.
    budget: Bytes = dict.fromkeys(facts, 0)
    for _ in range(100):
        trial = {pool: replace(f, budget=budget[pool]) for pool, f in empty_engine.items()}
        needed = Pricer(memory, trial).peak(reserved, transient)
        if needed == budget:
            break
        budget = needed
    return budget
