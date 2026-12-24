"""Pool arithmetic and prices of single plans."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace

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


def add(parts: Iterable[Bytes]) -> Bytes:
    result: dict[PoolId, int] = {}
    for part in parts:
        for pool, size in part.items():
            result[pool] = result.get(pool, 0) + size
    return result


def highest(parts: Iterable[Bytes]) -> Bytes:
    result: dict[PoolId, int] = {}
    for part in parts:
        for pool, size in part.items():
            result[pool] = max(result.get(pool, 0), size)
    return result


def idle(facts: Facts) -> Facts:
    """The same pools with no request running."""
    return {pool: replace(f, in_use=f.baseline, live_cache=0) for pool, f in facts.items()}


@dataclass(frozen=True, slots=True)
class Pricer:
    memory: MemoryModel
    facts: Facts

    def transient(
        self, kinds: Iterable[OperationKind], before: GroupShape, after: GroupShape, chunk: int
    ) -> Bytes:
        """Raises UncalibratedShape."""
        return highest(
            self.memory.transient(Operation(kind, before, after, chunk)) for kind in kinds
        )

    def lifetime(self, shape: GroupShape, prefilling: bool, chunk: int) -> Bytes:
        """Temporary memory of every kind of step the group still needs."""
        kinds: tuple[OperationKind, ...] = ("decode",)
        if prefilling:
            kinds = ("prefill", "decode")
        return self.transient(kinds, shape, shape, chunk)

    def peak(self, reserved: Bytes, transient: Bytes) -> Bytes:
        # Sorted, so that saved plans are identical byte for byte.
        return dict(sorted(self.memory.projected_peak(self.facts, reserved, transient).items()))

    def fits(self, reserved: Bytes, peak: Bytes) -> bool:
        """A pool that is needed but was not measured never fits."""
        measured = all(pool in self.facts for pool, size in reserved.items() if size)
        return measured and all(peak.get(p, 0) <= f.budget for p, f in self.facts.items())


def check_alone(shape: RowShape, facts: Facts, limits: Limits, memory: MemoryModel) -> Bytes | None:
    """None if the request fits an idle engine, else the minimum budget it needs.

    An empty mapping means that no budget helps, because the shape is not calibrated.
    """
    group = GroupShape((shape,))
    empty_engine = idle(facts)
    pricer = Pricer(memory, empty_engine)
    try:
        transient = pricer.lifetime(group, True, limits.chunk_tokens)
        reserved = memory.reserved(group)
    except UncalibratedShape:
        return {}
    peak = pricer.peak(reserved, transient)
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
