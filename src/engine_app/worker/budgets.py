"""One budget per memory pool. See PRD section 7, Automatic budget."""

from collections.abc import Mapping, Sequence

from engine_app.contracts.memory import MIB, Bytes, PoolCapacity, PoolId

LOWEST = 1024 * MIB
_SHARES = {"unified": (50, 75), "device": (80, 95), "host": (25, 75)}
"""Default and highest share of a pool, in percent."""


class BadBudget(ValueError):
    """The message is safe to show."""


def allowed(pool: PoolCapacity) -> tuple[int, int]:
    """Lowest and highest budget. On a very small machine both are the same."""
    highest = pool.total * _SHARES[pool.kind][1] // 100
    return min(LOWEST, highest), highest


def automatic(pool: PoolCapacity) -> int:
    lowest, highest = allowed(pool)
    # Other programs on a GPU keep their memory. System memory can be reclaimed from them.
    others = pool.used_by_others if pool.kind == "device" else 0
    return min(max(pool.total * _SHARES[pool.kind][0] // 100 - others, lowest), highest)


def choose_budgets(pools: Sequence[PoolCapacity], wanted: Bytes | None) -> Mapping[PoolId, int]:
    """Use the wanted budgets and pick the rest automatically."""
    if wanted is not None and not wanted:
        # Must not turn into an automatic budget, which could be the share of another worker.
        raise BadBudget("No memory was assigned to this model.")
    wanted = wanted or {}
    if unknown := sorted(set(wanted) - {pool.id for pool in pools}):
        names = ", ".join(pool.id for pool in pools)
        raise BadBudget(f"There is no memory pool {unknown[0]!r}. This machine has: {names}.")
    for pool in pools:
        lowest, highest = allowed(pool)
        if pool.id in wanted and not lowest <= wanted[pool.id] <= highest:
            raise BadBudget(
                f"The budget for {pool.id} must be between {-(-lowest // MIB):,} and "
                f"{highest // MIB:,} MiB."
            )
    return {pool.id: wanted.get(pool.id, automatic(pool)) for pool in pools}
