"""Turns measurements into the PoolFacts the policy needs."""

from collections.abc import Collection, Iterable

from engine_app.contracts.backend import BackendMemory, GroupId
from engine_app.contracts.memory import Bytes, Pool, PoolFacts, PoolId

from .ledger import ReservationLedger


def memory_in_use(measured: BackendMemory, footprint: Bytes | None = None) -> Bytes:
    """Bytes the process holds per pool. Measure both the baseline and A this way.

    Buffers the library keeps for reuse count as used, because no other program can have
    them. `footprint` holds the platform's reading for system memory, if there is one. It
    includes the backend's share there, so the larger value counts, not the sum.
    """
    footprint = footprint or {}
    return {
        pool: max(
            measured.active.get(pool, 0) + measured.pooled.get(pool, 0), footprint.get(pool, 0)
        )
        for pool in measured.active.keys() | measured.pooled.keys() | footprint.keys()
    }


def pool_facts(
    pools: Iterable[Pool],
    *,
    baseline: Bytes,
    in_use: Bytes,
    live_cache: Bytes,
    ledger: ReservationLedger,
    live_groups: Collection[GroupId],
) -> dict[PoolId, PoolFacts]:
    """Build facts for every pool with a budget, including the cells pool.

    `live_groups` are the groups that hold rows in the backend. L is used only if each of
    them has a reservation and the live cache is no larger than what is reserved. Otherwise
    some of it is not inside K, and L is 0.
    """
    reserved = ledger.reserved()
    all_reserved = set(live_groups) <= set(ledger.group_ids)
    result = {}
    for pool in pools:
        live = live_cache.get(pool.id, 0)
        known = live if all_reserved and live <= reserved.get(pool.id, 0) else 0
        if pool.kind == "cells":
            # The cells were allocated at load, so only the occupied ones count here.
            result[pool.id] = PoolFacts(pool.budget, 0, live, known)
            continue
        if pool.id not in in_use and pool.id not in baseline:
            raise ValueError(f"pool {pool.id} has a budget but no memory reading")
        result[pool.id] = PoolFacts(
            budget=pool.budget,
            baseline=baseline.get(pool.id, 0),
            in_use=in_use.get(pool.id, 0),
            live_cache=known,
        )
    return result
