import pytest

from engine_app.contracts.backend import BackendMemory
from engine_app.contracts.memory import (
    HOST,
    KIB,
    MIB,
    UNIFIED,
    CacheGeometry,
    Pool,
    PoolFacts,
    RowShape,
)
from engine_app.memory import (
    CalibrationTable,
    LayoutMemoryModel,
    ReservationLedger,
    memory_in_use,
    pool_facts,
)

POOL = Pool(UNIFIED, "unified", 8192 * MIB, 4096 * MIB)


def ledger(pool: str = UNIFIED) -> ReservationLedger:
    geometry = CacheGeometry("dense", 28 * KIB, 256, pool)
    result = ReservationLedger(LayoutMemoryModel(geometry, CalibrationTable("none")))
    result.reserve(1, "a", RowShape(512, 256))  # 21 MiB
    return result


@pytest.mark.parametrize(
    ("live", "groups", "known"),
    [
        (7 * MIB, {1}, 7 * MIB),
        (21 * MIB, {1}, 21 * MIB),
        (21 * MIB + 1, {1}, 0),  # more cache than was promised
        (7 * MIB, {1, 2}, 0),  # group 2 has no reservation
    ],
)
def test_live_cache_counts_only_when_attribution_is_sure(
    live: int, groups: set[int], known: int
) -> None:
    facts = pool_facts(
        [POOL],
        baseline={UNIFIED: 1000 * MIB},
        in_use={UNIFIED: 1100 * MIB},
        live_cache={UNIFIED: live},
        ledger=ledger(),
        live_groups=groups,
    )
    assert facts == {UNIFIED: PoolFacts(4096 * MIB, 1000 * MIB, 1100 * MIB, known)}


def test_cells_count_only_occupied_cells() -> None:
    cells = Pool("cells:gpu:0", "cells", 896 * MIB, 896 * MIB)
    facts = pool_facts(
        [cells],
        baseline={},
        in_use={},
        live_cache={cells.id: 5 * MIB},
        ledger=ledger(cells.id),
        live_groups=[1],
    )
    assert facts == {cells.id: PoolFacts(896 * MIB, 0, 5 * MIB, 5 * MIB)}


def test_a_pool_without_a_reading_is_refused() -> None:
    with pytest.raises(ValueError, match="host"):
        pool_facts(
            [Pool(HOST, "host", MIB, MIB)],
            baseline={},
            in_use={},
            live_cache={},
            ledger=ledger(),
            live_groups=[],
        )


def test_reusable_buffers_and_the_platform_reading_count_as_used() -> None:
    measured = BackendMemory({"gpu:0": 10}, {"gpu:0": 5}, {"gpu:0": 99}, {})
    assert memory_in_use(measured, {HOST: 7}) == {"gpu:0": 15, HOST: 7}
    assert memory_in_use(measured, {"gpu:0": 40}) == {"gpu:0": 40}
