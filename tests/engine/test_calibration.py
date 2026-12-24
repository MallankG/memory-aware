"""Which sizes the service measures, with the fake backend in place of a model."""

import math

import pytest

from engine_app.backends.fake.backend import FAKE_MODEL, FakeBackend, FakeConfig
from engine_app.contracts.backend import ModelInfo, RowSpec
from engine_app.contracts.errors import CapacityExceeded
from engine_app.contracts.memory import (
    KIB,
    MIB,
    UNIFIED,
    GroupShape,
    Operation,
    PoolFacts,
    RowShape,
)
from engine_app.contracts.requests import Limits
from engine_app.engine.calibration import (
    KINDS,
    calibrate_service,
    layout_model,
    longest_row,
    service_sizes,
)
from engine_app.memory import CalibrationTable, LayoutMemoryModel
from engine_app.policy import check_alone

EMPTY = CalibrationTable("test")
LIMITS = Limits()


def loaded(backend: FakeBackend, budget: int) -> ModelInfo:
    return backend.load(FAKE_MODEL, {UNIFIED: budget})


def measured(
    config: FakeConfig, budget_mib: int, table: CalibrationTable = EMPTY
) -> tuple[CalibrationTable, ModelInfo, FakeBackend]:
    backend, budget = FakeBackend(config), budget_mib * MIB
    info = loaded(backend, budget)
    return (
        calibrate_service(backend, info, {UNIFIED: budget}, LIMITS, table),
        info,
        backend,
    )


def test_sizes_double_up_to_the_context_and_hold_the_reserve() -> None:
    info = loaded(FakeBackend(), 8192 * MIB)
    sizes = service_sizes(LIMITS, info, 32)
    lengths = [512, 1024, 2048, 2560, 4096, 8192, 16384, 32768]
    assert [(s.positions, s.most_rows) for s in sizes] == [
        (p, n) for p in lengths for n in (1, 2, 4, 8)
    ]
    assert {s.most_rows for s in service_sizes(LIMITS, info, 3)} == {1, 2, 3}


def test_sizes_stay_inside_a_small_or_uneven_context() -> None:
    small = loaded(FakeBackend(FakeConfig(context_tokens=2000)), 8192 * MIB)
    assert [s.positions for s in service_sizes(LIMITS, small, 1)] == [512, 1024, 2000]
    tiny = loaded(FakeBackend(FakeConfig(context_tokens=100)), 8192 * MIB)
    assert [s.positions for s in service_sizes(LIMITS, tiny, 1)] == [100]


@pytest.mark.parametrize("budget_mib", [2300, 3072, 4096, 8192])
@pytest.mark.parametrize("bytes_per_token", [28 * KIB, 192 * KIB])
def test_mem_05_every_request_that_fits_alone_has_a_price(
    budget_mib: int, bytes_per_token: int
) -> None:
    """The first impossible length is refused with a budget, never for a missing price."""
    table, info, backend = measured(FakeConfig(bytes_per_token=bytes_per_token), budget_mib)
    model = LayoutMemoryModel(info.geometry, table)
    idle = backend.measure().active[UNIFIED]
    facts = {UNIFIED: PoolFacts(budget_mib * MIB, idle, idle)}
    longest = longest_row(table, LIMITS.chunk_tokens)
    runs = [
        check_alone(RowShape(p - 1, 1), facts, LIMITS, model) is None
        for p in range(256, longest + 1, 256)
    ]
    # The fake copies its whole cache when it grows, so its real limit is known: K + 1.2 K.
    room = (budget_mib - 1024 - max(384, math.ceil(budget_mib / 10))) * MIB
    possible = min(info.context_tokens, room * 10 // 22 // bytes_per_token)
    served = max((256 * (i + 1) for i, ok in enumerate(runs) if ok), default=0)
    assert served >= possible * 0.85
    assert all(runs[: served // 256])


def test_groups_have_prices_beside_each_other() -> None:
    table, info, _ = measured(FakeConfig(), 8192)
    model = LayoutMemoryModel(info.geometry, table)
    for rows, positions in ((8, 768), (8, 2560), (4, 8448), (2, 16384), (1, 32768)):
        shape = GroupShape((RowShape(positions - 1, 1),) * rows)
        for kind in KINDS:
            assert model.transient(Operation(kind, shape, shape, LIMITS.chunk_tokens))


def test_measuring_again_measures_nothing() -> None:
    table, *_ = measured(FakeConfig(), 3072)
    again, _, backend = measured(FakeConfig(), 3072, table)
    assert again == table
    assert backend.steps == 0


def test_measuring_continues_where_it_stopped() -> None:
    backend, budget = FakeBackend(), {UNIFIED: 3072 * MIB}
    info = loaded(backend, 3072 * MIB)
    saved: list[CalibrationTable] = []
    partial = calibrate_service(
        backend, info, budget, LIMITS, EMPTY, save=saved.append, stop=lambda: len(saved) == 3
    )
    assert partial == saved[-1] and len(saved) == 3
    whole, *_ = measured(FakeConfig(), 3072)
    rest, _, other = measured(FakeConfig(), 3072, partial)
    _, _, fresh = measured(FakeConfig(), 3072)
    assert rest == whole
    assert other.steps < fresh.steps


def test_the_work_is_bounded_by_the_context_and_the_row_limit() -> None:
    """Prompt tokens of the long rows decide the run time with a real model."""
    config = FakeConfig()
    backend = FakeBackend(config)
    info = loaded(backend, 1024 * 1024 * MIB)
    groups: list[str] = []
    calibrate_service(
        backend, info, {UNIFIED: 1024 * 1024 * MIB}, LIMITS, EMPTY, progress=groups.append
    )
    # Eight lengths with 1, 2, 4 and 8 rows. Nothing is added when the context fits.
    assert len(groups) == 32


def test_longest_row_needs_every_kind_and_the_chunk_size() -> None:
    table, *_ = measured(FakeConfig(), 3072)
    assert longest_row(table, 256) > 2560
    assert longest_row(table, 512) == 0
    assert longest_row(EMPTY, 256) == 0
    without = CalibrationTable("t", tuple(p for p in table.points if p.kind != "join"))
    assert longest_row(without, 256) == 0


# Cells


def cells_measured(
    config: FakeConfig, spike: int = 0
) -> tuple[CalibrationTable, ModelInfo, FakeBackend]:
    backend, budget = FakeBackend(config), {"gpu:0": 8192 * MIB}
    if spike:
        backend.faults.spike_on_step = dict.fromkeys(range(1, 10_000), spike)
    info = backend.load(FAKE_MODEL, budget)
    return calibrate_service(backend, info, budget, LIMITS, EMPTY), info, backend


CELLS = FakeConfig(layout="cells", pool="gpu:0")


def test_temporary_memory_of_cells_is_measured_on_the_device() -> None:
    table, info, _ = cells_measured(CELLS, spike=700 * MIB)
    assert {point.peak for point in table.points} == {700 * MIB}
    model = layout_model(info, table, "gpu:0")
    shape = GroupShape((RowShape(2000, 100),) * 4)
    assert model.transient(Operation("decode", shape, shape, 256)) == {"gpu:0": 840 * MIB}


def test_sizes_for_cells_are_few_and_never_exceed_the_supply() -> None:
    class Strict(FakeBackend):
        """The real backend refuses rows that could run out of cells."""

        def add_row(self, group: int, row: RowSpec) -> None:
            rows = [r.spec for g in self._groups.values() for r in g] + [row]
            used = sum(len(r.prompt) + r.max_output_tokens for r in rows)
            if used > self.config.cells:
                raise CapacityExceeded("too few cells")
            super().add_row(group, row)

    backend, budget = Strict(CELLS), {"gpu:0": 8192 * MIB}
    info = backend.load(FAKE_MODEL, budget)
    assert info.cells_pool is not None
    table = calibrate_service(backend, info, budget, LIMITS, EMPTY)
    assert min(p.positions for p in table.points if p.positions) == 512
    assert len({p.positions for p in table.points}) < 16
    # One row may have the whole context. A group has less, because every row needs cells.
    assert longest_row(table, 256, rows=1) == info.context_tokens
    assert info.context_tokens // 2 < longest_row(table, 256, rows=8) < info.context_tokens


def test_a_real_request_for_cells_passes_the_policy() -> None:
    table, info, backend = cells_measured(CELLS)
    assert info.cells_pool is not None
    idle = backend.measure().active["gpu:0"]
    supply = info.cells_pool
    facts = {
        "gpu:0": PoolFacts(8192 * MIB, idle, idle),
        supply.id: PoolFacts(supply.budget, 0, 0),
    }
    model = layout_model(info, table, "gpu:0")
    assert check_alone(RowShape(info.context_tokens - 100, 100), facts, LIMITS, model) is None
