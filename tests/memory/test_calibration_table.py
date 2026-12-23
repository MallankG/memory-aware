import pytest
from hypothesis import given
from hypothesis import strategies as st

from engine_app.contracts.memory import (
    KIB,
    MIB,
    UNIFIED,
    CacheGeometry,
    GroupShape,
    Operation,
    OperationKind,
    RowShape,
    UncalibratedShape,
)
from engine_app.memory import CalibrationPoint, CalibrationTable, synthetic_table
from engine_app.memory.calibration import OPERATION_KINDS

SIZES = st.integers(1, 600)
POINTS = st.builds(
    CalibrationPoint,
    kind=st.sampled_from(OPERATION_KINDS),
    rows=st.integers(0, 4),
    chunk_tokens=st.sampled_from((1, 64, 256)),
    positions=SIZES,
    peak=st.integers(0, 2**62),
    observed=st.integers(0, 2**62),
)
TABLES = st.lists(POINTS, unique_by=lambda p: p.shape).map(
    lambda points: CalibrationTable("random \u00e9", tuple(points))
)


def op(rows: int, positions: int, chunk: int = 64, kind: OperationKind = "decode") -> Operation:
    group = GroupShape((RowShape(positions - 1, 1),) * rows)
    return Operation(kind, group, group, chunk)


def table(*points: tuple[int, int, int, int]) -> CalibrationTable:
    return CalibrationTable("test", tuple(CalibrationPoint("decode", *p) for p in points))


def test_the_operation_kinds_are_complete() -> None:
    assert set(OPERATION_KINDS) == {"prefill", "decode", "join", "remove", "finish_prefill"}


def test_the_smallest_covering_shape_is_used() -> None:
    t = table((4, 256, 4096, 1), (2, 256, 1024, 2), (2, 64, 1024, 3), (1, 64, 256, 4))
    assert t.find(op(1, 256)).peak == 4
    assert t.find(op(1, 257)).peak == 3
    assert t.find(op(2, 1024, chunk=65)).peak == 2
    assert t.find(op(3, 10)).peak == 1


@pytest.mark.parametrize(
    "missing",
    [op(5, 10), op(1, 4097), op(1, 10, chunk=257), op(1, 10, kind="join")],
)
def test_a_shape_that_nothing_covers_is_refused(missing: Operation) -> None:
    with pytest.raises(UncalibratedShape, match=f"no calibration covers {missing.kind}"):
        table((4, 256, 4096, 1)).transient(missing)


@given(TABLES, st.integers(0, 4), SIZES.filter(lambda n: n > 1), st.sampled_from((1, 64, 256)))
def test_lookup_never_skips_a_smaller_covering_shape(
    t: CalibrationTable, rows: int, positions: int, chunk: int
) -> None:
    wanted = op(rows, positions, chunk)
    covering = [p for p in t.points if p.covers(wanted)]
    if not covering:
        with pytest.raises(UncalibratedShape):
            t.find(wanted)
        return
    found = t.find(wanted)
    assert found in covering
    for other in covering:
        smaller = (
            other.rows <= found.rows
            and other.chunk_tokens <= found.chunk_tokens
            and other.positions <= found.positions
        )
        assert other == found or not smaller


@pytest.mark.parametrize(
    ("peak", "expected"),
    [
        (0, 256 * MIB),
        (320 * MIB, 384 * MIB),
        (320 * MIB + 1, 385 * MIB),
        (300 * MIB, 360 * MIB),
    ],
)
def test_temporary_memory_adds_a_fifth_and_has_a_floor(peak: int, expected: int) -> None:
    assert table((1, 64, 256, peak)).transient(op(1, 256)) == expected


def test_only_the_shape_after_the_operation_counts() -> None:
    big = GroupShape((RowShape(4000, 96),) * 4)
    small = GroupShape((RowShape(200, 56),))
    assert table((1, 64, 256, 1)).find(Operation("decode", big, small, 64)).peak == 1


@given(TABLES)
def test_json_is_lossless(t: CalibrationTable) -> None:
    assert CalibrationTable.from_json(t.to_json()) == t


def test_bad_json_is_refused() -> None:
    for data in (b"", b"{}", b'{"source": "x", "format": 2}'):
        with pytest.raises(ValueError):
            CalibrationTable.from_json(data)


def test_invalid_tables_are_refused() -> None:
    with pytest.raises(ValueError, match="twice"):
        table((1, 1, 1, 1), (1, 1, 1, 2))
    with pytest.raises(ValueError, match="negative"):
        table((1, 1, 1, -1))


def test_a_repeated_measurement_keeps_the_highest_peak() -> None:
    t = table((1, 64, 256, 10))
    assert t.record(CalibrationPoint("decode", 1, 64, 256, 5)) == t
    assert t.record(CalibrationPoint("decode", 1, 64, 256, 15)).points[0].peak == 15
    assert len(t.record(CalibrationPoint("join", 1, 64, 256, 5)).points) == 2


def test_the_synthetic_table_is_labelled_and_covers_its_limits() -> None:
    geometry = CacheGeometry("dense", 28 * KIB, 256, UNIFIED)
    t = synthetic_table(geometry, max_rows=3, max_positions=5000, other_groups_bytes=7)
    assert "synthetic" in t.source
    for kind in OPERATION_KINDS:
        assert t.find(op(3, 5000, chunk=256, kind=kind)).peak >= 3 * 5000 * 28 * KIB + 7
