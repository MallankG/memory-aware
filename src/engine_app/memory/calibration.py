"""Measured temporary memory of model operations. Tables are immutable values."""

from dataclasses import dataclass, replace
from typing import Literal, get_args

from engine_app.contracts.codec import from_json, to_json
from engine_app.contracts.memory import (
    MIB,
    CacheGeometry,
    Operation,
    OperationKind,
    UncalibratedShape,
)

TRANSIENT_FLOOR = 256 * MIB
OPERATION_KINDS: tuple[OperationKind, ...] = get_args(OperationKind.__value__)


@dataclass(frozen=True, slots=True)
class CalibrationPoint:
    """One measured shape. Rows and positions describe the group after the operation."""

    kind: OperationKind
    rows: int
    chunk_tokens: int
    positions: int
    """Prompt plus reply limit of the longest row."""
    peak: int
    """Highest temporary bytes, on top of the memory in use before and after."""
    observed: int = 0
    """Highest temporary bytes seen in service. Below `peak` means an overestimate."""

    def __post_init__(self) -> None:
        if min(self.rows, self.chunk_tokens, self.positions, self.peak, self.observed) < 0:
            raise ValueError("calibration values cannot be negative")

    @property
    def shape(self) -> tuple[OperationKind, int, int, int]:
        return self.kind, self.rows, self.chunk_tokens, self.positions

    @property
    def size(self) -> tuple[int, int, int, int]:
        """Orders shapes so that a shape comes before every shape that covers it."""
        return self.rows * self.positions, self.chunk_tokens, self.rows, self.positions

    def covers(self, op: Operation) -> bool:
        rows, positions = _group_size(op)
        return (
            self.kind == op.kind
            and self.rows >= rows
            and self.chunk_tokens >= op.chunk_tokens
            and self.positions >= positions
        )


@dataclass(frozen=True, slots=True)
class CalibrationTable:
    source: str
    """Where the numbers come from, such as the machine, library version and model."""
    points: tuple[CalibrationPoint, ...] = ()
    format: Literal[1] = 1

    def __post_init__(self) -> None:
        if len({point.shape for point in self.points}) != len(self.points):
            raise ValueError("a shape appears twice in the calibration table")
        ordered = sorted(self.points, key=lambda point: (point.kind, point.size))
        object.__setattr__(self, "points", tuple(ordered))

    def find(self, op: Operation) -> CalibrationPoint:
        """The smallest calibrated shape that covers `op`. Raises UncalibratedShape."""
        return self._find(op.kind, *_group_size(op), op.chunk_tokens)

    def _find(self, kind: OperationKind, rows: int, positions: int, chunk: int) -> CalibrationPoint:
        for point in self.points:
            if (
                point.rows >= rows
                and point.positions >= positions
                and point.kind == kind
                and point.chunk_tokens >= chunk
            ):
                return point
        raise UncalibratedShape(
            f"no calibration covers {kind} with {rows} rows, {chunk} chunk tokens "
            f"and {positions} positions (table: {self.source})"
        )

    def transient(self, op: Operation) -> int:
        """T: the larger of 256 MiB or the calibrated peak plus 20%, in whole MiB."""
        return self.price(op.kind, *_group_size(op), op.chunk_tokens)

    def price(self, kind: OperationKind, rows: int, positions: int, chunk: int) -> int:
        """T for a group of this size after the operation. The rest of it does not matter."""
        with_reserve = -(-self._find(kind, rows, positions, chunk).peak * 6 // (5 * MIB)) * MIB
        return max(TRANSIENT_FLOOR, with_reserve)

    def record(self, point: CalibrationPoint) -> "CalibrationTable":
        """Add a calibration measurement. A repeated shape keeps its highest values."""
        others = []
        for old in self.points:
            if old.shape == point.shape:
                point = replace(
                    point,
                    peak=max(old.peak, point.peak),
                    observed=max(old.observed, point.observed),
                )
            else:
                others.append(old)
        return replace(self, points=(*others, point))

    def raised(self, op: Operation, temporary: int) -> "CalibrationTable":
        """Raise every shape that covers `op`, so a larger one is never priced below it."""
        return replace(
            self,
            points=tuple(
                replace(point, peak=max(point.peak, temporary)) if point.covers(op) else point
                for point in self.points
            ),
        )

    def to_json(self) -> bytes:
        return to_json(self)

    @classmethod
    def from_json(cls, data: bytes) -> "CalibrationTable":
        """Raises ValueError if the data is not a valid table."""
        return from_json(cls, data)


def synthetic_table(
    geometry: CacheGeometry,
    *,
    max_rows: int,
    max_positions: int,
    other_groups_bytes: int,
    max_chunk_tokens: int = 256,
) -> CalibrationTable:
    """Made-up numbers for the fake backend and tests. Never use them with a real model.

    Every operation is assumed to copy the whole group. FakeBackend also copies the cache of
    all other groups when one grows, so pass the most cache those can hold, or 0 if only
    one group runs.
    """
    sizes = [geometry.block_tokens]
    while sizes[-1] < max_positions:
        sizes.append(sizes[-1] * 2)
    return CalibrationTable(
        source="synthetic: not measured",
        points=tuple(
            CalibrationPoint(
                kind=kind,
                rows=rows,
                chunk_tokens=max_chunk_tokens,
                positions=positions,
                peak=rows * positions * geometry.bytes_per_token + other_groups_bytes,
            )
            for kind in OPERATION_KINDS
            for rows in range(1, max_rows + 1)
            for positions in sizes
        ),
    )


def _group_size(op: Operation) -> tuple[int, int]:
    rows = op.after.rows
    return len(rows), max((row.positions for row in rows), default=0)
