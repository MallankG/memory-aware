"""Memory pools, layouts and the pricing interface. All sizes are whole bytes."""

from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from typing import Literal, Protocol

type PoolId = str
type Bytes = Mapping[PoolId, int]
"""One entry per pool. A missing pool means zero."""

UNIFIED: PoolId = "unified"
HOST: PoolId = "host"
KIB = 1024
MIB = 1024 * KIB

type PoolKind = Literal["unified", "device", "host", "cells"]


@dataclass(frozen=True, slots=True)
class PoolCapacity:
    """What a machine offers, before a budget is chosen."""

    id: PoolId
    kind: PoolKind
    total: int
    used_by_others: int = 0


@dataclass(frozen=True, slots=True)
class Pool:
    id: PoolId
    kind: PoolKind
    total: int
    budget: int


@dataclass(frozen=True, slots=True)
class CacheGeometry:
    """How a loaded model spends cache memory.

    dense: rows in a group share a rectangle. Cost is charged to `pool`.
    cells: the cache was allocated at load time. `pool` is then a separate pool of kind
    "cells" so that the same bytes are not also counted in the device baseline.
    """

    layout: Literal["dense", "cells"]
    bytes_per_token: int
    block_tokens: int
    pool: PoolId


@dataclass(frozen=True, slots=True)
class RowShape:
    prompt_tokens: int
    max_output_tokens: int

    def __post_init__(self) -> None:
        if self.prompt_tokens < 1 or self.max_output_tokens < 1:
            raise ValueError("a row needs at least one prompt and one output token")

    @property
    def positions(self) -> int:
        return self.prompt_tokens + self.max_output_tokens


@dataclass(frozen=True, slots=True)
class GroupShape:
    rows: tuple[RowShape, ...] = ()


type OperationKind = Literal["prefill", "decode", "join", "remove", "finish_prefill"]


@dataclass(frozen=True, slots=True)
class Operation:
    kind: OperationKind
    before: GroupShape
    after: GroupShape
    chunk_tokens: int


@dataclass(frozen=True, slots=True)
class PoolFacts:
    """Measured state of one pool. Letters match PRD section 7."""

    budget: int
    baseline: int
    """W: idle memory after load and warm-up."""
    in_use: int
    """A: memory in use now."""
    live_cache: int = 0
    """L: live cache known to be inside both in_use and the reservations. 0 if unsure."""


class UncalibratedShape(Exception):
    """No calibration covers this operation, so it must not run."""


class MemoryModel(Protocol):
    """Prices layouts. Pure: no device access, no clock, no hidden state changes."""

    def reserved(self, shape: GroupShape) -> Bytes:
        """Cache held for a group if every row uses its full reply limit."""
        ...

    def transient(self, op: Operation) -> Bytes:
        """T: temporary memory of one operation. Raises UncalibratedShape."""
        ...

    def padding_share(self, shape: GroupShape) -> Fraction:
        """Unused share of the reserved positions. Always 0 for the cells layout."""
        ...

    def projected_peak(
        self, facts: Mapping[PoolId, PoolFacts], reserved: Bytes, transient: Bytes
    ) -> Bytes:
        """max(W + K, A + max(0, K - L)) + T + H for every pool in `facts`."""
        ...
