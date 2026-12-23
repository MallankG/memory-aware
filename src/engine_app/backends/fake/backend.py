"""A model backend with no model.

Replies are a fixed function of the prompt, so a row gives the same text alone, in a group,
or after its neighbours leave. Memory is simulated and can be made to fail or spike.
"""

import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from engine_app.contracts.backend import (
    BackendMemory,
    Capabilities,
    GroupId,
    ModelInfo,
    RowProgress,
    RowSpec,
    StepResult,
)
from engine_app.contracts.enums import FinishReason
from engine_app.contracts.errors import (
    AllocationFailed,
    BackendError,
    CapacityExceeded,
    UnknownGroup,
    UnknownRow,
)
from engine_app.contracts.memory import (
    KIB,
    MIB,
    UNIFIED,
    Bytes,
    CacheGeometry,
    Pool,
    PoolCapacity,
    PoolId,
)
from engine_app.contracts.requests import ModelRef

from .tokenizer import FakeTokenizer

FAKE_MODEL = ModelRef(alias="fake", backend="fake", path=Path("fake-model"), revision="0")
type Reply = Callable[[RowSpec], Sequence[int]]


def default_reply(row: RowSpec) -> Sequence[int]:
    """Endless lowercase letters that depend on the whole prompt."""
    seed = 7
    for token in row.prompt:
        seed = (seed * 31 + token) % 1_000_003
    return [97 + (seed + i * (1 + seed % 25)) % 26 for i in range(row.max_output_tokens)]


@dataclass(frozen=True, slots=True)
class FakeConfig:
    layout: Literal["dense", "cells"] = "dense"
    pool: PoolId = UNIFIED
    """Use "gpu:0" to imitate a separate GPU."""
    pool_total: int = 24 * 1024 * MIB
    context_tokens: int = 32_768
    bytes_per_token: int = 28 * KIB
    block_tokens: int = 256
    weights: int = 1024 * MIB
    cells: int = 32_768
    """Cache positions allocated at load. Cells layout only."""
    max_rows_per_group: int = 8
    max_groups: int = 8
    reply: Reply = default_reply


@dataclass(slots=True)
class _Row:
    spec: RowSpec
    reply: Sequence[int]
    consumed: int = 0
    produced: int = 0

    @property
    def positions(self) -> int:
        return self.consumed + self.produced


@dataclass(slots=True)
class Faults:
    """Set these at any time during a test."""

    fail_on_step: dict[int, BackendError] = field(default_factory=dict)
    """Raise on the nth step call, counted from 1 over all groups."""
    spike_on_step: dict[int, int] = field(default_factory=dict)
    """Add this many bytes to the peak of the nth step."""
    hard_limit: int | None = None
    """Raise AllocationFailed when active memory would exceed this."""


class FakeBackend:
    def __init__(self, config: FakeConfig | None = None) -> None:
        self.config = config or FakeConfig()
        self.faults = Faults()
        self.steps = 0
        self.closed = False
        self._groups: dict[GroupId, list[_Row]] = {}
        self._info: ModelInfo | None = None
        self._owner: int | None = None
        self._pooled = 0
        self._peak = 0

    # Loading

    def device_pools(self) -> Sequence[PoolCapacity]:
        if self.config.pool == UNIFIED:
            return ()
        return (PoolCapacity(self.config.pool, "device", self.config.pool_total),)

    def load(self, model: ModelRef, budgets: Bytes) -> ModelInfo:
        c = self.config
        if self._info is not None:
            raise BackendError("a model is already loaded")
        self._owner = threading.get_ident()
        cells_pool = None
        if c.layout == "cells":
            size = c.cells * c.bytes_per_token
            cells_pool = Pool(f"cells:{c.pool}", "cells", total=size, budget=size)
        budget = budgets.get(c.pool)
        if budget is not None and self._baseline() > budget:
            raise AllocationFailed("the model does not fit its budget")
        self._info = ModelInfo(
            alias=model.alias,
            context_tokens=c.context_tokens,
            geometry=CacheGeometry(
                layout=c.layout,
                bytes_per_token=c.bytes_per_token,
                block_tokens=c.block_tokens if c.layout == "dense" else 1,
                pool=cells_pool.id if cells_pool else c.pool,
            ),
            cells_pool=cells_pool,
        )
        self._peak = self._active()
        return self._info

    def tokenizer(self) -> FakeTokenizer:
        return FakeTokenizer()

    def capabilities(self) -> Capabilities:
        return Capabilities(
            max_rows_per_group=self.config.max_rows_per_group,
            max_groups=self.config.max_groups,
            dynamic_chunk=True,
            mixed_step=True,
        )

    # Groups and rows

    def create_group(self, group: GroupId) -> None:
        self._check_owner()
        if group in self._groups:
            raise CapacityExceeded(f"group {group} already exists")
        if len(self._groups) >= self.config.max_groups:
            raise CapacityExceeded("too many groups")
        self._groups[group] = []

    def add_row(self, group: GroupId, row: RowSpec) -> None:
        rows = self._rows(group)
        if any(r.spec.request_id == row.request_id for g in self._groups.values() for r in g):
            raise CapacityExceeded(f"row {row.request_id} already exists")
        if len(rows) >= self.config.max_rows_per_group:
            raise CapacityExceeded("too many rows in the group")
        if not row.prompt or row.max_output_tokens < 1:
            raise CapacityExceeded("a row needs a prompt and an output limit")
        if len(row.prompt) + row.max_output_tokens > self.config.context_tokens:
            raise CapacityExceeded("the row exceeds the model context")
        rows.append(_Row(row, self.config.reply(row)))

    def step(self, group: GroupId, chunk_tokens: int) -> StepResult:
        rows = self._rows(group)
        if chunk_tokens < 1:
            raise CapacityExceeded("chunk_tokens must be positive")
        self.steps += 1
        if (fault := self.faults.fail_on_step.get(self.steps)) is not None:
            raise fault
        before = self._active()
        progress = [self._advance(row, chunk_tokens) for row in rows]
        active = self._active()
        # A growing cache is copied, so the old and new buffers coexist for a moment.
        copied = before - self._baseline() if active > before else 0
        spike = self.faults.spike_on_step.get(self.steps, 0)
        self._note_peak(active + max(copied, spike))
        finished = {p.request_id for p in progress if p.finish is not None}
        self._drop(rows, finished)
        return StepResult(tuple(progress))

    def _advance(self, row: _Row, chunk_tokens: int) -> RowProgress:
        spec = row.spec
        remaining = len(spec.prompt) - row.consumed
        used = min(remaining, chunk_tokens)
        row.consumed += used
        if used < remaining:
            return RowProgress(spec.request_id, prompt_consumed=used)
        # The step that finishes the prompt also gives the first token.
        ended = row.produced >= len(row.reply)
        token = min(spec.end_token_ids, default=0) if ended else row.reply[row.produced]
        row.produced += 1
        finish = None
        if token in spec.end_token_ids:
            finish = FinishReason.STOP
        elif row.produced >= spec.max_output_tokens:
            finish = FinishReason.LENGTH
        return RowProgress(spec.request_id, used, (token,), finish)

    def remove_rows(self, group: GroupId, rows: Sequence[str]) -> None:
        held = self._rows(group)
        for request_id in rows:
            if all(r.spec.request_id != request_id for r in held):
                raise UnknownRow(request_id)
        self._drop(held, set(rows))

    def destroy_group(self, group: GroupId) -> None:
        self._drop(rows := self._rows(group), {r.spec.request_id for r in rows})
        del self._groups[group]

    # Memory

    def release_unused(self) -> None:
        self._check_owner()
        self._pooled = 0

    def synchronize(self) -> None:
        self._check_owner()

    def measure(self) -> BackendMemory:
        self._check_owner()
        pool = self.config.pool
        active, peak = self._active(), self._peak
        self._peak = active
        live: Mapping[PoolId, int] = {}
        if self._info is not None:
            live = {self._info.geometry.pool: self._live_cache()}
        return BackendMemory({pool: active}, {pool: self._pooled}, {pool: peak}, live)

    def close(self) -> None:
        self._groups.clear()
        self._info = None
        self._pooled = 0
        self.closed = True

    # Internals

    def _check_owner(self) -> None:
        if self._info is None:
            raise BackendError("no model is loaded")
        if threading.get_ident() != self._owner:
            raise BackendError("the backend was used from another thread")

    def _rows(self, group: GroupId) -> list[_Row]:
        self._check_owner()
        try:
            return self._groups[group]
        except KeyError:
            raise UnknownGroup(group) from None

    def _drop(self, rows: list[_Row], ids: set[str]) -> None:
        before = self._active()
        rows[:] = [r for r in rows if r.spec.request_id not in ids]
        self._pooled += before - self._active()

    def _baseline(self) -> int:
        c = self.config
        return c.weights + (c.cells * c.bytes_per_token if c.layout == "cells" else 0)

    def _live_cache(self) -> int:
        c = self.config
        if c.layout == "cells":
            return sum(r.positions for g in self._groups.values() for r in g) * c.bytes_per_token
        total = 0
        for rows in self._groups.values():
            longest = max((r.positions for r in rows), default=0)
            total += len(rows) * -(-longest // c.block_tokens) * c.block_tokens
        return total * c.bytes_per_token

    def _active(self) -> int:
        if self.closed:
            return 0
        return self._baseline() + (self._live_cache() if self.config.layout == "dense" else 0)

    def _note_peak(self, value: int) -> None:
        self._peak = max(self._peak, value)
        limit = self.faults.hard_limit
        if limit is not None and value > limit:
            raise AllocationFailed("simulated device memory is full")
