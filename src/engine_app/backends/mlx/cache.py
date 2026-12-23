"""MLX-LM caches that always hold a whole number of blocks and no shared padding.

The upstream batch cache can outgrow the reservation in PRD section 7: it adds a full block
at any position, cuts the buffer at any position, and keeps padding that no row needs after
prompts of unequal length. These classes trim and round the buffer whenever its rows change.
"""

# The upstream classes have no type hints, and are absent on Windows.
# mypy: allow-subclassing-any

from collections.abc import Sequence
from typing import Any

import mlx.core
from mlx_lm.models import cache as upstream

mx: Any = mlx.core
_BatchKVCache: Any = upstream.BatchKVCache
_KVCache: Any = upstream.KVCache

BLOCK_TOKENS = 256


def _blocks(positions: int) -> int:
    return -(-positions // BLOCK_TOKENS) * BLOCK_TOKENS


def _resize(buffer: Any, start: int, width: int) -> Any:
    """Keep positions from `start`, cut or zero-filled to `width`, in a buffer of its own."""
    kept = buffer[..., start : start + width, :]
    missing = width - kept.shape[2]
    if missing:
        return mx.pad(kept, [(0, 0), (0, 0), (0, missing), (0, 0)])
    # A plain slice would keep the whole old buffer alive.
    return mx.contiguous(kept)


class BlockBatchCache(_BatchKVCache):
    keys: Any
    values: Any
    left_padding: Any
    _idx: int

    def update_and_fetch(self, keys: Any, values: Any) -> Any:
        width = _blocks(self._idx + keys.shape[2])
        if self.keys is None:
            rows, heads, _, head_width = keys.shape
            self.keys = mx.zeros((rows, heads, width, head_width), keys.dtype)
            self.values = mx.zeros((rows, heads, width, values.shape[3]), values.dtype)
        elif width > self.keys.shape[2]:
            self.keys = _resize(self.keys, 0, width)
            self.values = _resize(self.values, 0, width)
        # The buffer is now large enough, so upstream never grows it.
        return super().update_and_fetch(keys, values)

    def finalize(self) -> None:
        super().finalize()
        self._fit()

    def filter(self, batch_indices: Sequence[int]) -> None:
        if list(batch_indices) != list(range(self.offset.shape[0])):
            super().filter(batch_indices)
        self._fit()

    def extend(self, other: Any) -> None:
        super().extend(other)
        self._fit()

    def _fit(self) -> None:
        if self.keys is None:
            return
        shared_padding = min(self.left_padding.tolist())
        if shared_padding:
            self._idx -= shared_padding
            self.left_padding = self.left_padding - shared_padding
        width = _blocks(self._idx)
        if shared_padding or width != self.keys.shape[2]:
            self.keys = _resize(self.keys, shared_padding, width)
            self.values = _resize(self.values, shared_padding, width)
        # Start the copy now. Until it runs, the old buffer stays in memory.
        mx.async_eval(self.keys, self.values)


class BlockCache(_KVCache):
    """An empty cache for one new row. It exists to make `merge` build a BlockBatchCache."""

    @classmethod
    def merge(cls, caches: Sequence[Any]) -> BlockBatchCache:
        if any(cache.size() for cache in caches):
            raise ValueError("only empty caches can be merged")
        return BlockBatchCache([0] * len(caches))
