"""MLX-LM behind the ModelBackend contract, with one BatchGenerator per group."""

import contextlib
import gc
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import mlx.core as mx
from mlx_lm.generate import BatchGenerator, StopSequences
from mlx_lm.sample_utils import greedy_sampler, make_sampler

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
from engine_app.contracts.memory import Bytes, PoolCapacity
from engine_app.contracts.requests import ModelRef, RequestId, Sampling

from .cache import BlockCache
from .device import WiredLimit, guard, has_separate_gpu, pool_id
from .loading import LoadedModel, load_local, weight_bytes
from .tokenizer import MlxTokenizer

MAX_ROWS_PER_GROUP = 32
MAX_GROUPS = 8


@dataclass(slots=True)
class _Row:
    uid: int
    consumed: int = 0


@dataclass(slots=True)
class _Group:
    generator: Any
    """None after a failed step, because its state can no longer be trusted."""
    rows: dict[RequestId, _Row] = field(default_factory=dict)


class MlxBackend:
    def __init__(self) -> None:
        self._groups: dict[GroupId, _Group] = {}
        self._loaded: LoadedModel | None = None
        self._wired: WiredLimit | None = None
        self._owner: int | None = None

    # Loading

    def device_pools(self) -> Sequence[PoolCapacity]:
        if not has_separate_gpu():
            return ()
        total = int(mx.device_info()["total_memory"])
        return (PoolCapacity(pool_id(), "device", total),)

    def load(self, model: ModelRef, budgets: Bytes) -> ModelInfo:
        if self._loaded is not None:
            raise BackendError("a model is already loaded")
        pool = pool_id()
        budget = budgets.get(pool)
        if budget is not None and weight_bytes(model.path) > budget:
            raise AllocationFailed("the model does not fit its budget")
        self._owner = threading.get_ident()
        try:
            loaded = guard(lambda: load_local(model.path, pool))
        except AllocationFailed:
            raise
        except Exception as error:
            # A damaged file also raises RuntimeError. That is not a lost device.
            raise BackendError(f"the model could not be loaded: {error}") from error
        if budget is not None and mx.get_active_memory() > budget:
            del loaded
            self._free_buffers()
            raise AllocationFailed("the model does not fit its budget")
        self._loaded = loaded
        self._wired = WiredLimit()
        return ModelInfo(model.alias, loaded.context_tokens, loaded.geometry)

    def tokenizer(self) -> MlxTokenizer:
        return self._model().tokenizer

    def capabilities(self) -> Capabilities:
        return Capabilities(
            max_rows_per_group=MAX_ROWS_PER_GROUP,
            max_groups=MAX_GROUPS,
            dynamic_chunk=True,
            mixed_step=True,
        )

    # Groups and rows

    def create_group(self, group: GroupId) -> None:
        self._check_owner()
        if group in self._groups:
            raise CapacityExceeded(f"group {group} already exists")
        if len(self._groups) >= MAX_GROUPS:
            raise CapacityExceeded("too many groups")
        # The constructor sets the wired limit, which must not happen during device work.
        self.synchronize()
        # Both sizes are the row limit, so no row ever waits inside the generator.
        generator = BatchGenerator(
            self._model().model,
            completion_batch_size=MAX_ROWS_PER_GROUP,
            prefill_batch_size=MAX_ROWS_PER_GROUP,
        )
        assert self._wired is not None
        self._wired.adopt(generator)
        self._groups[group] = _Group(generator)

    def add_row(self, group: GroupId, row: RowSpec) -> None:
        held = self._usable(group)
        loaded = self._model()
        if any(row.request_id in other.rows for other in self._groups.values()):
            raise CapacityExceeded(f"row {row.request_id} already exists")
        if len(held.rows) >= MAX_ROWS_PER_GROUP:
            raise CapacityExceeded("too many rows in the group")
        if not row.prompt or row.max_output_tokens < 1:
            raise CapacityExceeded("a row needs a prompt and an output limit")
        if len(row.prompt) + row.max_output_tokens > loaded.context_tokens:
            raise CapacityExceeded("the row exceeds the model context")
        # MLX does not check indices, so a bad ID would read stray memory.
        if min(row.prompt) < 0 or max(row.prompt) >= loaded.vocabulary:
            raise CapacityExceeded("the prompt has a token the model does not know")
        (uid,) = held.generator.insert(
            [list(row.prompt)],
            max_tokens=[row.max_output_tokens],
            caches=[[BlockCache() for _ in loaded.model.layers]],
            samplers=[_sampler(row.sampling)],
            stop_sequences=[StopSequences([(token,) for token in sorted(row.end_token_ids)])],
        )
        held.rows[row.request_id] = _Row(uid)

    def step(self, group: GroupId, chunk_tokens: int) -> StepResult:
        held = self._usable(group)
        if chunk_tokens < 1:
            raise CapacityExceeded("chunk_tokens must be positive")
        if not held.rows:
            return StepResult()
        held.generator.prefill_step_size = chunk_tokens
        prompts, replies = self._run(held, lambda: held.generator.next())

        names = {row.uid: request_id for request_id, row in held.rows.items()}
        progress = []
        for reply in replies:
            name = names[reply.uid]
            finish = FinishReason(reply.finish_reason) if reply.finish_reason else None
            progress.append(RowProgress(name, tokens=(int(reply.token),), finish=finish))
            if finish is not None:
                del held.rows[name]
        for prompt in prompts:
            name = names[prompt.uid]
            row = held.rows[name]
            done = prompt.progress[0]
            progress.append(RowProgress(name, prompt_consumed=done - row.consumed))
            row.consumed = done
        return StepResult(tuple(progress))

    def remove_rows(self, group: GroupId, rows: Sequence[RequestId]) -> None:
        held = self._usable(group)
        for request_id in rows:
            if request_id not in held.rows:
                raise UnknownRow(request_id)
        uids = [held.rows[request_id].uid for request_id in set(rows)]

        def remove() -> None:
            # The next token is already being computed from the buffers that change here.
            mx.synchronize(held.generator.stream)
            with mx.stream(held.generator.stream):
                held.generator.remove(uids)

        self._run(held, remove)
        for request_id in set(rows):
            del held.rows[request_id]

    def destroy_group(self, group: GroupId) -> None:
        held = self._group(group)
        try:
            if held.generator is not None:
                self._wait(held)
        finally:
            del self._groups[group]

    # Memory

    def release_unused(self) -> None:
        self._check_owner()
        mx.clear_cache()

    def synchronize(self) -> None:
        self._check_owner()
        for held in self._groups.values():
            if held.generator is not None:
                self._wait(held)

    def measure(self) -> BackendMemory:
        self.synchronize()
        pool = pool_id()
        active = int(mx.get_active_memory())
        # MLX restarts the peak at zero, not at the active size.
        peak = max(active, int(mx.get_peak_memory()))
        mx.reset_peak_memory()
        live = sum(
            held.generator.prompt_cache_nbytes
            for held in self._groups.values()
            if held.generator is not None
        )
        pooled = int(mx.get_cache_memory())
        return BackendMemory({pool: active}, {pool: pooled}, {pool: peak}, {pool: live})

    def close(self) -> None:
        if self._loaded is None:
            return
        self._check_owner()
        for group in list(self._groups):
            # After a device failure there is nothing left to wait for.
            with contextlib.suppress(BackendError):
                self.destroy_group(group)
        self._groups.clear()
        if self._wired is not None:
            self._wired.restore()
        self._wired = None
        self._loaded = None
        self._free_buffers()

    # Internals

    def _model(self) -> LoadedModel:
        if self._loaded is None:
            raise BackendError("no model is loaded")
        return self._loaded

    def _check_owner(self) -> None:
        self._model()
        if threading.get_ident() != self._owner:
            raise BackendError("the backend was used from another thread")

    def _group(self, group: GroupId) -> _Group:
        self._check_owner()
        try:
            return self._groups[group]
        except KeyError:
            raise UnknownGroup(group) from None

    def _usable(self, group: GroupId) -> _Group:
        held = self._group(group)
        if held.generator is None:
            raise BackendError(f"group {group} failed earlier and can only be destroyed")
        return held

    def _run[T](self, held: _Group, work: Callable[[], T]) -> T:
        """Do device work for a group and give the group up if it fails.

        `work` must reach the generator through `held`. Otherwise the traceback would keep
        the cache of a failed group alive.
        """
        try:
            return guard(work)
        except BackendError:
            held.generator = None
            raise

    def _wait(self, held: _Group) -> None:
        self._run(held, lambda: mx.synchronize(held.generator.stream))

    @staticmethod
    def _free_buffers() -> None:
        gc.collect()
        mx.clear_cache()


def _sampler(sampling: Sampling) -> Callable[[Any], Any]:
    # Upstream reads top_p 0 as "off", but the smallest nucleus is the best token alone.
    if sampling.temperature < 1e-4 or sampling.top_p <= 0:
        return greedy_sampler  # type: ignore[no-any-return, unused-ignore]
    sample = make_sampler(temp=sampling.temperature, top_p=sampling.top_p)
    # Half precision overflows when a low temperature scales the values up.
    return lambda logprobs: sample(logprobs.astype(mx.float32))
