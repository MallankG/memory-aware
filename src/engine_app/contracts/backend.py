"""Interface to a model library."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Protocol

from .enums import FinishReason
from .memory import Bytes, CacheGeometry, Pool, PoolCapacity
from .requests import ChatMessage, ModelRef, RequestId, Sampling

type GroupId = int
"""Chosen by the policy, never reused while a worker lives."""


@dataclass(frozen=True, slots=True)
class Capabilities:
    max_rows_per_group: int
    max_groups: int
    dynamic_chunk: bool
    """chunk_tokens may change between steps of one group."""
    mixed_step: bool
    """One step may advance both prefill and decode rows."""


@dataclass(frozen=True, slots=True)
class ModelInfo:
    alias: str
    context_tokens: int
    geometry: CacheGeometry
    cells_pool: Pool | None = None
    """Set only for the cells layout. See CacheGeometry."""


@dataclass(frozen=True, slots=True)
class RowSpec:
    """One request as the backend sees it.

    The backend stops a row on `end_token_ids` or at `max_output_tokens`. Stop strings are
    text, so the engine handles them and then calls remove_rows.
    """

    request_id: RequestId
    prompt: tuple[int, ...] = field(repr=False)
    max_output_tokens: int
    sampling: Sampling = field(default_factory=Sampling)
    end_token_ids: frozenset[int] = frozenset()


@dataclass(frozen=True, slots=True)
class RowProgress:
    request_id: RequestId
    prompt_consumed: int = 0
    """Prompt tokens processed in this step."""
    tokens: tuple[int, ...] = ()
    """Tokens produced in this step. Includes the end token when finish is STOP."""
    finish: FinishReason | None = None


@dataclass(frozen=True, slots=True)
class StepResult:
    rows: tuple[RowProgress, ...] = ()
    """Exactly the rows that advanced. Finished rows are already removed from the group."""


@dataclass(frozen=True, slots=True)
class BackendMemory:
    active: Bytes
    pooled: Bytes
    """Free buffers the library keeps for reuse."""
    peak: Bytes
    """Highest `active` since the previous measure() call."""
    live_cache: Bytes


class IncrementalDetokenizer(Protocol):
    def add(self, token: int) -> str:
        """Return newly completed text, or "" while a character is unfinished."""
        ...

    def finish(self) -> str:
        """Return held text. An unfinished character is dropped or becomes U+FFFD."""
        ...


class Tokenizer(Protocol):
    @property
    def end_token_ids(self) -> frozenset[int]: ...

    def render(self, messages: Sequence[ChatMessage]) -> list[int]:
        """Apply the model's chat template, including the reply marker.

        Raise PromptRejected if the template refuses the messages.
        """
        ...

    def detokenizer(self) -> IncrementalDetokenizer: ...


class ModelBackend(Protocol):
    """Owned by one thread from load() to close(). Never makes scheduling choices.

    Row IDs are request IDs. An unknown group or row raises UnknownGroup or UnknownRow.
    """

    def device_pools(self) -> Sequence[PoolCapacity]:
        """Pools the platform cannot see, such as GPU memory. Callable before load().

        Empty when the device shares system memory.
        """
        ...

    def load(self, model: ModelRef, budgets: Bytes) -> ModelInfo: ...

    def tokenizer(self) -> Tokenizer:
        """Safe to use from another thread after load()."""
        ...

    def capabilities(self) -> Capabilities: ...

    def create_group(self, group: GroupId) -> None: ...

    def add_row(self, group: GroupId, row: RowSpec) -> None: ...

    def step(self, group: GroupId, chunk_tokens: int) -> StepResult:
        """Advance once. No row consumes more than chunk_tokens prompt tokens.

        An empty group returns an empty result.
        """
        ...

    def remove_rows(self, group: GroupId, rows: Sequence[RequestId]) -> None:
        """Remove unfinished rows. Nothing changes if any row is unknown."""
        ...

    def destroy_group(self, group: GroupId) -> None: ...

    def release_unused(self) -> None:
        """Return pooled buffers. Never touches live rows."""
        ...

    def synchronize(self) -> None:
        """Wait until all issued device work is finished."""
        ...

    def measure(self) -> BackendMemory: ...

    def close(self) -> None:
        """Release everything. Safe to call twice."""
        ...


@dataclass(frozen=True, slots=True)
class Availability:
    ok: bool
    reason: str = ""
    """Why it cannot run or, if it can, what limits it. Empty if all is well."""
    device: str = ""
    """The device a model would use, such as its name and total memory. The same at every start,
    because measured memory only counts for this device. Empty if other facts name it."""


@dataclass(frozen=True, slots=True)
class BackendPlugin:
    """Defined as PLUGIN in backends/<name>/plugin.py.

    plugin.py must import on every system. Import the model library inside `probe` and
    `create` only.
    """

    name: str
    probe: Callable[[], Availability]
    create: Callable[[], ModelBackend]
