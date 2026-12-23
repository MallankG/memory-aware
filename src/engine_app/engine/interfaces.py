"""What the engine needs from `memory` beyond the shared contracts.

The contracts define how layouts are priced, but not how reservations are kept or how a low
estimate is corrected. These interfaces follow the shape of `ReservationLedger` and
`LayoutMemoryModel` in WP-03, so both can be passed in without an adapter.
"""

from collections.abc import Callable, Mapping
from typing import Any, Protocol

from engine_app.contracts.backend import BackendMemory, GroupId, ModelInfo
from engine_app.contracts.memory import (
    Bytes,
    MemoryModel,
    Operation,
    PoolFacts,
    PoolId,
    RowShape,
)
from engine_app.contracts.requests import RequestId

type Handle = Any
"""One reserved row, as returned by Ledger.reserve. The engine only hands it back."""


class Ledger(Protocol):
    """Reserved cache. Rows are charged as whole groups, because padding is shared."""

    def reserve(self, group_id: GroupId, request_id: RequestId, shape: RowShape) -> Handle:
        """Charge a row before any device work for it."""
        ...

    def begin_release(self, row: Handle) -> bool:
        """The request ended. It stays charged until its memory is really free."""
        ...

    def finish_release(self, row: Handle) -> bool:
        """The device has cleaned up. False if the row was already released."""
        ...

    def reserved(self) -> Bytes:
        """Everything charged now. Zero or absent for a pool that holds nothing."""
        ...


class Observed(Protocol):
    @property
    def model(self) -> "LearningModel": ...


class LearningModel(MemoryModel, Protocol):
    """A pure memory model that can return a corrected copy of itself."""

    def observe(
        self,
        op: Operation,
        facts: Mapping[PoolId, PoolFacts],
        reserved: Bytes,
        before: BackendMemory,
        after: BackendMemory,
    ) -> Observed:
        """Compare one operation with its price. May raise UncalibratedShape.

        `before` and `after` are the measurements directly around the operation.
        """
        ...


type MemoryFactory = Callable[[ModelInfo], tuple[LearningModel, Ledger]]
"""Called once, after the model is loaded and its cache geometry is known."""
