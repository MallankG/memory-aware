"""Process-wide MLX state: errors, the wired-memory limit and the memory pool."""

import re
from collections.abc import Callable
from typing import Any

import mlx.core as mx
from mlx_lm import utils

from engine_app.contracts.errors import AllocationFailed, BackendError, DeviceLost
from engine_app.contracts.memory import UNIFIED, PoolId

_NO_MEMORY = re.compile(
    r"unable to allocate|attempting to allocate|failed to allocate"
    r"|insufficient memory|out ?of ?memory|bad_alloc",
    re.IGNORECASE,
)


def guard[T](work: Callable[[], T]) -> T:
    """Run device work and turn library errors into contract errors.

    MLX has no error types of its own, so memory errors are recognized by their text.
    """
    try:
        return work()
    except MemoryError:
        failure: BackendError = AllocationFailed("the device is out of memory")
    except RuntimeError as error:
        kind = AllocationFailed if _NO_MEMORY.search(str(error)) else DeviceLost
        failure = kind(str(error))
    # Raised outside the handler: the original traceback would keep device buffers alive.
    raise failure


def has_separate_gpu() -> bool:
    return bool(mx.cuda.is_available()) and mx.default_device() == mx.gpu


def pool_id() -> PoolId:
    return "gpu:0" if has_separate_gpu() else UNIFIED


class WiredLimit:
    """Sets the process limit once and puts the old value back once.

    Every BatchGenerator also sets the limit, and restores what it found when it closes.
    With several generators closed in any order that leaves a wrong value, so `adopt` takes
    the saved value away from each one.
    """

    def __init__(self) -> None:
        self._previous: int | None = utils.maybe_set_recommended_wired_limit()

    def adopt(self, generator: Any) -> None:
        if not hasattr(generator, "_old_wired_limit"):
            raise BackendError("this MLX-LM version handles the wired limit differently")
        generator._old_wired_limit = None

    def restore(self) -> None:
        if self._previous is not None:
            mx.set_wired_limit(self._previous)
            self._previous = None
