"""The budget rule of PRD section 7, "Automatic budget". This is its only product copy."""

from collections.abc import Mapping, Sequence
from typing import Literal

from engine_app.contracts.memory import MIB, Bytes, PoolCapacity

from .errors import SettingsError

type BudgetSetting = Literal["auto"] | int | Mapping[str, int]
"""As the user writes it: automatic, whole MiB, or whole MiB per pool."""

MINIMUM_MIB = 1024
_MAX_PERCENT = {"unified": 75, "device": 95, "host": 75}


def allowed_mib(pool: PoolCapacity) -> tuple[int, int]:
    """Lowest and highest budget. The machine is too small if the second is lower."""
    return MINIMUM_MIB, pool.total * _MAX_PERCENT[pool.kind] // 100 // MIB


def automatic_mib(pool: PoolCapacity, beside_gpu: bool) -> int:
    if pool.kind == "device":
        return (pool.total * 80 // 100 - pool.used_by_others) // MIB
    # Host memory without a GPU holds the whole model, like unified memory.
    percent = 25 if pool.kind == "host" and beside_gpu else 50
    return pool.total * percent // 100 // MIB


def check_budget(setting: BudgetSetting, pools: Sequence[PoolCapacity]) -> dict[str, int] | None:
    """Turn the setting into Settings.budget_mib. Raises SettingsError if it is not allowed.

    One number on a machine with a GPU is the GPU budget. Pools without a value stay
    automatic.
    """
    if setting == "auto":
        chosen = None
    elif isinstance(setting, int):
        chosen = {_main_pool(pools).id: setting}
    else:
        assert not isinstance(setting, str)
        chosen = dict(setting)
    budget_bytes(chosen, pools)
    return chosen


def budget_bytes(budget_mib: Mapping[str, int] | None, pools: Sequence[PoolCapacity]) -> Bytes:
    """The budget of every pool, for the `load` message. Raises SettingsError."""
    given = budget_mib or {}
    usable = {pool.id: pool for pool in pools if pool.kind != "cells"}
    for name in given:
        if name not in usable:
            raise SettingsError(
                f"budget: there is no memory pool {name!r}. "
                f"This machine has: {', '.join(usable) or 'none'}."
            )
    beside_gpu = any(pool.kind == "device" for pool in usable.values())
    result = {}
    for pool in usable.values():
        low, high = allowed_mib(pool)
        if high < low:
            raise SettingsError(
                f"budget: pool {pool.id!r} is too small. The budget must be at least "
                f"{low:,} MiB, and only {high:,} MiB may be used."
            )
        size = given.get(pool.id)
        problem = "the value"
        if size is None:
            size, problem = automatic_mib(pool, beside_gpu), "the automatic value"
        if not low <= size <= high:
            raise SettingsError(
                f"budget: {problem} for pool {pool.id!r} is {size:,} MiB. "
                f"The allowed range is {low:,} to {high:,} MiB."
            )
        result[pool.id] = size * MIB
    return result


def _main_pool(pools: Sequence[PoolCapacity]) -> PoolCapacity:
    usable = [pool for pool in pools if pool.kind != "cells"]
    main = [pool for pool in usable if pool.kind == "device"] or usable
    if len(main) != 1:
        names = ", ".join(pool.id for pool in usable) or "none"
        raise SettingsError(f"budget: give one value per memory pool. This machine has: {names}.")
    return main[0]
