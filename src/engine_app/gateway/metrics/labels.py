"""Label values and numbers that are safe to publish.

Every label value comes from a fixed set in this file. Anything else becomes OTHER, so
neither a client nor a broken worker can add a time series.
"""

import math
from collections.abc import Iterable
from enum import StrEnum

from engine_app.contracts.status import PoolStatus

OTHER = "other"
NONE = "none"

POOL_KINDS = ("unified", "device", "host", "cells")
POOLS_PER_KIND = 4
SENSORS = ("available_memory", "process_memory", "pressure", "worker_status")
"""The last one means that one of several workers did not answer."""
MAX_MODELS = 8
PRESSURE_SOURCES = ("native", "estimated")

_LARGEST = 2.0**63


def known(kind: type[StrEnum], value: object) -> str:
    """The value if `kind` has it, else OTHER."""
    return one_of((item.value for item in kind), value)


def optional(kind: type[StrEnum], value: object) -> str:
    """Like known, with NONE for a value that is simply absent."""
    return NONE if value is None else known(kind, value)


def one_of(allowed: Iterable[str], value: object) -> str:
    return next((item for item in allowed if item == value), OTHER)


def every(kind: type[StrEnum]) -> tuple[str, ...]:
    return (*(item.value for item in kind), OTHER)


def pool_labels(pools: Iterable[PoolStatus]) -> dict[str, str]:
    """Pool IDs are names chosen by a platform or backend, so the kind stands in for them.

    A second GPU becomes device_2. The order of the IDs decides the number.
    """
    labels: dict[str, str] = {}
    seen: dict[str, int] = {}
    for pool in sorted(pools, key=lambda p: p.id):
        if pool.id in labels:
            continue
        kind = one_of(POOL_KINDS, pool.kind)
        seen[kind] = count = seen.get(kind, 0) + 1
        if kind == OTHER or count > POOLS_PER_KIND:
            labels[pool.id] = OTHER
        else:
            labels[pool.id] = kind if count == 1 else f"{kind}_{count}"
    return labels


def model_labels(aliases: Iterable[str]) -> dict[str, str]:
    """Aliases are safe only from this list: the models of the service, fixed at startup.

    Never pass a name from a request. Clients already see the list in GET /v1/models.
    """
    return {alias: alias for alias in list(aliases)[:MAX_MODELS]}


def number(value: object) -> int | float | None:
    """A plain finite number, or None. Both outputs must stay parseable."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    if not -_LARGEST <= value <= _LARGEST or math.isnan(value):
        return None
    return value


def amount(value: object) -> float:
    """What a counter or a duration may grow by. Never negative."""
    return max(0.0, float(number(value) or 0))
