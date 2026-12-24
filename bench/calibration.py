"""Which sizes a trace needs, and how a report names the table it used.

The measuring itself is in `engine_app.engine.calibration`, because the service needs it too.
"""

import hashlib

from engine_app.contracts.backend import ModelInfo
from engine_app.contracts.requests import Limits
from engine_app.engine.calibration import Size
from engine_app.memory import CalibrationTable

from .trace import Trace


def sizes(trace: Trace, limits: Limits, info: ModelInfo, rows_per_group: int) -> list[Size]:
    """Every group size the trace can lead to, with the engine or with the control."""
    block = info.geometry.block_tokens
    longest = [r.prompt_tokens + r.max_output_tokens for r in trace.requests]
    # The policy prices this row before it admits other work beside the interactive reserve.
    longest.append(limits.reserve_prompt_tokens + limits.reserve_output_tokens)
    # Reservations use whole blocks, so nothing is lost by measuring whole blocks.
    rounded = [
        min(-(-p // block) * block, info.context_tokens)
        for p in longest
        if p <= info.context_tokens
    ]
    most = min(limits.max_active, rows_per_group)
    return [
        Size(positions, min(most, sum(p <= positions for p in rounded)))
        for positions in sorted(set(rounded))
    ]


def describe(table: CalibrationTable) -> dict[str, str]:
    """For the settings of a run, to prove that two targets used the same prices."""
    digest = hashlib.sha256(table.to_json()).hexdigest()
    return {"calibration": table.source, "calibration_digest": digest[:16]}
