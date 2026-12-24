"""The benchmark with cells, on the tiny model. Time is simulated, so nothing is about speed."""

from dataclasses import replace
from typing import Any

import pytest

from bench.builtin import BUILTIN
from bench.runner import calibrate_here, model_revision, replay
from bench.targets import Spec, create
from bench.timing import VirtualClock
from engine_app.contracts.memory import MIB
from engine_app.contracts.requests import Limits, ModelRef


@pytest.mark.parametrize("target", ["fifo", "engine"])
def test_a_trace_runs_with_measured_prices(library: Any, tiny_model: ModelRef, target: str) -> None:
    trace = BUILTIN["uniform"](0, 0.2)
    trace = replace(
        trace,
        requests=tuple(
            replace(r, prompt_tokens=r.prompt_tokens // 4, max_output_tokens=8)
            for r in trace.requests[:6]
        ),
    )
    limits = Limits(max_active=2, reserve_prompt_tokens=256, reserve_output_tokens=64)
    revision = model_revision(tiny_model.path)
    assert revision == model_revision(tiny_model.path.parent) and revision.startswith("files-")
    spec = Spec(target, "llamacpp", tiny_model.path, "tiny", revision, 4096 * MIB, limits)
    spec = replace(spec, calibration=calibrate_here(spec, trace))
    assert spec.calibration is not None and len({p.positions for p in spec.calibration.points}) < 5
    result = replay(create(spec), trace, VirtualClock(), target, 0)
    assert result.error == "" and result.allocation_failures == 0
    assert {r.outcome for r in result.requests} == {"finished"}
    assert not any(sample.padded for sample in result.layout), "cells never pad"
