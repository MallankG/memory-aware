"""The engine with the real policy, memory model, ledger and MLX, on a small `mixed` trace.

The full trace takes over a minute on a CPU, so this one has fewer and shorter requests. It
shows that the parts work together. The model is tiny and random, and time is simulated, so it
says nothing about speed.
"""

from collections.abc import Callable
from dataclasses import replace

import pytest

from bench.builtin import BUILTIN
from bench.runner import calibrate_here, replay
from bench.target import moments
from bench.targets import Spec, create
from bench.timing import VirtualClock
from bench.trace import Trace, resolve
from engine_app.contracts.memory import MIB, UNIFIED
from engine_app.contracts.requests import Limits, ModelRef

pytest.importorskip("mlx_lm", reason="MLX-LM is not installed")


def smaller(trace: Trace) -> Trace:
    """The review and the first 20 questions, at a quarter of their size."""
    return replace(
        trace,
        requests=tuple(
            replace(
                r, prompt_tokens=r.prompt_tokens // 4, max_output_tokens=r.max_output_tokens // 4
            )
            for r in trace.requests[:21]
        ),
    )


def test_mixed_trace_completes_with_measured_memory(make_model: Callable[..., ModelRef]) -> None:
    model = make_model(max_position_embeddings=4096)
    spec = Spec(
        "engine", "mlx", model.path, "tiny", budget_bytes=2048 * MIB, limits=Limits(max_active=4)
    )
    trace = smaller(BUILTIN["mixed"](0, 0.2))
    table = calibrate_here(spec, trace)
    assert {p.kind for p in table.points} == {
        "join",
        "prefill",
        "finish_prefill",
        "decode",
        "remove",
    }
    spec = replace(spec, calibration=table)
    fifo = replace(spec, target="fifo")
    trace = resolve(
        trace,
        "fifo",
        True,
        lambda part: moments(replay(create(fifo), part, VirtualClock(), "fifo", 0).requests),
    )
    results = [replay(create(s), trace, VirtualClock(), s.target, 0) for s in (fifo, spec)]
    for result in results:
        assert result.error == ""
        assert {r.outcome for r in result.requests} == {"finished"}
        assert all(r.output_tokens == r.max_output_tokens for r in result.requests)
        assert result.allocation_failures == 0
        assert max(s.peak[UNIFIED] for s in result.memory) <= 2048 * MIB
    control, engine = results
    assert engine.prompt_digest == control.prompt_digest
    assert engine.settings["calibration_digest"] == control.settings["calibration_digest"]
    # The review ran beside the questions, in a group of its own.
    assert not any(sample.padded for sample in engine.layout)
    review, *questions = engine.requests
    assert review.admitted_s is not None and review.ended_s is not None
    ends = [q.ended_s for q in questions if q.ended_s is not None]
    assert review.admitted_s < min(ends) < review.ended_s
