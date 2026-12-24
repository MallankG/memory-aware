"""Checks that need a real model or an NVIDIA GPU. The final test runs them.

    ENGINE_TEST_LLAMACPP_DEVICE=gpu ENGINE_TEST_LLAMACPP_MODEL=/path/to/model.gguf \
        uv run --no-sync pytest tests/backends/llamacpp

Values that explain a result are recorded with `record_property`.
"""

import os
from collections.abc import Callable, Iterator, Sequence
from itertools import takewhile
from pathlib import Path
from typing import Any

import pytest

from engine_app.contracts.backend import RowSpec
from engine_app.contracts.memory import MIB
from engine_app.contracts.requests import ChatMessage, ModelRef

type RecordProperty = Callable[[str, object], None]

REAL_MODEL = os.environ.get("ENGINE_TEST_LLAMACPP_MODEL")
DRIVER_SHARE = 1024 * MIB
"""More than this beside the library's own buffers would mean that something is not counted."""
REPLY = 32
PROMPTS = (
    "What is 17 times 23? Answer with the number only.",
    "Write a Python function that returns the n-th Fibonacci number.",
    "Explain in two sentences what a hash table is.",
    "Name the capital cities of France, Japan and Kenya.",
    "Translate to German: The weather is nice today.",
    "Write a SQL query that counts orders per customer.",
)

pytestmark = pytest.mark.skipif(
    not REAL_MODEL, reason="set ENGINE_TEST_LLAMACPP_MODEL to a GGUF file"
)


@pytest.fixture
def backend(library: Any) -> Iterator[Any]:
    from engine_app.backends.llamacpp.backend import LlamaCppBackend

    backend = LlamaCppBackend()
    budgets = {p.id: p.total * 80 // 100 - p.used_by_others for p in backend.device_pools()}
    model = ModelRef("real", "llamacpp", Path(REAL_MODEL or ""), "local")
    backend.load(model, budgets or {"unified": 6144 * MIB})
    yield backend
    backend.close()


def rows(backend: Any) -> list[RowSpec]:
    tokenizer = backend.tokenizer()
    prompts = [tuple(tokenizer.render([ChatMessage("user", text)])) for text in PROMPTS]
    return [RowSpec(str(i), prompt, REPLY) for i, prompt in enumerate(prompts)]


def replies(
    backend: Any, waiting: Sequence[RowSpec], after_step: Callable[[], None] = lambda: None
) -> dict[str, list[int]]:
    """Greedy replies of rows that join one group, one more at every step."""
    left, written = list(waiting), {row.request_id: list[int]() for row in waiting}
    active = set[str]()
    backend.create_group(1)
    while left or active:
        if left:
            row = left.pop(0)
            backend.add_row(1, row)
            active.add(row.request_id)
        for progress in backend.step(1, 256).rows:
            written[progress.request_id] += progress.tokens
            if progress.finish is not None:
                active.remove(progress.request_id)
        after_step()
    backend.destroy_group(1)
    return written


def test_grouped_and_separate_replies(backend: Any, record_property: RecordProperty) -> None:
    """Rounding may change a reply where two tokens score almost the same, see ADR 0016.

    Mixed-up rows would look different: nearly every reply would be wrong from its start.
    """
    specs = rows(backend)
    alone = {key: text for row in specs for key, text in replies(backend, [row]).items()}
    together = replies(backend, specs)
    same = {
        key: len(list(takewhile(lambda p: p[0] == p[1], zip(text, together[key], strict=True))))
        for key, text in alone.items()
    }
    different = [key for key, count in same.items() if count < REPLY]
    record_property("replies", len(specs))
    record_property("different_replies", len(different))
    record_property("same_tokens_before_a_difference", [same[key] for key in different])
    assert len(different) <= len(specs) // 2, same


@pytest.mark.cuda
def test_nvml_agrees_with_the_buffers_of_the_library(
    backend: Any, record_property: RecordProperty
) -> None:
    from engine_app.backends.llamacpp.gpu import NvmlReader

    buffers = backend._loaded.device_bytes
    reading = NvmlReader(backend._device.pci_id)()
    record_property("buffer_bytes", buffers)
    record_property("nvml_process_bytes", reading.own)
    record_property("nvml_used_bytes", reading.used)
    assert reading.used >= buffers
    if reading.own is not None:
        assert buffers <= reading.own <= buffers + DRIVER_SHARE
    # Without a size per process, as on most Windows computers, this is the fallback.
    measured = backend.measure().active["gpu:0"]
    record_property("measured_bytes", measured)
    assert buffers <= measured <= buffers + DRIVER_SHARE


@pytest.mark.cuda
def test_no_step_raises_gpu_memory(backend: Any, record_property: RecordProperty) -> None:
    """The price of a cell holds only if all working buffers exist after loading."""
    specs = rows(backend)
    replies(backend, specs[:1])  # The driver may still allocate in the first step.
    before = backend.measure().active["gpu:0"]
    highest = before

    def after_step() -> None:
        nonlocal highest
        highest = max(highest, backend.measure().active["gpu:0"])

    replies(backend, specs, after_step)
    record_property("before_bytes", before)
    record_property("highest_bytes", highest)
    assert highest <= before + 16 * MIB
