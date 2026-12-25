"""Whether the engine's model code writes what the model says.

1. The shared backend tests on the real model, on the GPU.
2. Fixed prompts, greedy replies: alone, in one group, and with unmodified MLX-LM.

On a GPU the group size can change the last digits of a score, so two replies may part where two
tokens score almost the same. Such a difference counts as explained. MLX-LM itself gives the
scores. Any other difference fails.
"""

import importlib
import itertools
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from engine_app import discovery
from engine_app.contracts.backend import ModelBackend, RowSpec
from engine_app.contracts.requests import ChatMessage, ModelRef

from ..runner import in_child
from .part import PartResult
from .progress import clock, say
from .real import installed_model
from .tests import run_tests

NAME = "correctness"
CHUNK = 256
REPLY = 64
NEAR_TIE = 0.25
"""Largest difference of two log-probabilities that explains a difference. A proposal."""
_CODE = "def add(a, b):\n    return a + b\n\n"
PROMPTS = (
    "What is 17 times 23? Answer with the number only.",
    "Write a Python function that returns the n-th Fibonacci number.",
    "Explain in two sentences what `git rebase` does.",
    "Name the capital cities of France, Japan and Kenya.",
    "Translate to German: The weather is nice today.",
    f"Review this code and list any problems.\n\n{_CODE * 20}",
    f"Which function appears most often here?\n\n{_CODE * 80}",
    "Write a SQL query that counts orders per customer.",
)


@dataclass(frozen=True, slots=True)
class Difference:
    prompt: int
    where: str
    token: int
    """How many tokens are the same before the first difference."""
    gap: float
    """How far apart the two tokens score in unmodified MLX-LM."""


def run(out: Path, *, quick: bool) -> PartResult:
    folder, model = out / NAME, installed_model()
    prompts = PROMPTS[:2] if quick else PROMPTS
    say("  comparing replies with unmodified MLX-LM")
    with clock("comparing", None):
        differences = in_child(compare, model, prompts, REPLY)
    measurements: dict[str, object] = {
        "prompts": len(prompts),
        "tokens_per_reply": REPLY,
        "near_tie_limit": f"{NEAR_TIE}, a proposal without a measurement behind it",
        "differences": [
            f"prompt {d.prompt}, {d.where}: after {d.token} tokens, scores {d.gap:.4f} apart"
            for d in differences
        ],
    }
    unexplained = [d for d in differences if not d.gap <= NEAR_TIE]
    if quick:
        reason = f"Quick run: {len(prompts)} prompts, {len(unexplained)} unexplained differences."
        return PartResult(NAME, "not_tested", reason, measurements)
    say("  the backend tests on the real model")
    device = {"ENGINE_TEST_MLX_DEVICE": "gpu", "ENGINE_TEST_MLX_MODEL": str(model.path)}
    tests = run_tests(folder, ["tests/backends/mlx"], device)
    measurements |= tests.measurements()
    if unexplained or tests.problem:
        text = f"{len(unexplained)} replies differ without an explanation. " if unexplained else ""
        if tests.problem:
            text += (
                f"{tests.problem} Some tests demand the same text in a group and alone. If only "
                "those failed, two tokens with almost the same score may be the cause. Look at "
                f"`differences` in this report and at {NAME}/pytest.log."
            )
        return PartResult(NAME, "failed", text.strip(), measurements)
    reason = (
        "Replies alone, in a group and from unmodified MLX-LM are the same, or differ only where "
        "two tokens score almost the same. The backend tests passed."
    )
    return PartResult(NAME, "passed", reason, measurements)


def compare(model: ModelRef, prompts: Sequence[str], reply: int) -> list[Difference]:
    """Loads the model twice, one after the other. Call it in a process of its own."""
    backend = discovery.backends()[model.backend].create()
    try:
        backend.load(model, {})
        tokenizer = backend.tokenizer()
        tokens = [tuple(tokenizer.render([ChatMessage("user", text)])) for text in prompts]
        ends = tokenizer.end_token_ids
        rows = [RowSpec(str(i), t, reply, end_token_ids=ends) for i, t in enumerate(tokens)]
        alone: dict[str, list[int]] = {}
        for group, row in enumerate(rows):
            alone |= replies(backend, group, [row])
        together = replies(backend, len(rows), rows)
    finally:
        backend.close()
    reference = Reference(model.path)
    found = []
    for number, prompt in enumerate(tokens):
        single = alone[str(number)]
        others = {
            "in a group": together[str(number)],
            "with MLX-LM": reference.reply(prompt, reply, ends),
        }
        for where, other in others.items():
            same = first_difference(single, other)
            if same is not None:
                gap = reference.gap(prompt, single, other, same)
                found.append(Difference(number, where, same, gap))
    return found


def replies(backend: ModelBackend, group: int, rows: Sequence[RowSpec]) -> dict[str, list[int]]:
    """Greedy replies of rows that join one group, one more at every step."""
    backend.create_group(group)
    written: dict[str, list[int]] = {row.request_id: [] for row in rows}
    waiting, active = list(rows), set[str]()
    while waiting or active:
        if waiting:
            backend.add_row(group, row := waiting.pop(0))
            active.add(row.request_id)
        for progress in backend.step(group, CHUNK).rows:
            written[progress.request_id] += progress.tokens
            if progress.finish is not None:
                active.remove(progress.request_id)
    backend.destroy_group(group)
    backend.release_unused()
    return written


def first_difference(a: Sequence[int], b: Sequence[int]) -> int | None:
    """How many tokens are the same at the start, or None if everything is."""
    if list(a) == list(b):
        return None
    pairs = itertools.takewhile(lambda pair: pair[0] == pair[1], zip(a, b, strict=False))
    return len(list(pairs))


class Reference:
    """Unmodified MLX-LM, one request at a time."""

    def __init__(self, path: Path) -> None:
        self._mx: Any = importlib.import_module("mlx.core")
        self._steps: Callable[..., Any] = importlib.import_module("mlx_lm.generate").generate_step
        utils: Any = importlib.import_module("mlx_lm.utils")
        self._model, _ = utils.load(str(path))

    def reply(self, prompt: Sequence[int], limit: int, ends: frozenset[int]) -> list[int]:
        written: list[int] = []
        for token, _ in self._steps(self._mx.array(prompt), self._model, max_tokens=limit):
            written.append(int(token))
            if written[-1] in ends:
                break
        return written

    def gap(self, prompt: Sequence[int], a: Sequence[int], b: Sequence[int], at: int) -> float:
        """How far apart the tokens at the first difference score. Endless if one is missing."""
        if at >= min(len(a), len(b)):
            return float("inf")
        scores = self._model(self._mx.array([[*prompt, *a[:at]]]))[0, -1].astype(self._mx.float32)
        # The normalization of log-probabilities cancels out in a difference.
        return abs(float(scores[a[at]]) - float(scores[b[at]]))
