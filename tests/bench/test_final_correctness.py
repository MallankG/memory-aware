"""The comparison itself, on a tiny random model. The real one belongs to the final test."""

from pathlib import Path

import pytest

from bench.final import correctness
from bench.final.correctness import Difference, Reference, compare, first_difference
from bench.final.tests import Record, TestRun
from engine_app.contracts.requests import ModelRef

PROMPTS = ("one", "a longer second prompt", "three " * 100)


@pytest.fixture(scope="module")
def tiny(tmp_path_factory: pytest.TempPathFactory) -> ModelRef:
    pytest.importorskip("mlx_lm")
    from backends.mlx.conftest import write_model

    return write_model(tmp_path_factory.mktemp("mlx") / "tiny")


def test_replies_on_a_cpu_are_the_same_everywhere(tiny: ModelRef) -> None:
    assert compare(tiny, PROMPTS, 12) == []


def test_a_difference_is_placed_and_priced(tiny: ModelRef, monkeypatch: pytest.MonkeyPatch) -> None:
    original = Reference.reply

    def wrong(self: Reference, *arguments: object) -> list[int]:
        reply = original(self, *arguments)  # type: ignore[arg-type]
        return [*reply[:3], reply[3] ^ 1, *reply[4:]]

    monkeypatch.setattr(Reference, "reply", wrong)
    (found,) = compare(tiny, PROMPTS[:1], 12)
    assert (found.prompt, found.where, found.token) == (0, "with MLX-LM", 3)
    assert 0 < found.gap < float("inf")


def test_first_difference() -> None:
    assert first_difference([1, 2], [1, 2]) is None
    assert first_difference([1, 2], [3, 2]) == 0
    assert first_difference([1, 2], [1]) == 1


@pytest.mark.parametrize(
    ("gap", "problem", "quick", "status"),
    [
        (0.01, "", False, "passed"),
        (3.0, "", False, "failed"),
        (float("nan"), "", False, "failed"),
        (0.01, "1 tests failed.", False, "failed"),
        (0.01, "", True, "not_tested"),
    ],
)
def test_only_near_ties_are_explained(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    gap: float,
    problem: str,
    quick: bool,
    status: str,
) -> None:
    record = Record("t.py::test_a", "passed", 1.0, "", "", {})
    model = ModelRef("m", "mlx", tmp_path, "0")
    monkeypatch.setattr(correctness, "installed_model", lambda: model)
    monkeypatch.setattr(correctness, "in_child", lambda *_: [Difference(0, "in a group", 5, gap)])
    monkeypatch.setattr(correctness, "run_tests", lambda *_: TestRun((record,), problem))
    result = correctness.run(tmp_path, quick=quick)
    assert result.status == status and result.reason
    assert result.measurements["differences"]
    assert ("almost the same score" in result.reason) == bool(problem)
