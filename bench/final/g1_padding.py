"""Gate G1, third part: one long and three short prompts. The engine must need less memory."""

from pathlib import Path

from .part import PartResult
from .speed import run_trace


def run(out: Path, *, quick: bool) -> PartResult:
    return run_trace(out, "g1_padding", quick=quick)
