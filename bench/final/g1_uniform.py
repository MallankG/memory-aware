"""Gate G1, second part: many equal short jobs. The engine must not cost speed."""

from pathlib import Path

from .part import PartResult
from .speed import run_trace


def run(out: Path, *, quick: bool) -> PartResult:
    return run_trace(out, "g1_uniform", quick=quick)
