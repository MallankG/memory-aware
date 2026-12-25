"""Gate G1, first part: one long review while 100 short questions arrive. By far the longest."""

from pathlib import Path

from .part import PartResult
from .speed import run_trace


def run(out: Path, *, quick: bool) -> PartResult:
    return run_trace(out, "g1_mixed", quick=quick)
