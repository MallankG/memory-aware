"""Two hours of the mixed work of g4_endurance, to find a leak without waiting for a night."""

from pathlib import Path

from .g4_endurance import QUICK_S, SHORT_S, last
from .part import PartResult

NAME = "g4_short_run"


def run(out: Path, *, quick: bool) -> PartResult:
    return last(out, NAME, QUICK_S if quick else SHORT_S, quick=quick)
