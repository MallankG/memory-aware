"""What the owner sees while a test runs: lines, bars, and the same lines in a log file.

Everything is drawn by the process that waits, never by the one that is measured. Without a
terminal there are only the lines.
"""

import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Never

from tqdm import tqdm

LOG = "progress.log"
TICK_S = 1.0
NOTE_S = 600.0
"""A long step leaves a line in the log this often."""
_BAR = "  {desc}: {percentage:3.0f}%|{bar:24}| "
_STEPS = _BAR + "{n_fmt} of {total_fmt} {unit}, {elapsed} so far"
_TIME = _BAR + "{elapsed}, about {remaining} left"
_OPEN = "  {desc}: {elapsed}"
_log: list[Path] = []


def log_to(folder: Path) -> None:
    _log[:] = [folder / LOG]


def say(text: str) -> None:
    """One line on the screen and, with the time, in the log."""
    tqdm.write(text, file=sys.stdout)
    sys.stdout.flush()
    note(text)


def note(text: str) -> None:
    """Only in the log."""
    for file in _log:
        with file.open("a", encoding="utf-8") as log:
            log.write(f"{datetime.now().astimezone():%Y-%m-%d %H:%M:%S} {text.strip()}\n")


class Steps:
    """Counts pieces of work."""

    def __init__(self, bar: "tqdm[Never]") -> None:
        self._bar = bar
        self._noted = 0

    def changed(self, number: int) -> bool:
        """True once for every new number."""
        new, self._noted = number != self._noted, number
        return new

    def done(self, number: int, total: int | None = None) -> None:
        if total is not None:
            self._bar.total = total
        self._bar.n = number
        self._bar.refresh()

    def label(self, text: str) -> None:
        self._bar.set_description_str(text)


@contextmanager
def steps(label: str, total: int | None, unit: str, done: int = 0) -> Iterator[Steps]:
    bar: tqdm[Never] = tqdm(
        total=total, desc=label, unit=unit, initial=done, bar_format=_STEPS, leave=False,
        disable=None, dynamic_ncols=True,
    )  # fmt: skip
    with bar, _ticking(bar.refresh):
        yield Steps(bar)


@contextmanager
def clock(label: str, expected_s: float | None) -> Iterator[None]:
    """How long something has taken, and how long it should still take."""
    began = time.monotonic()
    bar = tqdm(
        total=expected_s, desc=label, bar_format=_TIME if expected_s else _OPEN, leave=False,
        disable=None, dynamic_ncols=True,
    )  # fmt: skip

    noted = 0

    def tick() -> None:
        nonlocal noted
        elapsed = time.monotonic() - began
        if elapsed >= (noted + 1) * NOTE_S:
            noted += 1
            note(f"{label}: {elapsed / 60:.0f} minutes so far")
        if expected_s and elapsed >= expected_s:
            bar.bar_format = _OPEN + " (longer than expected, still running)"
        else:
            bar.n = elapsed
        bar.refresh()

    with bar, _ticking(tick):
        yield


@contextmanager
def _ticking(tick: Callable[[], object]) -> Iterator[None]:
    end = threading.Event()

    def run() -> None:
        while not end.wait(TICK_S):
            tick()

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    try:
        yield
    finally:
        end.set()
        thread.join()
