"""The pressure measurement on a simulated computer. Almost no real memory is used."""

import asyncio
import json
import multiprocessing
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import psutil
import pytest

from bench.final import pressure_marks
from bench.final.pressure_marks import (
    CYCLES,
    FLOOR,
    GIB,
    ROOM,
    SAMPLE_S,
    SWAP_GROWTH,
    ChildFiller,
    NotMeasured,
    Recording,
    Sample,
    floor_of,
    next_step,
    propose,
    record,
)
from engine_app.contracts.enums import PressureLevel
from engine_app.contracts.memory import MIB
from engine_app.contracts.platform import PressureEvent, PressureMarks
from engine_app.platforms.fake.platform import FakePlatform

SHIPPED = PressureMarks(15, 8, 20)
NORMAL, CONSTRAINED, CRITICAL = (
    PressureLevel.NORMAL,
    PressureLevel.CONSTRAINED,
    PressureLevel.CRITICAL,
)


class QuickClock:
    """Sleeping moves the time and returns at once."""

    def __init__(self) -> None:
        self.now = 0.0
        self.late = 0.0

    def monotonic(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.now += seconds + (self.late if seconds else 0)
        await asyncio.sleep(0)


@dataclass
class Computer:
    """TEST ONLY. Memory that only the filler takes, with a pressure signal at two levels."""

    total: int = 16 * GIB
    free: int = 9 * GIB
    warn: float = 0
    critical: float = 0
    filled: int = 0
    lowest: int = 1 << 60
    fillers: list["PretendFiller"] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.clock = QuickClock()
        self.platform: Any = Shown(self)

    @property
    def available(self) -> int:
        left = self.free - self.filled
        self.lowest = min(self.lowest, left)
        return left

    def filler(self) -> "PretendFiller":
        self.fillers.append(PretendFiller(self))
        return self.fillers[-1]


class Shown(FakePlatform):
    def __init__(self, computer: Computer) -> None:
        super().__init__(clock=computer.clock, total=computer.total)
        self._computer = computer

    def read_memory(self) -> Any:
        if self.available is not None:
            self.available = self._computer.available
        return super().read_memory()

    async def pressure_events(self) -> AsyncIterator[PressureEvent]:
        c = self._computer
        while True:
            percent = 100 * (c.free - c.filled) / c.total
            level = CRITICAL if percent < c.critical else NORMAL
            level = CONSTRAINED if c.critical <= percent < c.warn else level
            yield PressureEvent(c.clock.now, level)
            await c.clock.sleep(0)


class PretendFiller:
    def __init__(self, computer: Computer) -> None:
        self._computer = computer
        self.freed = False

    def add(self, size: int) -> None:
        self._computer.filled += size

    def free(self) -> None:
        self._computer.filled = 0
        self.freed = True


async def run(computer: Computer, **more: Any) -> Recording:
    options = {"swap_used": lambda: 0, **more}
    return await record(computer.platform, computer.clock, computer.filler, **options)


@pytest.mark.parametrize("total_gib", [4, 8, 16, 64, 512])
def test_a_step_never_reaches_the_floor(total_gib: int) -> None:
    total = total_gib * GIB
    floor = floor_of(total)
    assert floor >= FLOOR and floor * 100 >= total * 6 - 100
    available = total // 2
    while step := next_step(available, floor):
        assert step <= (available - floor) // 2 and step <= 256 * MIB
        available -= step
    assert floor < available <= floor + 32 * MIB
    assert next_step(floor, floor) == next_step(0, floor) == 0


async def test_a_quiet_computer_is_filled_to_the_floor_and_emptied() -> None:
    computer = Computer()
    recording = await run(computer)
    assert [c.stopped for c in recording.cycles] == ["the floor was reached"] * CYCLES
    assert all(c.returned_s is not None for c in recording.cycles)
    assert recording.floor < computer.lowest < recording.floor + 32 * MIB
    assert computer.filled == 0 and all(f.freed for f in computer.fillers)
    result = propose(recording, SHIPPED)
    assert result.marks == SHIPPED, "no warning is no reason for another mark"
    assert "never warned" in result.reasons[0]


async def test_marks_follow_the_levels_of_the_system() -> None:
    computer = Computer(warn=22.5, critical=12.0)
    recording = await run(computer)
    assert {c.stopped for c in recording.cycles} == {"the system reported critical pressure"}
    assert computer.lowest > recording.floor
    marks = propose(recording, SHIPPED).marks
    assert marks == PressureMarks(low=24, critical=13, recover=29)


async def test_filling_stops_when_the_computer_suffers() -> None:
    swap = Computer()
    used = lambda: SWAP_GROWTH + 1 if swap.filled else 0  # noqa: E731
    assert "to disk" in (await run(swap, swap_used=used)).cycles[0].stopped

    slow = Computer()
    slow.clock.late = 3.0
    assert "slow" in (await run(slow)).cycles[0].stopped

    class Refusing(PretendFiller):
        def add(self, size: int) -> None:
            raise OSError("the system refused more memory")

    full = Computer()
    recording = await record(full.platform, full.clock, lambda: Refusing(full), swap_used=lambda: 0)
    assert "refused" in recording.cycles[0].stopped


async def test_memory_taken_by_another_program_stops_it_within_one_sample() -> None:
    computer = Computer()

    def swap_used() -> int:
        if computer.filled > 2 * GIB:
            computer.free = computer.filled + FLOOR // 2
        return 0

    recording = await run(computer, swap_used=swap_used)
    filling = [s for s in recording.samples if s.cycle == 1 and s.phase == "fill"]
    below = [s for s in filling if s.available is not None and s.available < recording.floor]
    assert len(below) == 1 and recording.cycles[0].stopped == "the floor was reached"


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"free": FLOOR + ROOM - MIB}, "Close other programs"),
        ({"warn": 90.0}, "already under"),
        ({"lost": True}, "cannot be read"),
    ],
)
async def test_an_unfit_computer_is_not_filled(change: dict[str, Any], reason: str) -> None:
    lost = change.pop("lost", False)
    computer = Computer(**change)
    if lost:
        computer.platform.available = None
    with pytest.raises(NotMeasured, match=reason):
        await run(computer)
    assert not computer.fillers


async def test_a_crash_still_frees_the_memory() -> None:
    computer = Computer()

    def save(sample: Sample) -> None:
        if sample.filled:
            raise RuntimeError("disk full")

    with pytest.raises(RuntimeError):
        await run(computer, save=save)
    assert computer.filled == 0 and computer.fillers[0].freed


def test_a_low_starting_level_and_close_marks_are_explained() -> None:
    def sample(phase: Any, percent: float, level: PressureLevel) -> Sample:
        return Sample(0, 1, phase, 0, 1, percent, level, 0)

    samples = (
        sample("before", 18.0, NORMAL),
        sample("fill", 9.5, NORMAL),
        sample("fill", 9.0, CRITICAL),
    )
    result = propose(Recording("native", 1, 1, samples, ()), SHIPPED)
    assert result.marks == PressureMarks(low=13, critical=11, recover=18)
    result = propose(Recording("native", 1, 1, samples[:1], ()), SHIPPED)
    assert any("only 18%" in reason for reason in result.reasons)


def alive(pid: int) -> bool:
    return psutil.pid_exists(pid) and psutil.Process(pid).status() != psutil.STATUS_ZOMBIE


def test_the_real_child_holds_memory_and_gives_it_back() -> None:
    filler = ChildFiller()
    try:
        filler.add(0)
        child = psutil.Process(filler._process.pid)
        before = child.memory_info().rss
        filler.add(32 * MIB)
        assert child.memory_info().rss - before > 24 * MIB
    finally:
        filler.free()
    assert not alive(child.pid)


@pytest.mark.parametrize("closed", [True, False])
def test_the_child_ends_without_its_parent(monkeypatch: pytest.MonkeyPatch, closed: bool) -> None:
    """Called directly here: a closed or silent connection makes it return."""
    monkeypatch.setattr(pressure_marks, "SILENCE_S", 0.1)
    monkeypatch.setattr(pressure_marks, "Path", lambda name: Path("/nowhere"))
    ends: Any = multiprocessing.Pipe()
    ours, theirs = ends
    if closed:
        ours.close()
    pressure_marks.hold_memory(theirs)


def test_samples_and_proposal_are_written(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    computer = Computer(warn=22.5)
    create: Callable[[], Any] = computer.filler
    monkeypatch.setattr(pressure_marks, "ChildFiller", create)
    recording, _ = pressure_marks.measure(tmp_path / "raw", computer.platform, computer.clock)
    lines = (tmp_path / "raw" / "samples.jsonl").read_text().splitlines()
    assert len(lines) == len(recording.samples)
    assert json.loads(lines[1])["at_s"] == pytest.approx(2 * SAMPLE_S)
    written = json.loads((tmp_path / "raw" / "proposal.json").read_text())
    assert written["applied"] is False and written["proposed_marks"]["low"] == 24
