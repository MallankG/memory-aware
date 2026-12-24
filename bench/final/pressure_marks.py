"""Watches how this system reports pressure while memory fills up, and proposes pressure marks.

The marks in the platforms are starting values from the PRD. This part measures and proposes. It
never changes them, because one computer on one day is not a reason to change them for everybody.

How the computer stays safe:

- A child process holds the memory. Ending it gives everything back, whatever state it is in. It
  also ends by itself if this process dies or is silent for a few seconds, and Linux is told to
  end it before any other program.
- Memory fills in small steps with a pause after each. A step takes at most half of the room that
  is left above the floor, so no single step can reach the floor.
- Filling stops at the floor, at critical pressure, when the system starts to move much memory to
  disk, when a short pause takes far too long, and after a time limit.
"""

import asyncio
import json
import mmap
import multiprocessing
import os
import sys
from collections.abc import AsyncGenerator, Callable, Mapping
from contextlib import suppress
from dataclasses import asdict, dataclass, field
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Literal, Protocol, cast

import psutil

from engine_app.contracts.enums import PressureLevel
from engine_app.contracts.memory import MIB
from engine_app.contracts.platform import Clock, Platform, PressureEvent, PressureMarks

GIB = 1024 * MIB
FLOOR = 1 * GIB
FLOOR_PERCENT = 6
"""Never less available memory than the larger of these two. Below the critical mark of 8%, so
both marks are crossed on a computer with 16 GB or more."""
ROOM = 1 * GIB
"""At least this much above the floor, or nothing is started."""
LARGEST_STEP = 256 * MIB
SMALLEST_STEP = 16 * MIB
SETTLE_S = 1.2
"""After each step. Every system reports pressure at least twice in this time."""
SAMPLE_S = 0.2
STALL_S = 2.0
"""If a pause of SAMPLE_S takes this much longer, the computer is no longer responsive."""
SWAP_GROWTH = 512 * MIB
FILL_LIMIT_S = 300.0
RETURN_LIMIT_S = 30.0
CYCLES = 2
"""The more careful of the two results counts."""
ANSWER_S = 20.0
SILENCE_S = 20.0
MARGIN = 2
"""Percent between the level where the system reacted and the proposed mark."""

type Phase = Literal["before", "fill", "return"]


@dataclass(frozen=True, slots=True)
class Sample:
    at_s: float
    cycle: int
    phase: Phase
    filled: int
    available: int | None
    percent: float | None
    level: PressureLevel | None
    """The last level the system reported. None if it reports none."""
    swap_used: int
    details: Mapping[str, int] = field(default_factory=dict)
    """What only this kind of system has, such as stall counters or free commit."""


@dataclass(frozen=True, slots=True)
class Cycle:
    stopped: str
    """Why filling ended."""
    returned_s: float | None
    """Seconds until 95% of the memory was available again and the level was normal."""


@dataclass(frozen=True, slots=True)
class Recording:
    source: str
    total: int
    floor: int
    samples: tuple[Sample, ...]
    cycles: tuple[Cycle, ...]


@dataclass(frozen=True, slots=True)
class Proposal:
    marks: PressureMarks
    shipped: PressureMarks
    reasons: tuple[str, ...]


class NotMeasured(Exception):
    """Nothing was filled. The message says why."""


# Holding memory


class Filler(Protocol):
    def add(self, size: int) -> None:
        """Take more memory. With 0, only say that this process is still there."""
        ...

    def free(self) -> None: ...


class ChildFiller:
    def __init__(self) -> None:
        context = multiprocessing.get_context("spawn")
        self._connection, other = context.Pipe()
        self._process = context.Process(target=hold_memory, args=(other,), daemon=True)
        self._process.start()
        other.close()  # Otherwise the end of the child would not end the pipe.

    def add(self, size: int) -> None:
        """Raises OSError if the child is gone or does not answer in time."""
        self._connection.send(size)
        if not self._connection.poll(ANSWER_S):
            raise TimeoutError("the process that holds memory does not answer")
        if not self._connection.recv():
            raise OSError("the system refused more memory")

    def free(self) -> None:
        self._process.kill()
        self._process.join()
        self._connection.close()


def hold_memory(connection: Connection) -> None:
    """The child. It ends when the other side is closed or silent."""
    if sys.platform == "linux":
        # If memory ever runs out, the kernel ends this process first.
        with suppress(OSError):
            Path("/proc/self/oom_score_adj").write_text("1000")
    held = []
    with suppress(EOFError, OSError, KeyboardInterrupt):
        while connection.poll(SILENCE_S):
            size: int = connection.recv()
            try:
                if size:
                    held.append(_filled(size))
            except (MemoryError, OSError):
                connection.send(False)
                return
            connection.send(True)


def _filled(size: int) -> mmap.mmap:
    """Random bytes, because macOS and Windows would compress anything regular."""
    block = mmap.mmap(-1, size)
    while (left := size - block.tell()) > 0:
        block.write(os.urandom(min(left, MIB)))
    return block


# Measuring


def floor_of(total: int) -> int:
    return max(FLOOR, total * FLOOR_PERCENT // 100)


def next_step(available: int, floor: int) -> int:
    """At most half of what is left above the floor. 0 once the floor is close."""
    step = min(LARGEST_STEP, (available - floor) // 2)
    return step // MIB * MIB if step >= SMALLEST_STEP else 0


class _Signal:
    """Keeps the last level that the platform reported."""

    def __init__(self, platform: Platform) -> None:
        self._events = cast(AsyncGenerator[PressureEvent], platform.pressure_events())
        self.level: PressureLevel | None = None

    async def watch(self) -> None:
        try:
            async for event in self._events:
                self.level = event.level
        finally:
            self.level = None
            await self._events.aclose()


async def record(
    platform: Platform,
    clock: Clock,
    create_filler: Callable[[], Filler],
    details: Callable[[], Mapping[str, int]] = dict,
    swap_used: Callable[[], int] = lambda: psutil.swap_memory().used,
    save: Callable[[Sample], None] = lambda sample: None,
) -> Recording:
    """Fill and free the memory CYCLES times. Raises NotMeasured if that would be unsafe."""
    (pool,) = platform.pools()
    floor, begun = floor_of(pool.total), clock.monotonic()
    signal, samples = _Signal(platform), list[Sample]()
    watcher = asyncio.create_task(signal.watch())

    def sample(cycle: int, phase: Phase, filled: int) -> Sample:
        available = platform.read_memory().available.get(pool.id)
        percent = None if available is None else round(100 * available / pool.total, 1)
        now = round(clock.monotonic() - begun, 2)
        level, swap = signal.level, swap_used()
        taken = Sample(now, cycle, phase, filled, available, percent, level, swap, details())
        samples.append(taken)
        save(taken)
        return taken

    async def watch(
        cycle: int, phase: Phase, filled: int, seconds: float, problem: Callable[[Sample], str]
    ) -> str:
        """Take samples for a while. Returns the first problem at once."""
        end = clock.monotonic() + seconds
        while clock.monotonic() < end:
            before = clock.monotonic()
            await clock.sleep(SAMPLE_S)
            if found := problem(sample(cycle, phase, filled)):
                return found
            if clock.monotonic() - before > SAMPLE_S + STALL_S:
                return "the computer became slow"
        return ""

    async def one_cycle(cycle: int) -> Cycle:
        await watch(cycle, "before", 0, 2 * SETTLE_S, lambda s: "")
        first = samples[-1]
        if first.available is None:
            raise NotMeasured("Available memory cannot be read.")
        if first.level not in (None, PressureLevel.NORMAL):
            raise NotMeasured("The computer was already under memory pressure.")
        if first.available < floor + ROOM:
            raise NotMeasured(
                f"Only {first.available // MIB:,} MiB are available. This needs "
                f"{(floor + ROOM) // MIB:,} MiB. Close other programs."
            )

        def problem(s: Sample) -> str:
            if s.available is None:
                return "available memory could not be read"
            if s.available < floor:
                return "the floor was reached"
            if s.level is PressureLevel.CRITICAL:
                return "the system reported critical pressure"
            if s.swap_used - first.swap_used > SWAP_GROWTH:
                return "the system moved much memory to disk"
            if s.at_s - first.at_s > FILL_LIMIT_S:
                return "the time limit was reached"
            return ""

        stopped, filled, available = "", 0, first.available
        # Starting a process can take seconds, which must not hold up the pressure signal.
        filler = await asyncio.to_thread(create_filler)
        try:
            while not stopped:
                step = next_step(available, floor)
                if step == 0:
                    stopped = "the floor was reached"
                    break
                try:
                    await asyncio.to_thread(filler.add, step)
                except OSError as error:
                    stopped = str(error) or type(error).__name__
                    break
                filled += step
                stopped = await watch(cycle, "fill", filled, SETTLE_S, problem)
                available = samples[-1].available or 0
        finally:
            filler.free()
        freed = clock.monotonic()

        def returned(s: Sample) -> str:
            enough = (s.available or 0) >= first.available * 95 // 100  # type: ignore[operator]
            return "yes" if enough and s.level in (None, PressureLevel.NORMAL) else ""

        back = await watch(cycle, "return", 0, RETURN_LIMIT_S, returned)
        return Cycle(stopped, round(clock.monotonic() - freed, 1) if back == "yes" else None)

    try:
        cycles = tuple([await one_cycle(number) for number in range(1, CYCLES + 1)])
    finally:
        watcher.cancel()
        await asyncio.gather(watcher, return_exceptions=True)
    return Recording(platform.pressure_source, pool.total, floor, tuple(samples), cycles)


# Proposing


def propose(recording: Recording, shipped: PressureMarks) -> Proposal:
    """Marks from the data. A mark stays as it is where the data says nothing about it."""
    filling = [s for s in recording.samples if s.phase == "fill" and s.percent is not None]
    lowest = min((s.percent for s in filling if s.percent is not None), default=None)

    def reacted(*levels: PressureLevel) -> float | None:
        """The most available memory at which the system reported one of these."""
        return max((s.percent for s in filling if s.level in levels and s.percent), default=None)

    reasons = []
    low, critical = shipped.low, shipped.critical
    at = reacted(PressureLevel.CRITICAL)
    if at is not None:
        critical = min(50, -int(-at // 1) + MARGIN)
        reasons.append(f"The system reported critical pressure with {at:g}% available.")
    at = reacted(PressureLevel.CONSTRAINED, PressureLevel.CRITICAL)
    if at is not None:
        low = min(60, -int(-at // 1) + MARGIN)
        reasons.append(f"The system first warned with {at:g}% available.")
    elif recording.source != "native":
        reasons.append("The system gives no pressure signal, so nothing supports other marks.")
    elif lowest is not None:
        reasons.append(
            f"The system never warned down to {lowest:g}% available, so nothing here supports "
            "other marks."
        )
    if low <= critical:
        low = critical + MARGIN
        reasons.append("The low mark was raised to stay above the critical mark.")
    recover = low + shipped.recover - shipped.low
    before = [s.percent for s in recording.samples if s.phase == "before" and s.percent]
    if before and min(before) < recover:
        reasons.append(
            f"This computer had only {min(before):g}% available before the measurement. Below "
            f"{recover}%, the service would recover only through single trial requests."
        )
    return Proposal(PressureMarks(low, critical, recover), shipped, tuple(reasons))


def summary(recording: Recording, proposal: Proposal) -> dict[str, object]:
    percents = [s.percent for s in recording.samples if s.percent is not None]
    return {
        "pressure_source": recording.source,
        "pool_bytes": recording.total,
        "floor_bytes": recording.floor,
        "lowest_available_percent": min(percents, default=None),
        "levels_seen": sorted({s.level.value for s in recording.samples if s.level}),
        "cycles": [asdict(cycle) for cycle in recording.cycles],
        "shipped_marks": asdict(proposal.shipped),
        "proposed_marks": asdict(proposal.marks),
        "reasons": list(proposal.reasons),
        "applied": False,
    }


def system_details() -> Callable[[], Mapping[str, int]]:
    """Readings that explain the level, for this kind of system."""
    if sys.platform == "linux":
        from engine_app.platforms.linux.files import KernelFiles
        from engine_app.platforms.linux.pressure import find_source, parse_stalls

        files = KernelFiles()
        source = find_source(files)

        def stalls() -> Mapping[str, int]:
            found = parse_stalls(files.text(source)) if source else None
            return {"some_us": found.some, "full_us": found.full} if found else {}

        return stalls
    if sys.platform == "win32":
        from engine_app.platforms.windows.system import WindowsSystem

        system = WindowsSystem()

        def commit() -> Mapping[str, int]:
            status = system.memory_status()
            return asdict(status) if status else {}

        return commit
    return dict


def measure(folder: Path, platform: Platform, clock: Clock) -> tuple[Recording, Proposal]:
    """The real measurement. Every sample is on disk before the next step."""
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "samples.jsonl").open("w", encoding="utf-8") as file:

        def save(sample: Sample) -> None:
            file.write(json.dumps(asdict(sample)) + "\n")
            file.flush()

        recording = asyncio.run(record(platform, clock, ChildFiller, system_details(), save=save))
    proposal = propose(recording, platform.pressure_marks())
    text = json.dumps(summary(recording, proposal), indent=1)
    (folder / "proposal.json").write_text(text + "\n", encoding="utf-8")
    return recording, proposal
