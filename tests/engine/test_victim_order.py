"""The wait before the first victim. One test for every rule of docs/adr/0026."""

import json
import math
import re
from collections.abc import Callable
from dataclasses import dataclass, replace

import pytest
from engine.harness import Harness
from engine.real import RealHarness

import engine_app.policy
from engine_app.contracts.enums import PressureLevel, ReasonCode, ServiceClass, WorkerState
from engine_app.contracts.errors import ErrorCode
from engine_app.contracts.memory import MIB, UNIFIED
from engine_app.contracts.messages import ApplyBudget, Failed, Reply
from engine_app.contracts.platform import MemoryReading, PressureMarks
from engine_app.contracts.policy import PressureInput, PressureState

CRITICAL, NORMAL = PressureLevel.CRITICAL, PressureLevel.NORMAL
LINE = re.compile(r"victim wait (started|ended) (\{.*\})")


@dataclass
class Waiting(RealHarness):
    """Three running requests in one worker, with the real pressure rules."""

    victim_order: int = 4

    def percent(self, share: float) -> None:
        self.platform.available = math.ceil(self.platform.total * share / 100)

    def lost(self) -> list[str]:
        """Requests that pressure canceled."""
        ends = {name: self.end(name) for name in ("i", "n", "b") if self.ended(name)}
        return [
            name
            for name, end in ends.items()
            if isinstance(end, Failed) and end.reason is ReasonCode.CANCELED_PRESSURE
        ]

    async def look(self, seconds: float) -> list[str]:
        """Let time pass in small steps, as the loop would, and say who was canceled."""
        end = self.clock.monotonic() + seconds
        while self.clock.monotonic() < end - 1e-9:
            wait = self.engine.tick()
            await self.pass_time(min(wait or 0.05, end - self.clock.monotonic()))
        self.engine.tick()
        return self.lost()


async def running(order: int = 4) -> Waiting:
    h = Waiting(victim_order=order)
    h.submit("i", output=2000, service=ServiceClass.INTERACTIVE)
    h.submit("n", output=2000, service=ServiceClass.NORMAL)
    h.submit("b", output=2000, service=ServiceClass.BACKGROUND)
    await h.ticks(12)
    assert set(h.states().values()) == {"decode"}
    h.engine._watch.release_unused()
    return h


def notes(caplog: pytest.LogCaptureFixture) -> list[tuple[str, dict[str, object]]]:
    found = [LINE.fullmatch(record.getMessage()) for record in caplog.records]
    return [(match[1], json.loads(match[2])) for match in found if match]


async def test_order_0_acts_at_once_and_notes_nothing(caplog: pytest.LogCaptureFixture) -> None:
    h = await running(order=0)
    h.signal(CRITICAL)
    h.engine.tick()
    assert h.lost() == ["b"]
    assert notes(caplog) == []


@pytest.mark.parametrize("order", [1, 2, 3, 4])
async def test_the_first_victim_comes_after_half_a_second_per_place(order: int) -> None:
    h = await running(order)
    h.percent(6)
    await h.pass_time(0.25)
    h.engine.tick()
    assert h.engine.state is WorkerState.CRITICAL
    assert await h.look(order * 0.5 - 0.05) == []
    assert await h.look(0.05) == ["b"]


async def test_the_wait_is_for_the_first_victim_only() -> None:
    h = await running(order=4)
    h.percent(6)
    await h.pass_time(0.25)
    assert await h.look(2.0) == ["b"]
    assert await h.look(0.3) == ["n", "b"], "as between two victims without an order"


async def test_no_step_and_no_admission_during_the_wait() -> None:
    h = await running()
    h.submit("queued", output=5)
    h.signal(CRITICAL)
    h.submit("late", output=5)
    steps, groups = h.backend.steps, set(h.backend.groups)
    assert await h.look(1.9) == []
    assert h.backend.steps == steps and h.backend.groups == groups
    assert h.failure("late").code is ErrorCode.CRITICAL_PRESSURE


async def test_unused_memory_is_released_before_the_wait() -> None:
    h = await running()
    h.submit("short", prompt=200, output=1, service=ServiceClass.INTERACTIVE)
    while not h.ended("short"):
        await h.ticks(1)
    assert h.backend.pooled() > 0
    h.signal(CRITICAL)
    h.engine.tick()
    assert h.backend.pooled() == 0 and h.lost() == []


async def test_no_wait_after_an_allocation_failure_of_its_own(
    caplog: pytest.LogCaptureFixture,
) -> None:
    h = await running()
    h.engine._watch.allocation_failed()
    h.engine.tick()
    assert h.lost() == ["b"] and notes(caplog) == []


async def test_an_allocation_failure_ends_a_wait() -> None:
    h = await running()
    h.signal(CRITICAL)
    h.engine.tick()
    assert h.lost() == []
    h.engine._watch.allocation_failed()
    h.engine.tick()
    assert h.lost() == ["b"]


async def test_no_wait_while_it_uses_more_than_its_share(caplog: pytest.LogCaptureFixture) -> None:
    h = await running()
    h.platform.process_bytes = 9000 * MIB
    h.signal(CRITICAL)
    h.engine.tick()
    assert h.lost() == ["b"] and notes(caplog) == []


async def test_going_above_the_share_ends_a_wait() -> None:
    h = await running()
    h.signal(CRITICAL)
    assert await h.look(0.5) == []
    h.platform.process_bytes = 9000 * MIB
    assert await h.look(0.25) == ["b"]


async def test_no_wait_while_available_memory_is_unknown(caplog: pytest.LogCaptureFixture) -> None:
    h = await running()
    h.percent(6)
    await h.pass_time(0.25)
    h.engine.tick()
    assert h.lost() == [] and [what for what, _ in notes(caplog)] == ["started"]
    h.platform.available = None
    await h.look(0.25)
    # Nothing tells how bad it is, so nobody is canceled either. The wait does not go on.
    assert h.engine.report().pressure is PressureLevel.UNKNOWN and h.lost() == []
    assert [what for what, _ in notes(caplog)] == ["started", "ended"]
    # Its own failure still counts without a reading, and then there is no wait.
    h.engine._watch.allocation_failed()
    h.engine.tick()
    assert h.lost() == ["b"] and len(notes(caplog)) == 2


class SignalOnly:
    """A policy that trusts the native signal alone. The real one also needs a reading."""

    decide = staticmethod(engine_app.policy.decide)
    check_alone = staticmethod(engine_app.policy.check_alone)

    @staticmethod
    def update_pressure(
        state: PressureState, reading: PressureInput, marks: PressureMarks
    ) -> PressureState:
        if reading.native_level is CRITICAL:
            return PressureState(CRITICAL, "closed", reading.now)
        return engine_app.policy.update_pressure(state, reading, marks)


async def test_the_watch_itself_never_waits_without_a_reading(
    caplog: pytest.LogCaptureFixture,
) -> None:
    h = await running()
    h.engine._policy = h.engine._watch._policy = SignalOnly()
    h.platform.available = None
    h.signal(CRITICAL)
    h.engine.tick()
    assert h.lost() == ["b"] and notes(caplog) == []


def freeze_readings(h: Waiting, age: Callable[[], float]) -> None:
    """The system goes on answering, but with a reading that is `age` seconds old."""
    current = h.platform.read_memory

    def read() -> MemoryReading:
        return replace(current(), at=h.clock.monotonic() - age())

    h.platform.read_memory = read  # type: ignore[method-assign]


async def test_no_wait_with_a_reading_older_than_two_seconds(
    caplog: pytest.LogCaptureFixture,
) -> None:
    h = await running()
    freeze_readings(h, lambda: 2.1)
    h.signal(CRITICAL)
    h.engine.tick()
    assert h.lost() == ["b"] and notes(caplog) == []


async def test_a_reading_that_gets_too_old_ends_the_wait() -> None:
    h = await running()
    h.signal(CRITICAL)
    assert await h.look(0.5) == []
    freeze_readings(h, lambda: 2.1)
    assert await h.look(0.5) == ["b"]


async def test_very_low_memory_ends_the_wait() -> None:
    h = await running()
    h.percent(6)
    await h.pass_time(0.25)
    assert await h.look(0.5) == []
    h.percent(4)
    assert await h.look(0.5) == [], "half of the mark is still inside"
    h.percent(3.9)
    assert await h.look(0.25) == ["b"]


async def test_no_wait_starts_when_memory_is_very_low(caplog: pytest.LogCaptureFixture) -> None:
    h = await running()
    h.percent(3)
    await h.pass_time(0.25)
    h.engine.tick()
    assert h.lost() == ["b"] and notes(caplog) == []


async def test_the_wait_ends_without_a_victim_when_pressure_eases(
    caplog: pytest.LogCaptureFixture,
) -> None:
    h = await running()
    h.percent(6)
    await h.pass_time(0.25)
    assert await h.look(1.0) == []
    h.percent(50)
    assert await h.look(5.0) == []
    assert h.engine.state is WorkerState.READY
    (_, ended) = notes(caplog)
    assert ended[1]["why"] == "pressure eased" and ended[1]["waited_s"] == 1.25


async def test_an_old_signal_does_not_justify_a_victim_after_the_wait() -> None:
    h = await running(order=1)
    h.heartbeat = False
    h.signal(CRITICAL)
    assert await h.look(1.5) == [], "only the signal that began the wait says critical"
    h.signal(CRITICAL)
    assert await h.look(0.25) == ["b"]


async def test_a_new_signal_during_the_wait_is_enough_after_it() -> None:
    h = await running(order=2)
    h.heartbeat = False
    h.signal(CRITICAL)
    assert await h.look(0.5) == []
    h.signal(CRITICAL)
    assert await h.look(0.4) == []
    assert await h.look(0.1) == ["b"]


async def test_available_memory_is_noted_at_the_start_and_end(
    caplog: pytest.LogCaptureFixture,
) -> None:
    h = await running(order=1)
    h.percent(7)
    await h.pass_time(0.25)
    h.engine.tick()
    begin = h.platform.available
    h.percent(5)
    assert await h.look(0.5) == ["b"]
    started, ended = notes(caplog)
    assert started == ("started", {"order": 1, "available": {UNIFIED: begin}})
    assert ended == (
        "ended",
        {
            "order": 1,
            "waited_s": 0.5,
            "why": "time is up",
            "available_at_start": {UNIFIED: begin},
            "available": {UNIFIED: h.platform.available},
        },
    )
    # A worker shows warnings, not information.
    assert {r.levelname for r in caplog.records if "victim wait" in r.getMessage()} == {"WARNING"}


async def test_a_victim_after_the_wait_is_told_why() -> None:
    h = await running(order=1)
    h.signal(CRITICAL)
    await h.look(1.0)
    failure = h.failure("b")
    assert failure.code is ErrorCode.CRITICAL_PRESSURE
    assert failure.reason is ReasonCode.CANCELED_PRESSURE


# The projected peak in the status


async def test_the_projected_peak_is_the_one_a_budget_preview_shows() -> None:
    h = await running(order=0)
    (pool,) = h.engine.report().pools
    replies: list[Reply] = []
    same = ApplyBudget(call_id="x", budgets={UNIFIED: pool.budget}, generation=1)
    h.engine.control(same, replies.append)
    h.engine.tick()
    assert pool.projected_peak == replies[0].projected[UNIFIED]
    assert (pool.projected_peak or 0) > max(pool.reserved, pool.in_use or 0)


async def test_an_unknown_projected_peak_is_none_and_not_zero() -> None:
    h = RealHarness()
    h.submit("a", output=500)
    await h.ticks(3)
    assert h.engine.report().pools[0].projected_peak
    # No measurement covers a chunk this large.
    h.engine._limits = replace(h.engine._limits, chunk_tokens=1_000_000)
    assert h.engine.report().pools[0].projected_peak is None


def test_an_engine_that_is_not_loaded_has_no_pools() -> None:
    assert Harness(loaded=False).engine.report().pools == ()
