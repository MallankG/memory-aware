"""Pressure: slowing down, victims and recovery."""

from engine.harness import Harness

from engine_app.contracts.enums import PressureLevel, ReasonCode, ServiceClass, WorkerState
from engine_app.contracts.errors import ErrorCode
from engine_app.contracts.messages import Finished

NORMAL = PressureLevel.NORMAL
CONSTRAINED = PressureLevel.CONSTRAINED
CRITICAL = PressureLevel.CRITICAL


async def test_prs_01_a_warning_shrinks_the_next_chunk_and_keeps_work_queued() -> None:
    h = Harness()
    h.submit("a", prompt=2000, output=5)
    await h.ticks(1)
    assert h.log[-1] == "step 1 256"
    h.signal(CONSTRAINED)
    h.submit("b")
    await h.ticks(1)
    assert h.log[-1] == "step 1 64"
    assert h.states()["b"] == "queued"
    assert h.engine.report().requests[1].reason is ReasonCode.WAIT_PRESSURE
    assert h.engine.state is WorkerState.CONSTRAINED


async def test_prs_01_a_warning_releases_unused_memory() -> None:
    h = Harness()
    h.submit("done", prompt=2000, output=1)
    await h.until_idle()
    assert h.backend.pooled() > 0
    h.signal(CONSTRAINED)
    await h.ticks(1)
    assert h.backend.pooled() == 0


async def _three_classes() -> Harness:
    h = Harness()
    h.submit("i", output=200, service=ServiceClass.INTERACTIVE)
    h.submit("n", output=200, service=ServiceClass.NORMAL)
    h.submit("b", output=200, service=ServiceClass.BACKGROUND)
    await h.ticks(6)
    assert set(h.states().values()) == {"decode"}
    return h


async def test_prs_02_one_signal_cancels_one_victim() -> None:
    h = await _three_classes()
    h.heartbeat = False
    steps = h.backend.steps
    h.signal(CRITICAL)
    await h.ticks(1)
    failure = h.failure("b")
    assert failure.code is ErrorCode.CRITICAL_PRESSURE
    assert failure.reason is ReasonCode.CANCELED_PRESSURE
    assert h.backend.steps == steps, "memory is measured again before the next step"
    # The same old signal does not justify a second one.
    await h.ticks(4)
    assert not h.ended("n") and not h.ended("i")


async def test_prs_02_recovery_leaves_the_other_replies_unchanged() -> None:
    calm = await _three_classes()
    await calm.until_idle()
    h = await _three_classes()
    h.signal(CRITICAL)
    await h.ticks(1)
    h.signal(NORMAL)
    await h.until_idle()
    assert h.failure("b").reason is ReasonCode.CANCELED_PRESSURE
    for name in ("i", "n"):
        assert isinstance(h.end(name), Finished)
        assert h.text(name) == calm.text(name)
    h.assert_baseline()


async def test_prs_02_a_repeated_signal_cancels_the_next_victim_in_order() -> None:
    h = await _three_classes()
    h.signal(CRITICAL)
    order: list[str] = []
    for _ in range(20):
        await h.ticks(1)
        order += [name for name in ("i", "n", "b") if h.ended(name) and name not in order]
    assert order == ["b", "n", "i"]
    h.assert_baseline()


async def test_prs_02_low_available_memory_is_critical_without_a_signal() -> None:
    h = await _three_classes()
    h.platform.available = h.platform.total * 7 // 100
    await h.pass_time(0.25)
    await h.ticks(1)
    assert h.engine.state is WorkerState.CRITICAL and h.ended("b")
    h.platform.available = h.platform.total // 2
    await h.until_idle()
    assert isinstance(h.end("n"), Finished) and isinstance(h.end("i"), Finished)


async def test_prs_02_unused_memory_is_released_before_a_victim_is_chosen() -> None:
    h = await _three_classes()
    h.submit("short", prompt=200, output=1, service=ServiceClass.INTERACTIVE)
    while not h.ended("short"):
        await h.ticks(1)
    assert h.backend.pooled() > 0
    h.signal(CRITICAL)
    await h.ticks(1)
    assert h.backend.pooled() == 0 and not h.ended("b")
    h.signal(NORMAL)
    await h.until_idle()
    assert all(isinstance(h.end(name), Finished) for name in ("i", "n", "b"))


async def test_prs_02_new_requests_are_refused_while_critical() -> None:
    h = Harness()
    h.signal(CRITICAL)
    h.submit("a")
    await h.ticks(1)
    assert h.failure("a").code is ErrorCode.CRITICAL_PRESSURE
    assert h.worker_states()[-1] is WorkerState.CRITICAL


async def test_prs_03_recovery_admits_one_request_and_checks_again() -> None:
    h = Harness()
    h.signal(CONSTRAINED)
    h.submit("a", output=400)
    h.submit("b", output=400)
    await h.ticks(2)
    assert set(h.states().values()) == {"queued"}
    h.signal(NORMAL)
    start = h.clock.monotonic()
    while h.states()["a"] == "queued":
        await h.ticks(1)
        assert h.clock.monotonic() - start < 10
    assert h.clock.monotonic() - start >= 1.0, "five readings, 250 ms apart"
    assert h.states() == {"a": "decode", "b": "queued"}, "one admission and its first step"
    # The check after the trial is bad, so nothing else starts.
    h.platform.available = h.platform.total // 10
    await h.ticks(5)
    assert h.states()["b"] == "queued" and h.engine.state is WorkerState.CONSTRAINED
    h.platform.available = h.platform.total // 2
    await h.until_idle()
    assert isinstance(h.end("b"), Finished)


async def test_prs_03_a_good_check_after_the_trial_reopens_admission() -> None:
    h = Harness()
    h.signal(CONSTRAINED)
    for name in "abc":
        h.submit(name, output=400)
    await h.ticks(1)
    h.signal(NORMAL)
    while h.states()["a"] == "queued":
        await h.ticks(1)
    await h.ticks(1)
    assert "queued" not in h.states().values()


async def test_prs_03_alternating_readings_do_not_reopen_admission() -> None:
    h = Harness()
    h.signal(CONSTRAINED)
    h.submit("a", output=400)
    for index in range(40):
        h.platform.available = h.platform.total // (2 if index % 3 else 10)
        h.signal(NORMAL)
        await h.pass_time(0.25)
        h.engine.tick()
        assert h.states() == {"a": "queued"}


async def test_healthy_readings_are_not_counted_faster_than_their_interval() -> None:
    h = Harness()
    h.submit("a", output=500)
    await h.ticks(1)
    h.signal(CONSTRAINED)
    await h.ticks(1)
    h.signal(NORMAL)
    await h.ticks(100)  # No time passes while there is work to do.
    assert h.engine.state is WorkerState.CONSTRAINED


async def test_prs_05_missing_readings_hold_steps_but_not_cancellation_or_status() -> None:
    h = Harness()
    h.submit("a", output=50)
    await h.ticks(1)
    h.platform.available = None
    h.platform.process_bytes = None
    await h.pass_time(0.25)
    steps = h.backend.steps
    await h.ticks(3)
    assert h.backend.steps == steps
    report = h.engine.report()
    assert report.pressure is PressureLevel.UNKNOWN
    assert report.missing_sensors == ("available_memory", "process_memory")
    h.engine.cancel("a")
    await h.ticks(1)
    assert h.failure("a").reason is ReasonCode.CANCELED_CLIENT


async def test_prs_05_a_silent_pressure_source_is_reported_and_slows_work() -> None:
    h = Harness()
    h.heartbeat = False
    await h.pass_time(2.5)
    h.engine.tick()
    assert h.engine.report().missing_sensors == ("pressure",)
    assert h.engine.state is WorkerState.CONSTRAINED
