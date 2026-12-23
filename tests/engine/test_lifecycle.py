"""Draining, stopping and use from several threads."""

import threading

import pytest
from engine.harness import Harness

from engine_app.backends.fake.backend import FAKE_MODEL
from engine_app.contracts.enums import ReasonCode, WorkerState
from engine_app.contracts.errors import ErrorCode
from engine_app.contracts.messages import Finished
from engine_app.contracts.requests import Limits
from engine_app.contracts.status import StatusReport
from engine_app.engine import EngineClosed


async def test_drain_ends_waiting_work_now_and_lets_running_work_finish() -> None:
    h = Harness(limits=Limits(max_active=1))
    h.submit("running", output=10)
    h.submit("waiting")
    await h.ticks(1)
    h.submit("unseen")
    h.engine.drain(15)
    await h.ticks(1)
    for name in ("waiting", "unseen"):
        failure = h.failure(name)
        assert (failure.code, failure.reason) == (
            ErrorCode.DRAINING,
            ReasonCode.CANCELED_SHUTDOWN,
        )
    h.submit("late")
    await h.ticks(1)
    assert h.failure("late").code is ErrorCode.DRAINING
    await h.until_idle()
    assert isinstance(h.end("running"), Finished)
    await h.ticks(1)
    assert h.engine.closed and h.backend.closed
    h.assert_baseline()


async def test_drain_cancels_running_work_after_the_grace_period() -> None:
    h = Harness()
    h.submit("a", output=5000)
    await h.ticks(1)
    h.engine.drain(5)
    await h.ticks(1)
    await h.pass_time(4)
    await h.ticks(1)
    assert not h.ended("a")
    await h.pass_time(1.5)
    await h.ticks(1)
    assert h.failure("a").reason is ReasonCode.CANCELED_SHUTDOWN
    assert h.engine.closed and h.ledger.rows == []


async def test_a_request_id_can_be_used_by_one_live_request_only() -> None:
    h = Harness()
    h.submit("a")
    with pytest.raises(ValueError, match="in use"):
        h.submit("a")
    await h.until_idle()
    h.submit("a")


def test_only_the_loading_thread_may_drive_the_engine() -> None:
    h = Harness()
    caught: list[Exception] = []

    def intrude() -> None:
        try:
            h.engine.tick()
        except RuntimeError as error:
            caught.append(error)

    thread = threading.Thread(target=intrude)
    thread.start()
    thread.join()
    assert len(caught) == 1


def test_other_threads_can_submit_cancel_ask_and_stop() -> None:
    """The fake backend rejects any call from a thread that did not load it."""
    h = Harness(loaded=False)
    ready = threading.Event()

    def serve() -> None:
        h.engine.load(FAKE_MODEL)
        ready.set()
        h.engine.run()

    loop = threading.Thread(target=serve)
    loop.start()
    assert ready.wait(10)

    def client(index: int) -> None:
        h.submit(f"keep{index}", output=20, client=f"c{index}")
        h.submit(f"drop{index}", output=30_000, client=f"c{index}")
        h.engine.cancel(f"drop{index}")

    clients = [threading.Thread(target=client, args=(index,)) for index in range(4)]
    for thread in clients:
        thread.start()
    for thread in clients:
        thread.join(10)
    reports: list[StatusReport] = []
    answered = threading.Event()

    def reply(report: StatusReport) -> None:
        reports.append(report)
        answered.set()

    h.engine.request_status(reply)
    assert answered.wait(10)
    h.engine.drain(0)
    loop.join(10)
    assert not loop.is_alive()
    assert reports[0].model == "fake"
    assert h.engine.state is WorkerState.DRAINING and h.backend.closed
    for index in range(4):
        h.end(f"keep{index}")
        assert h.failure(f"drop{index}").reason is ReasonCode.CANCELED_CLIENT
    assert h.ledger.rows == []
    with pytest.raises(EngineClosed):
        h.submit("late")
    h.engine.request_status(reports.append)
    assert len(reports) == 2


async def test_a_broken_receiver_stops_the_engine_but_not_its_cleanup() -> None:
    h = Harness()
    h.submit("a", output=50)
    await h.ticks(1)

    def broken(_: object) -> None:
        raise OSError("pipe closed")

    h.engine._emit = broken
    assert h.engine.tick() is None
    assert h.engine.closed and h.backend.closed and h.ledger.rows == []
