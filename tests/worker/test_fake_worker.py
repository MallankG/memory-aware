import subprocess
import sys
from pathlib import Path

from engine_app.contracts import messages as m
from engine_app.contracts.enums import ReasonCode, ServiceClass
from engine_app.contracts.requests import ChatMessage, ModelRef

MODEL = ModelRef("fake", "fake", Path("x"), "0")


def submit(request_id: str) -> m.Submit:
    return m.Submit(
        request_id=request_id,
        client_id="c",
        service_class=ServiceClass.NORMAL,
        messages=(ChatMessage("user", "hi there"),),
        max_output_tokens=8,
    )


def test_a_real_child_process_answers_over_pipes() -> None:
    commands: list[m.ToWorker] = [
        m.Hello(),
        submit("early"),
        m.Load(model=MODEL),
        submit("r1"),
        m.Drain(grace_s=0),
    ]
    done = subprocess.run(
        [sys.executable, "-m", "engine_app.worker.fake"],
        input=b"".join(m.encode(c) for c in commands),
        capture_output=True,
        timeout=30,
    )
    assert done.returncode == 0, done.stderr
    received = [m.decode_for_gateway(b) for b in m.FrameReader().feed(done.stdout)]
    assert [x.type for x in received] == [
        *("hello", "state", "failed", "state", "ready", "state"),
        *("queued", "admitted", "delta", "delta", "delta", "delta", "finished", "state"),
    ]
    assert "".join(x.text for x in received if isinstance(x, m.Delta)) == "Hello, world."


def test_a_bad_message_ends_the_process_with_a_clear_error() -> None:
    done = subprocess.run(
        [sys.executable, "-m", "engine_app.worker.fake"],
        input=m.encode(m.Hello(protocol_version=2)),
        capture_output=True,
        timeout=30,
    )
    assert done.returncode == 2 and b"version" in done.stderr


def test_waiting_release_and_cancel() -> None:
    from engine_app.worker.fake import FakeWorker, Script

    worker = FakeWorker(lambda _: Script(wait=ReasonCode.WAIT_MEMORY))
    worker.handle(m.Load(model=MODEL))
    assert [x.type for x in worker.handle(submit("a"))] == ["queued"]
    worker.handle(submit("b"))
    assert [r.reason for r in worker.report().requests] == [ReasonCode.WAIT_MEMORY] * 2
    assert worker.release("a")[-1].type == "finished"
    (failed,) = worker.handle(m.Cancel(request_id="b"))
    assert isinstance(failed, m.Failed) and failed.reason is ReasonCode.CANCELED_CLIENT
    assert worker.handle(m.Cancel(request_id="b")) == []


def test_a_replacement_counts_from_where_it_is_told() -> None:
    from engine_app.worker.fake import FakeWorker

    worker = FakeWorker()
    worker.handle(m.Load(model=MODEL))
    assert worker.report().generation == 1
    worker.handle(m.Load(model=MODEL, first_generation=1_000_001))
    assert worker.report().generation == 1_000_001
