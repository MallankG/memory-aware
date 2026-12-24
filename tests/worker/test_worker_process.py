"""The real program over real pipes."""

import subprocess
import sys
from collections.abc import Callable, Iterator
from pathlib import Path

import psutil
import pytest
from worker.peer import CHILD, MODEL, PATIENCE_S, Peer, submit

from engine_app.contracts import messages as m
from engine_app.contracts.enums import PressureLevel, ReasonCode, WorkerState
from engine_app.contracts.errors import ErrorCode
from engine_app.contracts.requests import ModelRef

WORKER = [sys.executable, "-m", "engine_app.worker", "--platform", "fake"]
type Start = Callable[..., tuple[subprocess.Popen[bytes], Peer]]


@pytest.fixture
def start() -> Iterator[Start]:
    children: list[tuple[subprocess.Popen[bytes], Peer]] = []

    def begin(*command: str) -> tuple[subprocess.Popen[bytes], Peer]:
        child = subprocess.Popen(
            [sys.executable, CHILD, *command] if command else WORKER,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        assert child.stdin is not None and child.stdout is not None
        children.append((child, Peer(child.stdin.fileno(), child.stdout.fileno())))
        return children[-1]

    yield begin
    for child, peer in children:
        child.kill()
        peer.finish()
        with child:
            pass


def errors_of(child: subprocess.Popen[bytes]) -> bytes:
    """Everything on standard error. The process must be ending by itself."""
    assert child.stderr is not None
    return child.stderr.read()


def test_a_request_runs_and_a_drain_ends_the_process_cleanly(start: Start) -> None:
    child, peer = start()
    peer.load()
    peer.send(submit("r1"))
    finished = peer.until_final("r1")
    assert isinstance(finished, m.Finished) and finished.usage.completion_tokens == 8
    peer.send(m.Drain(grace_s=5))
    peer.until_end()
    assert child.wait(PATIENCE_S) == 0
    kinds = [x.type for x in peer.seen if x.type not in ("heartbeat", "reply")]
    assert kinds[:5] == ["hello", "state", "state", "ready", "state"]
    assert kinds[5:8] == ["queued", "admitted", "delta"] and kinds[-1] == "state"


def test_library_output_goes_to_standard_error(start: Start) -> None:
    child, peer = start("noisy")
    peer.load()  # A single stray byte would break the framing.
    peer.send(m.Drain(grace_s=0))
    peer.until_end()
    errors = errors_of(child)
    assert b"loading weights" in errors and b"native library output" in errors


def test_heartbeats_continue_while_a_step_is_stuck(start: Start) -> None:
    _, peer = start("stuck")
    peer.load()
    peer.send(submit("r1"))
    peer.until(lambda x: isinstance(x, m.Admitted))
    for _ in range(2):
        peer.until(lambda x: isinstance(x, m.Heartbeat))


@pytest.mark.parametrize("moment", ["idle", "loading", "stuck"])
def test_the_worker_exits_when_its_parent_is_gone(start: Start, moment: str) -> None:
    child, peer = start("slow-to-load" if moment == "loading" else "stuck")
    peer.send(m.Hello(), m.Load(model=MODEL))
    if moment == "loading":
        peer.until(lambda x: isinstance(x, m.State) and x.state is WorkerState.LOADING)
    else:
        peer.until(lambda x: isinstance(x, m.Ready))
    if moment == "stuck":
        peer.send(submit("r1"))
        peer.until(lambda x: isinstance(x, m.Admitted))
    assert child.stdin is not None
    child.stdin.close()
    child.wait(PATIENCE_S)


def test_the_worker_exits_when_its_parent_is_killed() -> None:
    code = (
        "import subprocess, sys, time\n"
        f"child = subprocess.Popen({WORKER!r}, stdin=subprocess.PIPE, stdout=subprocess.PIPE)\n"
        "print(child.pid, flush=True)\n"
        "time.sleep(60)\n"
    )
    with subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE) as parent:
        assert parent.stdout is not None
        worker = psutil.Process(int(parent.stdout.readline()))
        parent.kill()
    gone, _ = psutil.wait_procs([worker], timeout=PATIENCE_S)
    # Inside a container nobody may collect the orphan, which then stays as a zombie.
    assert gone or worker.status() == psutil.STATUS_ZOMBIE


def test_a_drain_during_loading_does_not_wait_for_the_model(start: Start) -> None:
    child, peer = start("slow-to-load")
    peer.send(m.Hello(), m.Load(model=MODEL))
    peer.until(lambda x: isinstance(x, m.State) and x.state is WorkerState.LOADING)
    peer.send(m.Drain(grace_s=15))
    peer.until_end()
    assert child.wait(PATIENCE_S) == 0


def test_prs_04_a_lost_device_fails_every_request_and_ends_the_process(start: Start) -> None:
    child, peer = start("loses-device-under-load")
    peer.load()
    for number in range(4):
        peer.send(submit(f"r{number}", tokens=500, text="zebra-marker"))
    peer.until_end()
    assert b"zebra-marker" not in errors_of(child)
    assert child.wait(PATIENCE_S) == 1
    for number in range(4):
        (final,) = peer.finals(f"r{number}")
        assert isinstance(final, m.Failed) and final.code is ErrorCode.DEVICE_UNAVAILABLE
    states = [x.state for x in peer.seen if isinstance(x, m.State)]
    assert states[-1] is WorkerState.FAILED


def test_an_unmeasured_model_is_refused_with_the_command_to_run(start: Start) -> None:
    child, peer = start("real")
    peer.send(m.Hello(), m.Load(model=ModelRef("coder", "real", Path("private-folder"), "1")))
    peer.until_end()
    assert child.wait(PATIENCE_S) == 3
    last = [x for x in peer.seen if isinstance(x, m.State)][-1]
    assert last.state is WorkerState.FAILED and "engine calibrate coder" in last.reason


def test_sec_04_a_failed_load_does_not_show_the_path(start: Start) -> None:
    child, peer = start("broken")
    peer.send(m.Hello(), m.Load(model=ModelRef("fake", "fake", Path("private-folder"), "1")))
    peer.until_end()
    shown = errors_of(child).decode() + "".join(x.model_dump_json() for x in peer.seen)
    assert child.wait(PATIENCE_S) == 3
    assert "private-folder" not in shown and "could not be loaded" in shown


def test_a_version_mismatch_ends_the_process_after_it_said_hello(start: Start) -> None:
    child, peer = start()
    peer.send(m.Hello(protocol_version=2))
    peer.until_end()
    assert peer.seen[0].type == "hello" and b"protocol version 2" in errors_of(child)
    assert child.wait(PATIENCE_S) == 2


def test_an_unsupported_system_is_named() -> None:
    child = subprocess.run(
        [*WORKER[:-1], "amiga"], stdin=subprocess.DEVNULL, capture_output=True, timeout=PATIENCE_S
    )
    assert child.returncode == 3
    messages = [m.decode_for_gateway(b) for b in m.FrameReader().feed(child.stdout)]
    assert isinstance(messages[-1], m.State) and "amiga" in messages[-1].reason


def test_prs_05_a_stopped_pressure_source_is_reported_and_holds_new_work(start: Start) -> None:
    _, peer = start("sensor")
    peer.load()
    peer.until(lambda x: isinstance(x, m.State) and x.state is WorkerState.CONSTRAINED)
    peer.send(m.GetStatus(call_id="s"), submit("r1"))
    status = peer.until(lambda x: isinstance(x, m.Status))
    assert isinstance(status, m.Status)
    assert status.report.missing_sensors == ("pressure",)
    assert status.report.pressure is PressureLevel.CONSTRAINED
    waiting = peer.until(lambda x: isinstance(x, m.Queued) and x.reason is not None)
    assert isinstance(waiting, m.Queued) and waiting.reason is ReasonCode.WAIT_PRESSURE


def test_the_real_program_creates_its_platform_after_the_backend(start: Start) -> None:
    """With the other order, system memory beside the GPU would be called "unified"."""
    _, peer = start("gpu")
    peer.load()
    peer.send(m.GetStatus(call_id="s"))
    status = peer.until(lambda x: isinstance(x, m.Status))
    assert isinstance(status, m.Status)
    assert {pool.id for pool in status.report.pools} == {"host", "gpu:0", "cells:gpu:0"}
