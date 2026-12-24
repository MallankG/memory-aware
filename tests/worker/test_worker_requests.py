"""The host in this process, with a tokenizer and an engine thread the test can hold."""

import os
import threading
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Never

import pytest
from worker.peer import MODEL, PATIENCE_S, Peer, submit

from engine_app.backends.fake.backend import FakeBackend
from engine_app.backends.fake.tokenizer import FakeTokenizer
from engine_app.contracts import messages as m
from engine_app.contracts.backend import Availability, BackendPlugin, StepResult
from engine_app.contracts.enums import ReasonCode, ServiceClass
from engine_app.contracts.errors import DeviceLost, ErrorCode, PromptRejected
from engine_app.contracts.memory import MIB, UNIFIED
from engine_app.contracts.messages import Control
from engine_app.contracts.requests import ChatMessage
from engine_app.contracts.status import StatusReport
from engine_app.platforms.common.system_clock import SystemClock
from engine_app.platforms.fake.platform import FakePlatform
from engine_app.worker.host import Host

# Leaving ends a thread here, where the real worker ends its process.
pytestmark = pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")


@dataclass
class Gate:
    """Holds a thread until the test opens it."""

    reached: threading.Event = field(default_factory=threading.Event)
    opened: threading.Event = field(default_factory=threading.Event)

    def hold(self) -> None:
        self.reached.set()
        assert self.opened.wait(PATIENCE_S)


class GatedTokenizer(FakeTokenizer):
    def __init__(self, gate: Gate) -> None:
        self.gate = gate
        self.rendered: list[str] = []
        self.threads: set[int] = set()

    def render(self, messages: Sequence[ChatMessage]) -> list[int]:
        text = messages[-1].content
        if text == "reject":
            raise PromptRejected("no")
        if text == "explode":
            raise RuntimeError("zebra-marker")
        if text == "hold":
            self.gate.hold()
        self.rendered.append(text)
        self.threads.add(threading.get_ident())
        return super().render(messages)


class GatedBackend(FakeBackend):
    def __init__(self) -> None:
        super().__init__()
        self.tokenizer_gate, self.step_gate = Gate(), Gate()
        self.hold_steps = self.lose_device = False
        self._tokenizer = GatedTokenizer(self.tokenizer_gate)

    def tokenizer(self) -> GatedTokenizer:
        return self._tokenizer

    def step(self, group: int, chunk_tokens: int) -> StepResult:
        if group > 0 and self.hold_steps:
            self.step_gate.hold()
        if group > 0 and self.lose_device:
            raise DeviceLost("gone")
        return super().step(group, chunk_tokens)


class Running:
    """A host on its own thread, and the test as its gateway."""

    def __init__(self, root: Path) -> None:
        self.backend = GatedBackend()
        self._reader_left = threading.Event()
        source, to_host = os.pipe()
        from_host, self._sink = os.pipe()
        self._pipes = [source, from_host]
        self._to_host = to_host
        host = Host(
            source=source,
            sink=self._sink,
            platform=FakePlatform(root, SystemClock(), pressure_source="estimated"),
            clock=SystemClock(),
            plugins={
                "fake": BackendPlugin("fake", lambda: Availability(True), lambda: self.backend)
            },
            leave=self._leave,
        )
        self.code: int | None = None
        self._thread = threading.Thread(target=self._run, args=(host,), daemon=True)
        self._thread.start()
        self.peer = Peer(to_host, from_host)

    def _run(self, host: Host) -> None:
        self.code = host.run()
        os.close(self._sink)  # As the end of the process would.

    def _leave(self, code: int) -> Never:
        self._leaving = threading.current_thread()
        self._reader_left.set()
        raise SystemExit  # Ends the calling thread, not the test.

    def wait(self) -> int:
        self._thread.join(PATIENCE_S)
        assert self.code is not None, "the host did not stop"
        return self.code

    def close(self) -> None:
        for gate in (self.backend.tokenizer_gate, self.backend.step_gate):
            gate.opened.set()
        if self.code is None:
            self.peer.send(m.Drain(grace_s=0))
            self.wait()
        self.peer.finish()
        os.close(self._to_host)
        assert self._reader_left.wait(PATIENCE_S)
        self._leaving.join(PATIENCE_S)


@pytest.fixture
def running(tmp_path: Path) -> Iterator[Running]:
    host = Running(tmp_path)
    host.peer.load()
    yield host
    host.close()


def failed(event: object) -> m.Failed:
    assert isinstance(event, m.Failed)
    return event


def test_a_cancel_during_tokenizing_is_not_forgotten(running: Running) -> None:
    peer, gate = running.peer, running.backend.tokenizer_gate
    peer.send(submit("r1", text="hold"))
    assert gate.reached.wait(PATIENCE_S)
    peer.send(m.Cancel(request_id="r1", reason=ReasonCode.CANCELED_OPERATOR))
    # Answered at once, although the tokenizer is still busy.
    final = failed(peer.until_final("r1"))
    assert final.code is ErrorCode.REQUEST_CANCELED
    assert final.reason is ReasonCode.CANCELED_OPERATOR
    gate.opened.set()
    peer.send(submit("r2"))
    assert isinstance(peer.until_final("r2"), m.Finished)
    assert not any(isinstance(x, m.Queued) and x.request_id == "r1" for x in peer.seen)
    assert len(peer.finals("r1")) == 1


def test_a_cancel_reaches_a_request_the_engine_already_has(running: Running) -> None:
    peer = running.peer
    running.backend.hold_steps = True
    peer.send(submit("r1", tokens=1000))
    assert running.backend.step_gate.reached.wait(PATIENCE_S)
    peer.send(m.Cancel(request_id="r1"), m.GetStatus(call_id="after"))
    running.backend.step_gate.opened.set()
    assert failed(peer.until_final("r1")).reason is ReasonCode.CANCELED_CLIENT


def test_canceling_an_unknown_request_does_nothing(running: Running) -> None:
    running.peer.send(m.Cancel(request_id="nobody"), submit("r1"))
    assert isinstance(running.peer.until_final("r1"), m.Finished)
    assert running.peer.finals("nobody") == []


def test_a_refused_prompt_is_the_mistake_of_one_client(running: Running) -> None:
    running.peer.send(submit("bad", text="reject"), submit("good"))
    final = failed(running.peer.until_final("bad"))
    assert (final.code, final.param) == (ErrorCode.INVALID_REQUEST, "messages")
    assert isinstance(running.peer.until_final("good"), m.Finished)


def test_a_broken_tokenizer_fails_one_request_and_hides_the_text(
    running: Running, caplog: pytest.LogCaptureFixture
) -> None:
    running.peer.send(submit("bad", text="explode"), submit("good"))
    final = failed(running.peer.until_final("bad"))
    assert final.code is ErrorCode.ENGINE_ERROR
    assert "zebra" not in final.message and "zebra" not in caplog.text
    assert isinstance(running.peer.until_final("good"), m.Finished)


def test_one_thread_tokenizes_everything_in_order(running: Running) -> None:
    peer, tokenizer = running.peer, running.backend.tokenizer()
    tokenizer.threads.clear()
    for number in range(6):
        peer.send(submit(f"r{number}", text=f"text {number}"))
    for number in range(6):
        peer.until_final(f"r{number}") if not peer.finals(f"r{number}") else None
    assert tokenizer.rendered[-6:] == [f"text {number}" for number in range(6)]
    assert len(tokenizer.threads) == 1


def test_tokenizing_is_reported_before_the_current_step_ends(running: Running) -> None:
    peer = running.peer
    running.backend.hold_steps = True
    peer.send(submit("r1"))
    assert running.backend.step_gate.reached.wait(PATIENCE_S)
    peer.send(submit("r2"))
    peer.until(lambda x: isinstance(x, m.Reply) and x.call_id == "r2")
    assert not any(isinstance(x, m.Queued) and x.request_id == "r2" for x in peer.seen)


def test_a_repeated_id_is_refused(running: Running) -> None:
    peer = running.peer
    running.backend.hold_steps = True
    peer.send(submit("r1"))
    assert running.backend.step_gate.reached.wait(PATIENCE_S)
    peer.send(submit("r1"))
    assert failed(peer.until_final("r1")).code is ErrorCode.DUPLICATE_REQUEST_ID


def test_prs_04_a_lost_device_also_fails_what_is_still_being_tokenized(running: Running) -> None:
    peer, backend = running.peer, running.backend
    backend.hold_steps = backend.lose_device = True
    peer.send(submit("known"))
    assert backend.step_gate.reached.wait(PATIENCE_S)
    peer.send(submit("unknown", text="hold"), submit("waiting"))
    assert backend.tokenizer_gate.reached.wait(PATIENCE_S)
    # The reader answers this itself, so by then it has also read both requests.
    peer.send(m.Hello())
    peer.until(lambda x: isinstance(x, m.Hello))
    backend.step_gate.opened.set()
    peer.until_end()
    assert running.wait() == 1
    for request_id in ("known", "unknown", "waiting"):
        (final,) = peer.finals(request_id)
        assert failed(final).code is ErrorCode.DEVICE_UNAVAILABLE


def test_a_drain_ends_waiting_work_and_lets_running_work_finish(running: Running) -> None:
    peer, backend = running.peer, running.backend
    backend.hold_steps = True
    peer.send(submit("active", tokens=50))
    assert backend.step_gate.reached.wait(PATIENCE_S)
    peer.send(submit("waiting", text="hold"))
    assert backend.tokenizer_gate.reached.wait(PATIENCE_S)
    peer.send(m.Drain(grace_s=30), submit("late"))
    for request_id in ("waiting", "late"):
        final = failed(peer.until_final(request_id))
        assert final.code is ErrorCode.DRAINING
    backend.step_gate.opened.set()
    peer.until_end()
    assert isinstance(peer.finals("active")[0], m.Finished)
    assert running.wait() == 0


def answer(peer: Peer, control: Control) -> m.Reply:
    peer.send(control)
    found = peer.until(lambda x: isinstance(x, m.Reply) and x.call_id == control.call_id)
    assert isinstance(found, m.Reply)
    return found


def status(peer: Peer) -> StatusReport:
    peer.send(m.GetStatus(call_id="status"))
    found = peer.until(lambda x: isinstance(x, m.Status))
    assert isinstance(found, m.Status)
    return found.report


def test_every_live_control_reaches_the_engine(running: Running) -> None:
    peer, budgets = running.peer, {UNIFIED: 4096 * MIB}
    preview = answer(peer, m.PreviewBudget(call_id="1", budgets=budgets, generation=1))
    assert (preview.error, preview.generation) == (None, 1) and preview.projected[UNIFIED] > 0
    applied = answer(peer, m.ApplyBudget(call_id="2", budgets=budgets, generation=1))
    assert (applied.error, applied.generation) == (None, 2)
    report = status(peer)
    assert report.generation == 2 and report.pools[0].budget == 4096 * MIB
    unknown: list[Control] = [
        m.SetClass(call_id="3", request_id="ghost", service_class=ServiceClass.NORMAL),
        m.PauseGroup(call_id="4", group_id=9, version=1),
        m.ResumeGroup(call_id="5", group_id=9, version=1),
    ]
    for control in unknown:
        assert answer(peer, control).error is ErrorCode.REQUEST_NOT_FOUND


def test_a_control_without_an_engine_is_refused(tmp_path: Path) -> None:
    host = Running(tmp_path)
    host.peer.send(m.Hello())
    early = m.ApplyBudget(call_id="c", budgets={UNIFIED: 4096 * MIB}, generation=1)
    assert answer(host.peer, early).error is ErrorCode.INVALID_STATE
    host.peer.send(m.Load(model=MODEL))
    host.peer.until(lambda x: isinstance(x, m.Ready))
    host.close()


def test_an_edit_from_before_a_restart_is_refused(tmp_path: Path) -> None:
    """The old process stood at generation 1 and group 1. This one replaces it."""
    host = Running(tmp_path)
    peer = host.peer
    host.backend.hold_steps = True
    first = 1_000_001
    peer.send(m.Hello(), m.Load(model=MODEL, first_generation=first, first_group_id=first))
    peer.until(lambda x: isinstance(x, m.Ready))
    peer.send(submit("r1", tokens=1000))
    assert host.backend.step_gate.reached.wait(PATIENCE_S)
    old = m.ApplyBudget(call_id="budget", budgets={UNIFIED: 4096 * MIB}, generation=1)
    # Everything is asked during the held step. Afterwards the request may end at any moment.
    edit = m.PauseGroup(call_id="group", group_id=1, version=1)
    peer.send(old, edit, m.GetStatus(call_id="status"))
    host.backend.hold_steps = False
    host.backend.step_gate.opened.set()
    replies: dict[str, m.Reply] = {}
    report: StatusReport | None = None
    while len(replies) < 2 or report is None:
        found = peer.until(lambda x: isinstance(x, m.Reply | m.Status))
        if isinstance(found, m.Status):
            report = found.report
        elif isinstance(found, m.Reply):
            replies[found.call_id] = found
    assert replies["budget"].error is ErrorCode.STALE_VERSION
    assert replies["budget"].generation == first
    assert replies["group"].error is ErrorCode.REQUEST_NOT_FOUND
    assert report.generation == first
    assert [(group.id, group.paused) for group in report.groups] == [(first, False)]
    host.close()


def test_requests_before_the_model_is_loaded_are_refused(tmp_path: Path) -> None:
    host = Running(tmp_path)
    host.peer.send(m.Hello(), submit("early"), m.GetStatus(call_id="s"))
    assert failed(host.peer.until_final("early")).code is ErrorCode.LOADING
    host.peer.until(lambda x: isinstance(x, m.Status))
    host.peer.send(m.Load(model=MODEL))
    host.peer.until(lambda x: isinstance(x, m.Ready))
    host.close()
