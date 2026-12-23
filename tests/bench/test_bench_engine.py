"""The engine as a benchmark target, on the fake backend in simulated time."""

import itertools
from collections import Counter
from dataclasses import dataclass, field, replace

import pytest

from bench.builtin import BUILTIN
from bench.runner import benchmark, run_here
from bench.target import LayoutSample, MemorySample, Outcome, Recorder, RequestRecord, moments
from bench.targets import Spec, create
from bench.targets.engine import EngineTarget
from bench.timing import VirtualClock
from bench.trace import Trace, TraceEvent, TraceRequest, resolve
from engine_app.backends.fake.backend import FAKE_MODEL, FakeBackend, FakeConfig
from engine_app.contracts.backend import GroupId, ModelInfo, RowSpec, StepResult
from engine_app.contracts.enums import PressureLevel, ReasonCode, ServiceClass
from engine_app.contracts.errors import AllocationFailed, BackendError, DeviceLost
from engine_app.contracts.memory import MIB, UNIFIED
from engine_app.contracts.requests import Limits
from engine_app.memory import LayoutMemoryModel, synthetic_table

INTERACTIVE, BACKGROUND = ServiceClass.INTERACTIVE, ServiceClass.BACKGROUND


class Listener(Recorder):
    """Also keeps the text and counts final events, which the real recorder never does."""

    def __init__(self, trace: Trace, clock: VirtualClock) -> None:
        super().__init__(trace, clock)
        self.texts: Counter[str] = Counter()
        self.text = {r.id: "" for r in trace.requests}
        self.finals: Counter[str] = Counter()

    def output(self, id: str, tokens: int, text: str) -> None:
        self.text[id] += text
        super().output(id, tokens, text)

    def ended(self, id: str, outcome: Outcome, reason: str = "") -> None:
        self.finals[id] += 1
        super().ended(id, outcome, reason)


@dataclass
class Replay:
    requests: tuple[RequestRecord, ...]
    memory: list[MemorySample]
    layout: list[LayoutSample]
    allocation_failures: int
    text: dict[str, str]
    finals: Counter[str]
    target: EngineTarget = field(compare=False)
    backend: FakeBackend = field(compare=False)

    @property
    def by_id(self) -> dict[str, RequestRecord]:
        return {r.id: r for r in self.requests}


def _memory(info: ModelInfo) -> LayoutMemoryModel:
    table = synthetic_table(
        info.geometry, max_rows=8, max_positions=32_768, other_groups_bytes=512 * MIB
    )
    return LayoutMemoryModel(info.geometry, table)


def play(
    trace: Trace,
    backend: FakeBackend | None = None,
    budget_mib: int = 8192,
    limits: Limits | None = None,
) -> Replay:
    """Replay and leave the engine open, so that a test can look inside."""
    backend = backend or FakeBackend()
    target = EngineTarget(backend, FAKE_MODEL, {UNIFIED: budget_mib * MIB}, _memory, limits)
    clock = VirtualClock()
    listener = Listener(trace, clock)
    target.prepare(trace)
    clock.start()
    target.run(clock, listener)
    return Replay(
        listener.records,
        listener.memory_samples,
        listener.layout_samples,
        listener.allocation_failures,
        listener.text,
        listener.finals,
        target,
        backend,
    )


def ask(
    id: str,
    prompt: int = 100,
    reply: int = 5,
    at_s: float = 0.0,
    service: ServiceClass = BACKGROUND,
) -> TraceRequest:
    return TraceRequest(id, service, prompt, reply, 1, client=id, at_s=at_s)


def fixed(name: str, seed: int = 0) -> Trace:
    """A built-in trace with fixed arrival times, taken from the FIFO control."""
    return resolve(
        BUILTIN[name](seed, 1.0),
        "fifo",
        True,
        lambda part: moments(run_here(Spec("fifo"), part, 0).requests),
    )


# The trace that PRD section 12 asks for


def _faulty() -> FakeBackend:
    backend = FakeBackend()
    for number, step in enumerate((60, 150, 260, 420)):
        backend.faults.fail_on_step[step] = (
            AllocationFailed("injected") if number % 2 == 0 else BackendError("injected")
        )
    backend.faults.spike_on_step.update({40: 300 * MIB, 200: 700 * MIB})
    return backend


@pytest.mark.parametrize(("seed", "budget_mib"), [(1, 3072), (2, 8192)])
def test_prs_02_overload_trace_with_injected_failures(seed: int, budget_mib: int) -> None:
    trace = fixed("overload", seed)
    first = play(trace, _faulty(), budget_mib)

    assert first.finals == {r.id: 1 for r in trace.requests}, "one final event for each request"
    assert "missing" not in {r.outcome for r in first.requests}
    reasons = {r.reason for r in first.requests}
    assert {ReasonCode.FAILED_DEVICE, ReasonCode.REJECT_CONTEXT, "critical_pressure"} <= reasons
    assert first.backend.steps > 420, "every injected failure was reached"
    assert first.allocation_failures == 2

    # Nothing is left behind, while the engine is still running.
    assert first.target.ledger.reservations() == ()
    assert first.target.ledger.reserved() == {}
    assert not first.backend._groups
    memory = first.backend.measure()
    assert memory.active == {UNIFIED: FakeConfig().weights}
    assert not any(memory.live_cache.values())
    peaks = [sample.peak[UNIFIED] for sample in first.memory]
    assert max(peaks) <= budget_mib * MIB

    survivors = [r for r in trace.requests if first.by_id[r.id].outcome == "finished"]
    assert len(survivors) > 10
    for request in survivors:
        alone = play(Trace("alone", "", 0, (replace(request, at_s=0.0),)))
        assert first.text[request.id] == alone.text[request.id] != ""
        assert first.by_id[request.id].output_tokens == request.max_output_tokens

    assert play(trace, _faulty(), budget_mib) == first, "the same input gives the same result"


# The target


@pytest.mark.parametrize("name", BUILTIN)
def test_every_builtin_trace_replays_beside_the_control(name: str) -> None:
    report = benchmark(BUILTIN[name](0, 1.0), ["fifo", "engine"], Spec(""), 1)
    fifo, engine = report.runs
    assert fifo.error == engine.error == ""
    assert engine.prompt_digest == fifo.prompt_digest != ""
    for key in ("calibration", "calibration_digest", "budget_bytes.unified", "chunk_tokens"):
        assert engine.settings[key] == fifo.settings[key], "both use the same prices and limits"
    if name == "overload":
        assert report.metrics[1].outcomes["missing"] == 0
    else:
        assert report.comparisons[0].valid, report.comparisons[0].problems
        assert max(s.peak[UNIFIED] for s in engine.memory) <= 8192 * MIB


def test_sch_06_a_review_beside_questions_gets_its_share_and_nothing_idles() -> None:
    """The review in `mixed` is slower than with the control because of the turn weights."""
    trace = fixed("mixed")
    target = create(Spec("engine"))
    assert isinstance(target, EngineTarget)
    backend = target._backend
    clock = VirtualClock()
    listener = Listener(trace, clock)
    turns: list[tuple[bool, bool, float, float]] = []
    original = backend.step

    def step(group: GroupId, chunk_tokens: int) -> StepResult:
        groups = target._tap._groups
        shared = len([rows for rows in groups.values() if rows]) > 1
        started = clock.now()
        result = original(group, chunk_tokens)
        turns.append(("review" in groups[group], shared, started, listener._clock.now()))
        return result

    backend.step = step  # type: ignore[method-assign]
    target.prepare(trace)
    clock.start()
    target.run(clock, listener)
    target.close()

    contested = [review for review, shared, *_ in turns if shared]
    assert contested.count(False) / contested.count(True) == pytest.approx(4, rel=0.05)
    review = next(r for r in listener.records if r.id == "review")
    assert review.admitted_s is not None and review.ended_s is not None
    during = [t[2] for t in turns if review.admitted_s <= t[2] < review.ended_s]
    # A step that starts where the one before it ended leaves no idle time.
    longest = clock.cost.step_s + 8 * 256 * clock.cost.prompt_token_s
    assert max(b - a for a, b in itertools.pairwise(during)) <= longest
    own = sum(1 for t in turns if t[0])
    assert own == 8192 // 256 + 255, "one step for each chunk and reply token, and no more"


def test_tokens_without_text_are_counted_and_time_to_text_is_exact() -> None:
    # A euro sign needs three bytes, so the first two tokens show nothing.
    config = FakeConfig(reply=lambda row: (0xE2, 0x82, 0xAC, 0xE2))
    seen = play(Trace("t", "", 0, (ask("a", reply=4),)), FakeBackend(config))
    record = seen.by_id["a"]
    assert (record.outcome, record.output_tokens) == ("finished", 4)
    first_token = 0.010 + 100 * 0.0005 + 0.001
    assert record.first_chunk_s == pytest.approx(first_token)
    assert record.first_text_s == pytest.approx(first_token + 2 * 0.011)


def test_end_tokens_do_not_shorten_a_reply() -> None:
    def reply(row: RowSpec) -> tuple[int, ...]:
        assert row.end_token_ids == frozenset()
        return (97,) * row.max_output_tokens

    seen = play(Trace("t", "", 0, (ask("a", reply=30),)), FakeBackend(FakeConfig(reply=reply)))
    assert seen.by_id["a"].output_tokens == 30


def test_layout_shows_padding_of_the_running_rows() -> None:
    seen = play(Trace("t", "", 0, (ask("a", 700, 60), ask("b", 700, 5), ask("c", 900, 5))))
    assert max(s.reserved for s in seen.layout) == 3 * 1024
    assert max(s.padded for s in seen.layout) == 512
    assert seen.layout[-1].reserved == 0


def test_cancel_and_refused_work_have_the_right_outcome() -> None:
    events = (
        TraceEvent("cancel", "a", at_s=0.3),
        TraceEvent("pressure", level=PressureLevel.CRITICAL, at_s=1.0),
    )
    trace = Trace("t", "", 0, (ask("a", reply=900), ask("late", at_s=1.1)), events)
    seen = play(trace)
    assert (seen.by_id["a"].outcome, seen.by_id["a"].reason) == ("canceled", "canceled_client")
    late = seen.by_id["late"]
    assert (late.outcome, late.reason) == ("rejected", "critical_pressure")


def test_waiting_requests_expire() -> None:
    limits = Limits(max_active=2, queue_timeout_s=dict.fromkeys(ServiceClass, 0.2))
    trace = Trace("t", "", 0, tuple(ask(f"r{i}", reply=200) for i in range(4)))
    seen = play(trace, limits=limits)
    assert Counter(r.outcome for r in seen.requests)["expired"] >= 2


def test_a_lost_device_fails_everything_that_follows() -> None:
    backend = FakeBackend()
    backend.faults.fail_on_step[2] = DeviceLost("gone")
    seen = play(Trace("t", "", 0, (ask("a"), ask("later", at_s=5))), backend)
    assert {r.outcome for r in seen.requests} == {"failed"}
    assert seen.finals == {"a": 1, "later": 1}
    seen.target.close()
