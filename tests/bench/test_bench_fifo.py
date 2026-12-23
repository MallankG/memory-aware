from collections.abc import Callable, Sequence

import pytest

from bench.builtin import BUILTIN
from bench.metrics import RunResult
from bench.runner import benchmark, replay
from bench.target import RequestRecord
from bench.targets import Spec
from bench.targets.fifo import FifoTarget
from bench.timing import RealClock, VirtualClock
from bench.trace import Trace, TraceEvent, TraceRequest
from engine_app.backends.fake.backend import FAKE_MODEL, FakeBackend, FakeConfig
from engine_app.backends.fake.memory_model import FakeMemoryModel
from engine_app.contracts.backend import RowSpec
from engine_app.contracts.enums import PressureLevel, ServiceClass
from engine_app.contracts.errors import AllocationFailed, DeviceLost
from engine_app.contracts.memory import KIB, MIB, UNIFIED
from engine_app.contracts.requests import Limits

NORMAL = ServiceClass.NORMAL


def ask(id: str, at_s: float = 0.0, prompt: int = 100, reply: int = 10) -> TraceRequest:
    return TraceRequest(id, NORMAL, prompt, reply, 1, client=id, at_s=at_s)


def run(
    *items: TraceRequest | TraceEvent,
    backend: FakeBackend | None = None,
    budget_mib: int = 8192,
    limits: Limits | None = None,
) -> tuple[RunResult, dict[str, RequestRecord]]:
    trace = Trace(
        "t",
        "",
        0,
        tuple(i for i in items if isinstance(i, TraceRequest)),
        tuple(i for i in items if isinstance(i, TraceEvent)),
    )
    backend = backend or FakeBackend()
    budgets = {backend.config.pool: budget_mib * MIB}
    target = FifoTarget(
        backend, FAKE_MODEL, budgets, lambda info: FakeMemoryModel(info.geometry), limits
    )
    result = replay(target, trace, VirtualClock(), "fifo", 0)
    assert result.error == ""
    assert backend.closed
    return result, {r.id: r for r in result.requests}


@pytest.mark.parametrize("name", BUILTIN)
def test_every_builtin_trace_replays(name: str) -> None:
    report = benchmark(BUILTIN[name](0, 1.0), ["fifo"], Spec("fifo"), 1)
    outcomes = report.metrics[0].outcomes
    assert outcomes["missing"] == outcomes["failed"] == 0
    assert report.runs[0].error == ""
    if name == "overload":
        by_id = {r.id: r for r in report.runs[0].requests}
        assert by_id["impossible"].reason == "reject_context"
        assert by_id["review"].reason == "canceled_client"
        reasons = {r.reason for r in report.runs[0].requests}
        assert {"reject_queue_full", "critical_pressure", "canceled_pressure"} <= reasons
    else:
        assert outcomes["finished"] == len(report.trace.requests)


def test_oldest_goes_first_even_when_a_younger_one_would_fit() -> None:
    # 28 KiB per position: "big" cannot join "first", "small" could.
    first, big, small = ask("first", reply=50), ask("big", prompt=40_00), ask("small", 0.01)
    _, r = run(first, big, small, budget_mib=1024 + 256 + 384 + 200)
    ended, big_start, small_start = r["first"].ended_s, r["big"].admitted_s, r["small"].admitted_s
    assert ended is not None and big_start is not None and small_start is not None
    assert ended <= big_start <= small_start


def test_peak_stays_within_the_budget() -> None:
    budget = 1024 + 256 + 384 + 200
    result, records = run(
        *(ask(f"r{i}", prompt=700 * (i + 1)) for i in range(6)), budget_mib=budget
    )
    assert {r.outcome for r in records.values()} == {"finished"}
    assert max(s.peak[UNIFIED] for s in result.memory) <= budget * MIB


def test_impossible_budget_is_rejected_at_once() -> None:
    _, r = run(ask("huge", prompt=20_000), ask("ok"), budget_mib=1024 + 256 + 384 + 200)
    assert (r["huge"].outcome, r["huge"].reason) == ("rejected", "reject_budget")
    assert r["ok"].outcome == "finished"


def test_cells_layout_is_priced_against_its_own_pool() -> None:
    config = FakeConfig(layout="cells", pool="gpu:0", cells=1000, bytes_per_token=KIB)
    result, r = run(
        ask("a", prompt=500),
        ask("b", prompt=600),
        ask("c", prompt=2000),
        backend=FakeBackend(config),
    )
    assert r["c"].reason == "reject_budget"
    assert r["a"].ended_s is not None and r["b"].admitted_s is not None
    assert r["a"].ended_s <= r["b"].admitted_s
    assert all(sample.padded == 0 for sample in result.layout)


def test_time_is_counted_from_the_scheduled_arrival() -> None:
    _, r = run(ask("a", prompt=256, reply=1), ask("b", at_s=0.05, reply=1))
    # The first step costs 10 ms + 256 x 0.5 ms + 1 ms.
    assert r["a"].first_text_s == pytest.approx(0.139)
    assert r["b"].scheduled_s == 0.05
    assert r["b"].submitted_s == pytest.approx(0.139)


def reply_of(*tokens: int) -> Callable[[RowSpec], Sequence[int]]:
    return lambda row: tokens


def test_first_text_is_the_first_text_that_is_not_empty() -> None:
    # A euro sign needs three bytes, so the first two tokens show nothing.
    backend = FakeBackend(FakeConfig(reply=reply_of(0xE2, 0x82, 0xAC, 97)))
    _, r = run(ask("a", reply=4), backend=backend)
    first_token = 0.010 + 100 * 0.0005 + 0.001
    assert r["a"].first_text_s == pytest.approx(first_token + 2 * 0.011)


def test_lost_group_fails_its_rows_and_the_next_request_runs() -> None:
    backend = FakeBackend()
    backend.faults.fail_on_step[2] = AllocationFailed("full")
    result, r = run(ask("a"), ask("b"), ask("later", at_s=5), backend=backend)
    assert [r[i].outcome for i in ("a", "b", "later")] == ["failed", "failed", "finished"]
    assert result.allocation_failures == 1


def test_lost_device_fails_everything_that_follows() -> None:
    backend = FakeBackend()
    backend.faults.fail_on_step[2] = DeviceLost("gone")
    _, r = run(ask("a"), ask("later", at_s=5), backend=backend)
    assert {x.outcome for x in r.values()} == {"failed"}


def test_cancel_works_for_waiting_active_and_finished_requests() -> None:
    _, r = run(
        ask("active", reply=100),
        ask("waiting"),
        ask("done", at_s=20),
        TraceEvent("cancel", "active", at_s=0.5),
        TraceEvent("cancel", "waiting", at_s=0.2),
        TraceEvent("cancel", "done", at_s=30),
        limits=Limits(max_active=1),
    )
    assert [r[i].outcome for i in ("active", "waiting", "done")] == [
        "canceled",
        "canceled",
        "finished",
    ]
    assert r["waiting"].admitted_s is None


def test_waiting_requests_expire_and_the_queue_is_limited() -> None:
    limits = Limits(
        max_active=1, queue_requests=1, queue_timeout_s=dict.fromkeys(ServiceClass, 1.0)
    )
    # "b" arrives while "a" runs and waits longer than a second.
    _, r = run(ask("a", reply=500), ask("b", 0.1), ask("c", 0.2), limits=limits)
    assert (r["b"].outcome, r["c"].reason) == ("expired", "reject_queue_full")


def pressure(level: PressureLevel, at_s: float) -> TraceEvent:
    return TraceEvent("pressure", level=level, at_s=at_s)


def test_pressure_holds_admissions_and_critical_costs_one_victim() -> None:
    _, r = run(
        ask("old", reply=200),
        ask("new", reply=200),
        ask("held", at_s=0.6),
        ask("refused", at_s=1.1),
        pressure(PressureLevel.CONSTRAINED, 0.5),
        pressure(PressureLevel.CRITICAL, 1.0),
        pressure(PressureLevel.NORMAL, 1.5),
    )
    assert r["new"].reason == "canceled_pressure"
    assert r["refused"].reason == "critical_pressure"
    assert r["old"].outcome == r["held"].outcome == "finished"
    assert (r["held"].admitted_s or 0) >= 1.5


def test_a_stopped_system_leaves_requests_missing_instead_of_hanging() -> None:
    _, r = run(ask("a", reply=200), pressure(PressureLevel.UNKNOWN, 0.5))
    assert r["a"].outcome == "missing"


def test_real_clock_waits() -> None:
    clock = RealClock()
    clock.start()
    clock.charge(1_000_000, 0)
    clock.wait_until(0.02)
    assert 0.02 <= clock.now() < 5
