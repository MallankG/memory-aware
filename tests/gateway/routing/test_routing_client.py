"""What each WorkerClient method means with several workers."""

from collections.abc import Callable
from dataclasses import replace

import pytest
from gateway.routing.managed import Fleet, Outcome, fleet

from engine_app.contracts.enums import PressureLevel, ReasonCode, ServiceClass, WorkerState
from engine_app.contracts.errors import ErrorCode
from engine_app.contracts.gateway import WorkerClient
from engine_app.contracts.messages import (
    ApplyBudget,
    Control,
    Failed,
    Finished,
    PauseGroup,
    PreviewBudget,
    Reply,
    RequestEvent,
    ResumeGroup,
    SetClass,
    Submit,
)
from engine_app.contracts.requests import ChatMessage
from engine_app.contracts.status import GroupStatus, StatusReport
from engine_app.gateway.app.supervisor import NUMBERS_PER_START, first_number
from engine_app.gateway.fake import DEFAULT_KEYS, FakeRegistry
from engine_app.gateway.routing import RoutingClient
from engine_app.gateway.routing.merge import GroupNumbers, merge_reports
from engine_app.platforms.fake.clock import FakeClock
from engine_app.worker.fake import Script

CLIENT = DEFAULT_KEYS["chat-key"]
GROUP = GroupStatus(1, ServiceClass.NORMAL, 3, False, ("r",), {}, 0.0)


class Gateway:
    def __init__(self, fleet: Fleet) -> None:
        self.fleet = fleet
        self.registry = fleet.registry
        self.workers = fleet.workers
        self.requests = FakeRegistry(FakeClock())
        self.client: WorkerClient = RoutingClient(
            fleet.registry, self.requests, status_timeout_s=0.05, control_timeout_s=0.05
        )

    def request(self, model: str) -> Submit:
        record = self.requests.open(CLIENT, None, model)
        return Submit(
            request_id=record.id,
            client_id=CLIENT.client_id,
            service_class=CLIENT.service_class,
            messages=(ChatMessage("user", "secret words"),),
            max_output_tokens=8,
        )

    async def ask(self, model: str) -> list[RequestEvent]:
        return [event async for event in self.client.submit(self.request(model))]

    async def refusal(self, model: str) -> ErrorCode:
        (event,) = await self.ask(model)
        assert isinstance(event, Failed) and "secret" not in event.message
        return event.code


async def gateway(
    *aliases: str, script: Callable[[Submit], Script] | None = None, budget: int = 1000
) -> Gateway:
    f = fleet(*(aliases or ("a", "b")), script=script, budget=budget)
    await f.registry.start_all()
    return Gateway(f)


def waiting(_: Submit) -> Script:
    return Script(wait=ReasonCode.WAIT_MEMORY)


async def test_scl_01_a_request_goes_to_the_worker_of_its_model() -> None:
    g = await gateway(script=waiting)
    first, second = (g.client.submit(g.request(model)) for model in "ab")
    await anext(first)
    await anext(second)
    for alias, request_id in (("a", "req_1"), ("b", "req_2")):
        assert list(g.workers[alias].client.worker.waiting) == [request_id]
    g.workers["b"].client.release("req_2")
    assert isinstance([event async for event in second][-1], Finished)
    await first.aclose()  # type: ignore[attr-defined]
    assert g.workers["a"].client.worker.waiting == {}, "leaving early cancels"


async def test_an_unknown_alias_and_every_state_have_their_own_error() -> None:
    g = await gateway()
    assert await g.refusal("nope") is ErrorCode.MODEL_NOT_FOUND
    expected = {
        WorkerState.STARTING: ErrorCode.LOADING,
        WorkerState.LOADING: ErrorCode.LOADING,
        WorkerState.DRAINING: ErrorCode.DRAINING,
        WorkerState.FAILED: ErrorCode.DEVICE_UNAVAILABLE,
    }
    for state, code in expected.items():
        g.workers["a"].shown = state
        assert await g.refusal("a") is code
        assert isinstance((await g.ask("b"))[-1], Finished)
        assert g.client.state is WorkerState.READY
    g.workers["a"].shown = None
    await g.registry.stop("a", 0)
    assert await g.refusal("a") is ErrorCode.DRAINING
    assert list(g.client.models) == ["a", "b"], "a stopped model still exists"


async def test_a_model_that_never_started_is_loading_and_a_failed_start_is_unavailable() -> None:
    f = fleet("a", "b")
    g = Gateway(f)
    assert await g.refusal("a") is ErrorCode.LOADING
    assert g.client.state is WorkerState.STARTING
    f.start_errors["a"] = OSError()
    await f.registry.start_all()
    assert await g.refusal("a") is ErrorCode.DEVICE_UNAVAILABLE


async def test_a_request_that_was_never_opened_is_refused() -> None:
    g = await gateway()
    request = g.request("a").model_copy(update={"request_id": "unknown"})
    (event,) = [event async for event in g.client.submit(request)]
    assert isinstance(event, Failed) and event.code is ErrorCode.REQUEST_NOT_FOUND


async def test_cancel_reaches_one_worker_and_is_harmless_otherwise() -> None:
    g = await gateway(script=waiting)
    events = [g.client.submit(g.request(model)) for model in "ab"]
    for stream in events:
        await anext(stream)
    await g.client.cancel("unknown", ReasonCode.CANCELED_CLIENT)
    await g.client.cancel("req_1", ReasonCode.CANCELED_OPERATOR)
    failed = await anext(events[0])
    assert isinstance(failed, Failed) and failed.reason is ReasonCode.CANCELED_OPERATOR
    assert list(g.workers["b"].client.worker.waiting) == ["req_2"]


async def test_draining_one_worker_leaves_the_waiting_request_of_the_other() -> None:
    g = await gateway(script=waiting)
    first, second = (g.client.submit(g.request(model)) for model in "ab")
    await anext(first)
    await anext(second)
    await g.registry.stop("a", 0)
    failed = await anext(first)
    assert isinstance(failed, Failed) and failed.code is ErrorCode.DRAINING
    g.workers["b"].client.release("req_2")
    assert isinstance([event async for event in second][-1], Finished)


async def test_the_status_covers_all_workers() -> None:
    g = await gateway(script=waiting)
    streams = [g.client.submit(g.request(model)) for model in "ab"]
    for stream in streams:
        await anext(stream)
    report = await g.client.status()
    (pool,) = report.pools
    one = (await g.workers["a"].status()).pools[0]
    assert one.in_use is not None
    assert pool.budget == 1000, "the pool budget, not the sum of what workers report"
    assert (pool.total, pool.available) == (one.total, one.available), "the same memory"
    assert (pool.baseline, pool.in_use) == (2 * one.baseline, 2 * one.in_use)
    assert [r.id for r in report.requests] == ["req_1", "req_2"]
    assert report.model == "a, b" and report.state_reason == "" and report.generation == 1
    assert [(w.model, w.state, w.state_reason, w.share) for w in report.workers] == [
        (alias, WorkerState.READY, "", {"unified": 500}) for alias in "ab"
    ]


async def test_the_projected_peak_is_a_sum_only_if_every_worker_knows_its_part() -> None:
    g = await gateway()
    report = await g.workers["a"].status()

    def with_peak(peak: int | None) -> StatusReport:
        pools = tuple(replace(pool, projected_peak=peak) for pool in report.pools)
        return replace(report, pools=pools)

    states = dict.fromkeys("ab", WorkerState.READY)
    held = {alias: {"unified": 500} for alias in "ab"}
    for other, expected in ((with_peak(200), 500), (with_peak(None), None), (None, None)):
        reports = {"a": with_peak(300), "b": other}
        merged = merge_reports(states, reports, held, {"unified": 1000}, 1)
        assert merged.pools[0].projected_peak == expected


async def test_the_age_of_a_status_is_that_of_its_oldest_part() -> None:
    g = await gateway()
    client = g.client
    assert isinstance(client, RoutingClient)
    g.workers["a"].status_at = 5.0
    assert client.status_at is None, "nothing is known about the other"
    g.workers["b"].status_at = 3.0
    assert client.status_at == 3.0
    g.workers["b"].status_at = None
    g.workers["b"].give_up()
    assert client.status_at == 5.0, "a lost worker has nothing to report"
    await g.registry.stop_all(0)
    assert client.status_at is None


async def test_the_restart_count_never_goes_down() -> None:
    g = await gateway()
    client = g.client
    assert isinstance(client, RoutingClient) and client.restarts == 0
    g.workers["a"].restart()
    g.workers["a"].restart()
    g.workers["b"].restart()
    assert client.restarts == 3
    await g.registry.stop("a", 0)
    assert client.restarts == 3
    await g.registry.start("a")
    assert client.restarts == 3, "a start that was asked for is not a restart"
    g.workers["a"].restart()
    assert client.restarts == g.registry.restarts == 4


async def test_a_worker_that_gave_up_hides_nothing_and_frees_its_share() -> None:
    g = await gateway()
    g.workers["a"].give_up()
    g.workers["a"].shown = WorkerState.FAILED
    g.workers["a"].status_error = ConnectionError()
    report = await g.client.status()
    assert report.pools[0].in_use is not None, "the lost worker uses nothing"
    assert [(w.state, w.share) for w in report.workers] == [
        (WorkerState.FAILED, {}),
        (WorkerState.READY, {"unified": 500}),
    ]
    reply = await g.client.control(apply(600))
    assert reply.error is None and g.workers["a"].commands == []
    assert g.fleet.machine.used == {"b": {"unified": 300}}


async def test_a_worker_that_does_not_answer_hides_nothing_of_the_other() -> None:
    g = await gateway()
    for broken in ("silent", "raises"):
        g.workers["a"].silent = broken == "silent"
        g.workers["a"].status_error = ConnectionError() if broken == "raises" else None
        report = await g.client.status()
        assert report.model == "b" and "worker_status" in report.missing_sensors
        assert report.pools[0].in_use is None, "part of it is unknown"


async def test_the_worst_pressure_and_the_best_state_are_shown() -> None:
    g = await gateway()
    normal = await g.workers["a"].status()
    critical = replace(
        normal,
        pressure=PressureLevel.CRITICAL,
        state=WorkerState.CRITICAL,
        state_reason="Very low.",
        pressure_source="native",
    )
    states = {"a": WorkerState.READY, "b": WorkerState.CRITICAL}
    held = {"a": {"unified": 500}, "b": {"unified": 500}}
    report = merge_reports(states, {"a": normal, "b": critical}, held, {"unified": 1000}, 7)
    assert report.pressure is PressureLevel.CRITICAL and report.state is WorkerState.READY
    assert report.state_reason == "b: Very low."
    assert report.pressure_source == "estimated" and report.generation == 7


async def test_group_ids_are_unique_and_lead_back_to_their_worker() -> None:
    g = await gateway()
    for worker in g.workers.values():
        worker.groups = (GROUP,)
    first, second = (group.id for group in (await g.client.status()).groups)
    assert first == 1 and second != 1
    reply = await g.client.control(PauseGroup(call_id="p", group_id=second, version=3))
    assert reply.error is None and reply.call_id == "p"
    assert g.workers["a"].commands == []
    (sent,) = g.workers["b"].commands
    assert isinstance(sent, PauseGroup) and (sent.group_id, sent.version) == (1, 3)

    # The new process counts from 1 again and may even reach the same version.
    g.workers["b"].restart()
    for number in (second, 12345678901234, -1):
        stale = await g.client.control(ResumeGroup(call_id="r", group_id=number, version=3))
        assert stale.error is ErrorCode.STALE_VERSION
    renewed = (await g.client.status()).groups[1].id
    assert renewed not in (first, second)
    await g.registry.stop("b", 0)
    await g.registry.start("b")
    gone = await g.client.control(ResumeGroup(call_id="r", group_id=renewed, version=3))
    assert gone.error is ErrorCode.STALE_VERSION


async def test_a_class_change_follows_the_request() -> None:
    g = await gateway(script=waiting)
    await anext(stream := g.client.submit(g.request("b")))
    change = SetClass(call_id="c", request_id="req_1", service_class=ServiceClass.BACKGROUND)
    assert (await g.client.control(change)).error is None
    assert g.workers["b"].commands == [change] and g.workers["a"].commands == []
    await g.client.cancel("req_1", ReasonCode.CANCELED_CLIENT)
    assert [event async for event in stream]
    assert (await g.client.control(change)).error is ErrorCode.REQUEST_NOT_FOUND


def test_the_group_ranges_of_the_supervisor_never_meet() -> None:
    """Every start of ADR 0028 stays inside the block of its process, also after 1,000 starts."""
    numbers = GroupNumbers()
    seen: dict[int, tuple[str, tuple[int, int], int]] = {}
    for starts in (1, 2, 999, 1000, 1001, 2001):
        for alias in "ab":
            first = first_number(starts)
            process = (1, starts)
            for group in (first, first + NUMBERS_PER_START - 1):
                public = numbers.public(alias, process, group)
                assert public not in seen
                seen[public] = (alias, process, group)
                assert numbers.find(public) == (alias, process, group)


# Budgets


def apply(size: int, generation: int = 1, pool: str = "unified") -> ApplyBudget:
    return ApplyBudget(call_id="x", budgets={pool: size}, generation=generation)


def shares(g: Gateway) -> dict[str, int]:
    return {alias: g.registry.held(alias)["unified"] for alias in g.registry.aliases}


async def test_a_preview_asks_every_worker_and_changes_nothing() -> None:
    g = await gateway()
    command = PreviewBudget(call_id="x", budgets={"unified": 600}, generation=1)
    reply = await g.client.control(command)
    assert reply.error is None and reply.call_id == "x" and reply.generation == 1
    assert reply.projected == {"unified": 2}
    assert shares(g) == {"a": 500, "b": 500} and g.fleet.machine.used["a"] == {"unified": 500}


async def test_a_new_budget_reaches_every_worker_and_a_later_start() -> None:
    g = await gateway("a", "b", "c", budget=900)
    await g.registry.stop("c", 0)
    reply = await g.client.control(apply(1200))
    assert reply.error is None and reply.generation == 2
    assert g.registry.budgets == {"unified": 1200}
    assert g.fleet.machine.used == {"a": {"unified": 400}, "b": {"unified": 400}}
    await g.registry.start("c")
    assert shares(g) == {"a": 400, "b": 400, "c": 400}
    g.workers["a"].restart()
    assert g.fleet.machine.used["a"] == {"unified": 400}, "a restart uses the new share"
    assert (await g.client.control(apply(600))).error is ErrorCode.STALE_VERSION


@pytest.mark.parametrize("outcome", ["refuse", "lost_before", "lost_after", "hang", "restart"])
async def test_a_smaller_budget_that_one_worker_does_not_confirm_is_undone(
    outcome: Outcome,
) -> None:
    g = await gateway()
    g.workers["b"].outcomes = [outcome]
    reply = await g.client.control(apply(600))
    assert reply.error is not None and reply.generation == 1
    if outcome == "refuse":
        assert reply.error is ErrorCode.UNSAFE_BUDGET and reply.blockers == ("busy",)
    assert reply.message.endswith("The old budget stays.")
    assert g.registry.budgets == {"unified": 1000}
    assert shares(g) == {"a": 500, "b": 500}
    assert g.fleet.machine.used == {a: {"unified": 500} for a in "ab"}


async def test_a_larger_budget_that_one_worker_does_not_take_is_reported() -> None:
    g = await gateway()
    g.workers["a"].outcomes = ["lost_before"]
    reply = await g.client.control(apply(1200))
    assert reply.error is ErrorCode.INVALID_STATE and "model a " in reply.message
    assert reply.generation == 2 and shares(g) == {"a": 600, "b": 600}
    assert g.fleet.machine.used["a"] == {"unified": 500}, "less than it may use is safe"


async def test_an_old_report_does_not_stop_a_budget_change() -> None:
    """A busy worker shows its last report, with the generation from before."""
    g = await gateway()
    worker = g.workers["a"]
    control = worker.control
    asked: list[int] = []

    async def newer(command: Control) -> Reply:
        assert isinstance(command, PreviewBudget | ApplyBudget)
        asked.append(command.generation)
        if command.generation != 9:
            stale = ErrorCode.STALE_VERSION
            return Reply(call_id=command.call_id, error=stale, generation=9)
        return await control(command)

    worker.control = newer  # type: ignore[method-assign]
    assert (await g.client.control(apply(600))).error is None
    assert asked == [1, 9, 1, 9]
    assert g.fleet.machine.used["a"] == {"unified": 300}


async def test_a_share_that_was_missed_is_sent_again_with_the_same_budget() -> None:
    g = await gateway()
    g.workers["a"].outcomes = ["lost_before"]
    assert (await g.client.control(apply(1200))).error is ErrorCode.INVALID_STATE
    reply = await g.client.control(apply(1200, generation=2))
    assert reply.error is None and reply.generation == 2, "the budget is the same"
    assert g.fleet.machine.used == {alias: {"unified": 600} for alias in "ab"}


async def test_an_undo_that_fails_is_reported_and_can_be_repeated() -> None:
    g = await gateway()
    g.workers["a"].outcomes = ["ok", "lost_before"]
    g.workers["b"].outcomes = ["refuse"]
    reply = await g.client.control(apply(600))
    assert reply.error is ErrorCode.UNSAFE_BUDGET and reply.generation == 1
    assert "The old budget stays. A model may work with less." in reply.message
    assert g.fleet.machine.used == {"a": {"unified": 300}, "b": {"unified": 500}}
    assert (await g.client.control(apply(1000))).error is None
    assert g.fleet.machine.used == {alias: {"unified": 500} for alias in "ab"}


async def test_budgets_that_are_not_allowed() -> None:
    g = await gateway()
    for command in (apply(0), apply(10_001), apply(500, pool="nope")):
        assert (await g.client.control(command)).error is ErrorCode.INVALID_REQUEST
    g.workers["a"].shown = WorkerState.LOADING
    assert (await g.client.control(apply(600))).error is ErrorCode.INVALID_STATE
    assert g.workers["b"].commands == [], "nobody was asked"
