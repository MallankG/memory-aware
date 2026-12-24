"""Shares of the pools, and starting and stopping workers. No real processes here."""

import asyncio
import random

import pytest
from gateway.routing.managed import Fleet, Outcome, fleet, ref
from hypothesis import given, settings
from hypothesis import strategies as st

from engine_app.contracts.enums import WorkerState
from engine_app.contracts.errors import ApiError, ErrorCode
from engine_app.contracts.messages import ApplyBudget
from engine_app.gateway.routing.budgets import BudgetControl
from engine_app.worker.registry import OverBudget, ShareLedger, WorkerSpec, divide

POOLS = ("unified", "gpu", "host")
sizes = st.integers(0, 2**45)


@st.composite
def divisions(draw: st.DrawFn) -> tuple[dict[str, int], list[WorkerSpec]]:
    specs = [
        WorkerSpec(
            ref(f"m{i}"),
            draw(st.dictionaries(st.sampled_from(POOLS), sizes)),
            draw(st.integers(1, 1000)),
        )
        for i in range(draw(st.integers(1, 8)))
    ]
    return draw(st.dictionaries(st.sampled_from(POOLS), sizes, min_size=1)), specs


@given(divisions())
def test_scl_01_shares_never_exceed_a_pool(case: tuple[dict[str, int], list[WorkerSpec]]) -> None:
    budgets, specs = case
    needed = {pool: sum(s.minimum.get(pool, 0) for s in specs) for pool in budgets}
    if any(needed[pool] > budgets[pool] for pool in budgets):
        with pytest.raises(ApiError) as error:
            divide(budgets, specs)
        assert error.value.code is ErrorCode.UNSAFE_BUDGET
        return
    shares = divide(budgets, specs)
    assert shares == divide(budgets, specs)
    for pool, budget in budgets.items():
        parts = [shares[spec.alias][pool] for spec in specs]
        assert budget - len(specs) < sum(parts) <= budget
        assert all(p >= s.minimum.get(pool, 0) for p, s in zip(parts, specs, strict=True))
        weights = sum(spec.weight for spec in specs)
        for part, spec in zip(parts, specs, strict=True):
            exact = (budget - needed[pool]) * spec.weight
            extra = part - spec.minimum.get(pool, 0)
            assert exact - weights < extra * weights <= exact


def test_a_model_gets_its_minimum_first() -> None:
    specs = [WorkerSpec(ref("large"), {"unified": 600}, 1), WorkerSpec(ref("small"), {}, 3)]
    assert divide({"unified": 1000}, specs) == {
        "large": {"unified": 700},
        "small": {"unified": 300},
    }


def test_the_ledger_refuses_what_does_not_fit_and_changes_nothing() -> None:
    ledger = ShareLedger({"unified": 100})
    ledger.hold("a", {"unified": 60})
    for alias, share in (("b", {"unified": 41}), ("b", {"other": 1}), ("b", {"unified": -1})):
        with pytest.raises(OverBudget):
            ledger.hold(alias, share)
    with pytest.raises(OverBudget):
        ledger.set_budgets({"unified": 59})
    assert ledger.held("a") == {"unified": 60} and ledger.held("b") == {}
    assert ledger.budgets == {"unified": 100}


async def test_a_share_is_used_until_the_process_is_certainly_gone() -> None:
    f = fleet("a", "b")
    await f.registry.start_all()
    f.workers["a"].stop_error = TimeoutError("still running")
    with pytest.raises(TimeoutError):
        await f.registry.stop("a", 0)
    assert f.registry.held("a") == {"unified": 500}
    assert f.registry.state("a") is WorkerState.DRAINING
    with pytest.raises(ApiError) as error:
        await f.registry.start("a")
    assert error.value.code is ErrorCode.INVALID_STATE

    f.workers["a"].stop_error = None
    await f.registry.stop("a", 0)
    assert f.registry.held("a") == {}
    await f.registry.start("a")
    assert f.registry.state("a") is WorkerState.READY


async def test_losing_contact_with_a_worker_frees_nothing() -> None:
    f = fleet("a", "b")
    await f.registry.start_all()
    f.workers["a"].shown = WorkerState.FAILED
    assert f.registry.held("a") == {"unified": 500}


async def test_one_failed_start_leaves_the_other_running() -> None:
    f = fleet("a", "b")
    f.start_errors["a"] = OSError("no such program")
    await f.registry.start_all()
    assert f.registry.state("a") is WorkerState.FAILED
    assert f.registry.state("b") is WorkerState.READY
    assert f.registry.held("a") == {} and set(f.machine.used) == {"b"}


async def test_a_factory_that_raises_frees_the_share() -> None:
    f = fleet("a")
    f.create_error = OSError("broken")
    with pytest.raises(OSError):
        await f.registry.start("a")
    assert f.registry.held("a") == {} and f.registry.state("a") is WorkerState.FAILED


async def test_unknown_and_repeated_aliases() -> None:
    f = fleet("a")
    with pytest.raises(ApiError) as error:
        await f.registry.start("nope")
    assert error.value.code is ErrorCode.MODEL_NOT_FOUND
    with pytest.raises(ValueError):
        fleet("a", "a")


async def _random_life(seed: int) -> Fleet:
    """Random starts, stops, crashes and budget changes. The machine checks every step."""
    rng = random.Random(seed)
    f = fleet("a", "b", "c", budget=900, highest=2000)
    control = BudgetControl(f.registry, timeout_s=0.005)
    outcomes: tuple[Outcome, ...] = (
        *("ok",) * 6, "refuse", "lost_before", "lost_after", "restart", "hang",
    )  # fmt: skip

    async def act() -> None:
        alias = rng.choice("abc")
        worker = f.workers.get(alias)
        match rng.choice(("start", "stop", "stop", "stuck", "crash", "budget", "budget")):
            case "start":
                await f.registry.start(alias)
            case "stop":
                await f.registry.stop(alias, 0)
            case "stuck" if worker is not None:
                worker.stop_error = rng.choice((None, TimeoutError("still running")))
            case "crash" if worker is not None and alias in f.machine.used:
                worker.restart()
            case "budget":
                for w in f.workers.values():
                    w.outcomes = [rng.choice(outcomes) for _ in range(3)]
                await control.handle(
                    ApplyBudget(
                        call_id="x",
                        budgets={"unified": rng.randrange(1, 2000)},
                        generation=f.registry.generation,
                    )
                )

    for _ in range(12):
        # Several at once, so that they overlap at every await.
        for result in await asyncio.gather(*(act() for _ in range(3)), return_exceptions=True):
            assert result is None or isinstance(result, ApiError | TimeoutError | OverBudget), (
                result
            )
        for alias, used in f.machine.used.items():
            held = f.registry.held(alias)
            assert all(size <= held[pool] for pool, size in used.items()), "used but not counted"
    return f


@settings(max_examples=60, deadline=None)
@given(st.integers(0, 2**32))
def test_scl_01_the_sum_holds_through_random_lives(seed: int) -> None:
    f = asyncio.run(_random_life(seed))
    assert f.registry.budgets["unified"] <= 2000
