from dataclasses import replace

import pytest
from policy.policy_cases import (
    CELL_MEMORY,
    LIMITS,
    MEMORY,
    B,
    I,
    N,
    group,
    reasons,
    snapshot,
    waiting,
)

from engine_app.contracts.enums import PressureLevel, ReasonCode
from engine_app.contracts.memory import UNIFIED, RowShape
from engine_app.contracts.platform import PressureMarks
from engine_app.contracts.policy import (
    ActiveRow,
    Dispatch,
    GroupState,
    PressureInput,
    PressureState,
)
from engine_app.policy import decide, update_pressure

L, R = PressureLevel, ReasonCode
MARKS = PressureMarks()
CLOSED = PressureState(L.CONSTRAINED, "closed", since=0.0)
CRITICAL = PressureState(L.CRITICAL, "closed")


def reading(
    now: float = 0.0,
    percent: int = 50,
    *,
    age: float = 0.0,
    native: PressureLevel | None = L.NORMAL,
    native_age: float | None = 0.0,
    within_budget: bool = True,
    allocation_failed: bool = False,
    trial_admitted: bool = False,
) -> PressureInput:
    return PressureInput(
        now=now,
        reading_at=now - age,
        available_percent={UNIFIED: 90, "host": percent},
        native_level=native,
        native_at=None if native_age is None else now - native_age,
        within_budget=within_budget,
        allocation_failed=allocation_failed,
        trial_admitted=trial_admitted,
    )


def feed(state: PressureState, *percents: int, start: float = 0.25) -> PressureState:
    for i, percent in enumerate(percents):
        state = update_pressure(state, reading(start + i * 0.25, percent), MARKS)
    return state


# PRS-1 constrained


def test_prs_01_constrained_admits_nothing_and_shrinks_chunks() -> None:
    state = snapshot(waiting("n"), groups=(group(1, B),), pressure=CLOSED)
    plan = decide(state, LIMITS, MEMORY)
    assert reasons(plan) == {"n": R.WAIT_PRESSURE}
    assert (plan.admissions, plan.victims, plan.expired) == ((), (), ())
    assert plan.dispatch == Dispatch(1, 64)


@pytest.mark.parametrize(
    ("sample", "level"),
    [
        (reading(percent=15), L.NORMAL),
        (reading(percent=14), L.CONSTRAINED),
        (reading(percent=8), L.CONSTRAINED),
        (reading(percent=7), L.CRITICAL),
        (reading(age=2.0), L.NORMAL),
        (reading(age=2.1), L.CONSTRAINED),
        (reading(native_age=2.1), L.CONSTRAINED),
        (reading(native_age=None), L.CONSTRAINED),
        (reading(native=None, native_age=None), L.NORMAL),
        (reading(native=L.CONSTRAINED), L.CONSTRAINED),
        (reading(native=L.CRITICAL), L.CRITICAL),
        (reading(native=L.CRITICAL, native_age=3), L.CONSTRAINED),
        (reading(percent=1, age=3), L.CONSTRAINED),
        (reading(within_budget=False), L.CONSTRAINED),
        (reading(allocation_failed=True), L.CRITICAL),
        (replace(reading(), available_percent={}), L.UNKNOWN),
        (replace(reading(allocation_failed=True), available_percent={}), L.CRITICAL),
    ],
)
def test_prs_01_levels(sample: PressureInput, level: PressureLevel) -> None:
    after = update_pressure(PressureState(), sample, MARKS)
    assert after.level is level
    assert after.admissions == ("open" if level is L.NORMAL else "closed")


# PRS-2 critical


def test_prs_02_critical_cancels_one_victim_and_nothing_else() -> None:
    state = snapshot(waiting("n"), groups=(group(1, B, 768, 768), group(2, I)), pressure=CRITICAL)
    plan = decide(state, LIMITS, MEMORY)
    assert plan.victims == ("g1r1",)
    assert (plan.admissions, plan.dispatch) == ((), None)
    assert reasons(plan) == {"n": R.WAIT_PRESSURE}


def test_prs_02_lowest_active_class_first() -> None:
    groups = (group(1, I, 8448), group(2, N, 512), group(3, B, paused=True))
    assert decide(snapshot(groups=groups, pressure=CRITICAL), LIMITS, MEMORY).victims == ("g3r0",)
    assert decide(snapshot(groups=groups[:2], pressure=CRITICAL), LIMITS, MEMORY).victims == (
        "g2r0",
    )


def test_prs_02_victim_is_priced_by_what_the_group_gives_back() -> None:
    """The 2048 row frees 2560 positions. The larger 2304 row alone frees only 2304."""
    groups = (group(1, B, 1536, 1536, 2048), group(2, B, 2304))
    assert decide(snapshot(groups=groups, pressure=CRITICAL), LIMITS, MEMORY).victims == ("g1r2",)
    # A cell cache gives back only the row's own cells.
    assert decide(snapshot(groups=groups, pressure=CRITICAL), LIMITS, CELL_MEMORY).victims == (
        "g2r0",
    )
    # 3 x 2048 becomes 2 x 1536.
    assert 3 * 2048 - 2 * 1536 > 2304


def test_prs_02_newest_breaks_a_tie() -> None:
    rows = tuple(
        ActiveRow(name, RowShape(512, 256), n) for name, n in (("x", 5), ("y", 9), ("z", 7))
    )
    state = snapshot(groups=(GroupState(1, N, rows),), pressure=CRITICAL)
    assert decide(state, LIMITS, MEMORY).victims == ("y",)


def test_prs_02_critical_with_nothing_running() -> None:
    assert decide(snapshot(pressure=CRITICAL), LIMITS, MEMORY).victims == ()


def test_prs_02_critical_ends_as_soon_as_a_reading_allows_it() -> None:
    state = update_pressure(CRITICAL, reading(1.0, 50), MARKS)
    assert (state.level, state.admissions, state.healthy_readings) == (L.CONSTRAINED, "closed", 1)
    again = update_pressure(CRITICAL, reading(1.0, 5), MARKS)
    assert again == CRITICAL


def test_prs_02_unknown_runs_nothing_but_still_expires() -> None:
    state = snapshot(
        waiting("n"),
        waiting("old", expires_at=1.0),
        groups=(group(1, B),),
        pressure=PressureState(L.UNKNOWN, "closed"),
    )
    plan = decide(state, LIMITS, MEMORY)
    assert plan.expired == ("old",)
    assert (plan.victims, plan.admissions, plan.dispatch) == ((), (), None)


# PRS-3 recovery


def test_prs_03_five_healthy_readings_then_one_trial_then_open() -> None:
    state = feed(CLOSED, 20, 20, 20, 20)
    assert (state.level, state.admissions) == (L.CONSTRAINED, "closed")
    state = feed(state, 20, start=1.25)
    assert (state.level, state.admissions) == (L.NORMAL, "one")

    plan = decide(snapshot(waiting("a"), waiting("b", arrival=2), pressure=state), LIMITS, MEMORY)
    assert reasons(plan) == {"a": R.ADMITTED_NEW_GROUP, "b": R.WAIT_PRESSURE}

    assert feed(state, 20, start=1.5).admissions == "one"
    done = update_pressure(state, reading(1.5, 16, trial_admitted=True), MARKS)
    assert (done.level, done.admissions) == (L.NORMAL, "open")
    failed = update_pressure(state, reading(1.5, 14, trial_admitted=True), MARKS)
    assert (failed.level, failed.admissions) == (L.CONSTRAINED, "closed")


@pytest.mark.parametrize("low", [19, 14, 5])
def test_prs_03_alternating_readings_do_not_reopen(low: int) -> None:
    state = CLOSED
    for i in range(200):
        state = update_pressure(state, reading(i * 0.25, 30 if i % 5 else low), MARKS)
        assert state.admissions == "closed"


def test_prs_03_steady_state_below_the_recovery_mark_gets_a_trial() -> None:
    state = update_pressure(PressureState(), reading(10.0, 14), MARKS)
    assert update_pressure(state, reading(69.9, 15), MARKS).admissions == "closed"
    state = update_pressure(state, reading(70.0, 15), MARKS)
    assert (state.level, state.admissions) == (L.CONSTRAINED, "one")
    plan = decide(snapshot(waiting("a"), waiting("b", arrival=2), pressure=state), LIMITS, MEMORY)
    assert len(plan.admissions) == 1
    assert plan.dispatch == Dispatch(1, 64)
    state = update_pressure(state, reading(70.25, 15, trial_admitted=True), MARKS)
    assert (state.level, state.admissions) == (L.NORMAL, "open")


def test_prs_03_an_unsafe_reading_restarts_the_trial_timer() -> None:
    state = update_pressure(CLOSED, reading(50.0, 14), MARKS)
    assert update_pressure(state, reading(100.0, 16), MARKS).admissions == "closed"
    assert update_pressure(state, reading(110.0, 16), MARKS).admissions == "one"
