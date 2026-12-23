"""Pressure level and recovery. See PRD section 8, Pressure."""

from dataclasses import replace

from engine_app.contracts.enums import PressureLevel
from engine_app.contracts.platform import PressureMarks
from engine_app.contracts.policy import PressureInput, PressureState

STALE_AFTER_S = 2.0
HEALTHY_READINGS = 5
TRIAL_AFTER_S = 60.0


def _level_of(reading: PressureInput, marks: PressureMarks) -> PressureLevel:
    """The level this reading justifies on its own, without history."""
    if reading.allocation_failed:
        return PressureLevel.CRITICAL
    if not reading.available_percent:
        return PressureLevel.UNKNOWN

    lowest = min(reading.available_percent.values())
    memory_fresh = reading.now - reading.reading_at <= STALE_AFTER_S
    has_native = reading.native_level is not None
    native_fresh = (
        reading.native_at is not None and reading.now - reading.native_at <= STALE_AFTER_S
    )
    # A stale critical value only constrains: canceling work needs current evidence.
    if memory_fresh and lowest < marks.critical:
        return PressureLevel.CRITICAL
    if native_fresh and reading.native_level is PressureLevel.CRITICAL:
        return PressureLevel.CRITICAL

    safe = (
        memory_fresh
        and lowest >= marks.low
        and reading.within_budget
        and (not has_native or (native_fresh and reading.native_level is PressureLevel.NORMAL))
    )
    return PressureLevel.NORMAL if safe else PressureLevel.CONSTRAINED


def update_pressure(
    state: PressureState, reading: PressureInput, marks: PressureMarks
) -> PressureState:
    """Call once per new reading.

    While constrained, `since` is the time of the last unsafe reading.
    """
    now = reading.now
    level = _level_of(reading, marks)
    if level is PressureLevel.CONSTRAINED:
        return PressureState(level, "closed", now)
    if level is not PressureLevel.NORMAL:
        since = state.since if state.level is level else now
        return PressureState(level, "closed", since)

    # The reading is safe. What it allows depends on where we come from.
    if state.level in (PressureLevel.CRITICAL, PressureLevel.UNKNOWN):
        state = PressureState(PressureLevel.CONSTRAINED, "closed", now)
    elif state.level is PressureLevel.NORMAL and state.admissions == "open":
        return state
    elif reading.trial_admitted:
        return PressureState(PressureLevel.NORMAL, "open", now)

    if state.level is PressureLevel.NORMAL:
        return state  # Still waiting for a request to use as the trial.
    recovered = min(reading.available_percent.values()) >= marks.recover
    healthy = state.healthy_readings + 1 if recovered else 0
    if healthy >= HEALTHY_READINGS:
        return PressureState(PressureLevel.NORMAL, "one", now, healthy)
    if now - state.since >= TRIAL_AFTER_S:
        return replace(state, admissions="one", healthy_readings=healthy)
    return replace(state, healthy_readings=healthy)
