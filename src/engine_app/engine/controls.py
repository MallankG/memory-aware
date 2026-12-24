"""Live controls: change a budget, change the class of a waiting request, pause a group.

This is part of the engine, kept in its own file. The loop calls `answer` between two steps
on the engine thread, so nothing here can race with a step, and nothing here may wait.

A lower budget is safe if, for every pool that gets smaller, the projected peak of PRD section
7 stays inside the new budget:

    max(W + K, A + max(0, K - L)) + T + H <= new budget

- K is everything reserved now. Paused groups count, because they keep their reservation.
- T is the largest temporary memory of any step a running or paused group may still need, at
  the normal chunk size, including the removal of one of its rows.
- H is the safety margin of the new budget, not of the old one.
- A leaves out buffers the engine can release at any time. If only that makes it fit, the
  engine releases them first and checks again.

A larger budget needs no check, because it makes no running work less safe.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from engine_app.contracts.enums import ReasonCode, RequestState
from engine_app.contracts.errors import ErrorCode
from engine_app.contracts.memory import (
    MIB,
    Bytes,
    GroupShape,
    Operation,
    OperationKind,
    PoolFacts,
    PoolId,
    PoolKind,
    UncalibratedShape,
)
from engine_app.contracts.messages import (
    ApplyBudget,
    Control,
    Failed,
    PauseGroup,
    PreviewBudget,
    Reply,
    ResumeGroup,
    SetClass,
)
from engine_app.contracts.requests import RequestId

if TYPE_CHECKING:
    from .loop import Engine
    from .request import Request

type Facts = Mapping[PoolId, PoolFacts]

HIGHEST_PERCENT: dict[PoolKind, int] = {"unified": 75, "host": 75, "device": 95}
"""Highest budget, from the table in PRD section 7.

The lowest budget there is for a whole pool, so the gateway checks it. This worker may hold
only a share of the pool, which can be smaller. Here the work and the model set the limit."""


def answer(engine: "Engine", command: Control, reply: Callable[[Reply], None]) -> None:
    """Carry out one control. Call `reply` exactly once, also if the device fails."""
    try:
        result = _run(engine, command)
    except Exception:
        reply(_refuse(command, ErrorCode.DEVICE_UNAVAILABLE, "The model stopped working."))
        raise
    reply(result)


def _run(engine: "Engine", command: Control) -> Reply:
    # A closed engine may be looked at from any thread, so touch nothing else in that case.
    if engine.closed:
        return _refuse(command, ErrorCode.INVALID_STATE, "The model is not running.")
    if engine._drain_until is not None and not isinstance(command, ResumeGroup):
        # Resuming is still useful, because the group can then finish in time.
        return _refuse(command, ErrorCode.INVALID_STATE, "The service is stopping.")
    match command:
        case SetClass():
            return _set_class(engine, command)
        case PauseGroup() | ResumeGroup():
            return _pause_or_resume(engine, command)
        case PreviewBudget() | ApplyBudget():
            return _budget(engine, command)


def _refuse(command: Control, code: ErrorCode, message: str) -> Reply:
    return Reply(call_id=command.call_id, error=code, message=message)


# Class of a waiting request


def _set_class(engine: "Engine", command: SetClass) -> Reply:
    """Move a waiting request to another class.

    It keeps its place by arrival, so it goes ahead of younger requests of the new class. It
    keeps the later of its old time limit and a fresh one of the new class. Otherwise raising
    a request that has waited for a while could end it at once.
    """
    request = engine._requests.get(command.request_id)
    if request is None:
        return _refuse(command, ErrorCode.REQUEST_NOT_FOUND, "There is no such request.")
    now = engine._clock.monotonic()
    if request.state is not RequestState.QUEUED or request.expires_at <= now:
        return _refuse(command, ErrorCode.INVALID_STATE, "The request is not waiting any more.")
    if command.service_class is not request.request.service_class:
        request.request = replace(request.request, service_class=command.service_class)
        fresh = now + engine._limits.queue_timeout_s[command.service_class]
        request.expires_at = max(request.expires_at, fresh)
    return Reply(call_id=command.call_id)


# Groups


def _pause_or_resume(engine: "Engine", command: PauseGroup | ResumeGroup) -> Reply:
    group = engine._groups.get(command.group_id)
    if group is None:
        return _refuse(
            command, ErrorCode.REQUEST_NOT_FOUND, "There is no such group. It may have finished."
        )
    if group.version != command.version:
        return _refuse(
            command,
            ErrorCode.STALE_VERSION,
            f"The group has changed. Its version is now {group.version}.",
        )
    if isinstance(command, PauseGroup):
        engine.pause_group(group.id)
    else:
        engine.resume_group(group.id)
    return Reply(call_id=command.call_id)


# Budget


@dataclass(frozen=True, slots=True)
class _Check:
    projected: Bytes
    """Projected peak per pool, with the margin of the new budget."""
    unsafe: Mapping[PoolId, int]
    """Pools that get smaller and would not hold the reserved work, with the lowest safe size."""


def _budget(engine: "Engine", command: PreviewBudget | ApplyBudget) -> Reply:
    if command.generation != engine._generation:
        return _refuse(
            command,
            ErrorCode.STALE_VERSION,
            f"The settings have changed. Their generation is now {engine._generation}.",
        ).model_copy(update={"generation": engine._generation})
    if (problem := _out_of_range(engine, command.budgets)) is not None:
        return _refuse(command, ErrorCode.INVALID_REQUEST, problem)

    apply = isinstance(command, ApplyBudget)
    old = {pool.id: pool.budget for pool in engine._watch.pools}
    new = {**old, **command.budgets}
    lower = {pool for pool in new if new[pool] < old[pool]}
    try:
        check = _check_budget(engine, new, lower, apply=apply)
    except UncalibratedShape:
        return _refuse(
            command,
            ErrorCode.UNSAFE_BUDGET,
            "No memory measurement covers the running work, so a lower budget cannot be checked.",
        ).model_copy(update={"generation": engine._generation, "blockers": _running(engine)})
    if check.unsafe:
        return _unsafe(engine, command, new, check)

    # Work that waits holds no memory, so it cannot make a budget unsafe. It must not wait for
    # something impossible either.
    hopeless = _impossible(engine, new) if lower else []
    if apply and new != old:
        engine._watch.set_budgets(new)
        engine._generation += 1
        for request in hopeless:
            _end_impossible(engine, request)
    message = ""
    if hopeless:
        what = "that were" if apply else "that would be"
        message = f"Waiting requests {what} ended, because they can never fit: {len(hopeless)}."
    return Reply(
        call_id=command.call_id,
        message=message,
        projected=dict(check.projected),
        generation=engine._generation,
    )


def _out_of_range(engine: "Engine", budgets: Bytes) -> str | None:
    pools = {pool.id: pool for pool in engine._watch.pools}
    if not budgets:
        return "Name at least one memory pool."
    for name, budget in budgets.items():
        pool = pools.get(name)
        if pool is None:
            known = ", ".join(pools)
            return f"Only these pools have a budget that can change: {known}."
        highest = pool.total * HIGHEST_PERCENT.get(pool.kind, 0) // 100
        if budget > highest:
            return f"The budget of {name} can be at most {highest // MIB:,} MiB."
    return None


def _check_budget(engine: "Engine", new: Bytes, lower: set[PoolId], *, apply: bool) -> _Check:
    """Raises UncalibratedShape, but only if a pool gets smaller."""
    watch, reserved = engine._watch, engine._ledger.reserved()
    watch.measure()
    temporary: Bytes = {}
    try:
        temporary = _largest_step(engine)
    except UncalibratedShape:
        if lower:
            raise

    def check(released: bool) -> _Check:
        facts = _with_budgets(watch.facts(reserved, released=released), new)
        peak = _peak(engine, facts, reserved, temporary)
        unsafe = {
            pool: _lowest_safe(engine, facts, pool, reserved, temporary)
            for pool in facts
            if pool in lower and peak[pool] > new[pool]
        }
        return _Check(peak, unsafe)

    result = check(released=True)
    if apply and not result.unsafe and check(released=False).unsafe:
        watch.release_unused()
        result = check(released=False)
    return result


def projected_peak(engine: "Engine", reserved: Bytes) -> Bytes:
    """How high use can still go with the work that runs now, for the status.

    Empty if no measurement covers that work. Unknown must not look like zero.
    """
    try:
        temporary = _largest_step(engine)
    except UncalibratedShape:
        return {}
    return _peak(engine, engine._watch.facts(reserved), reserved, temporary)


def _peak(engine: "Engine", facts: Facts, reserved: Bytes, temporary: Bytes) -> Bytes:
    return engine._memory.projected_peak(facts, reserved, temporary)


def _lowest_safe(
    engine: "Engine", facts: Facts, pool: PoolId, reserved: Bytes, temporary: Bytes
) -> int:
    """The smallest whole MiB that would be safe now, for the message."""
    budget = facts[pool].budget
    # The margin grows with the budget. Repeat until the budget covers its own margin.
    for _ in range(100):
        needed = _peak(engine, _with_budgets(facts, {pool: budget}), reserved, temporary)[pool]
        if needed <= budget:
            break
        budget = -(-needed // MIB) * MIB
    return budget


def _unsafe(engine: "Engine", command: Control, new: Bytes, check: _Check) -> Reply:
    idle = _with_budgets(engine._watch.idle_facts(), new)
    empty = _peak(engine, idle, {}, {})
    # If the model alone is too large, ending requests would not help, so none is a blocker.
    helps = all(empty[pool] <= new[pool] for pool in check.unsafe)
    return Reply(
        call_id=command.call_id,
        error=ErrorCode.UNSAFE_BUDGET,
        message=" ".join(
            f"{pool} needs at least {lowest // MIB:,} MiB for the work that is running now."
            if helps
            else f"{pool} needs at least {lowest // MIB:,} MiB, also without running work."
            for pool, lowest in check.unsafe.items()
        ),
        projected=dict(check.projected),
        blockers=_running(engine) if helps else (),
        generation=engine._generation,
    )


def _running(engine: "Engine") -> tuple[RequestId, ...]:
    return tuple(row.id for group in engine._groups.values() for row in group.rows)


def _with_budgets(facts: Facts, budgets: Bytes) -> dict[PoolId, PoolFacts]:
    """The price of a layout includes the margin of the budget that is in these facts."""
    return {p: replace(fact, budget=budgets.get(p, fact.budget)) for p, fact in facts.items()}


def _largest_step(engine: "Engine") -> Bytes:
    """T for every step the reserved work may still need. Raises UncalibratedShape."""
    chunk = max(engine._limits.chunk_tokens, engine._limits.constrained_chunk_tokens)
    operations: set[Operation] = set()
    for group in engine._groups.values():
        shape = group.shape
        kinds: tuple[OperationKind, ...] = ("decode",)
        if any(row.prompt_done < row.prompt_tokens for row in group.rows):
            kinds = ("prefill", "finish_prefill", "decode")
        operations.update(Operation(kind, shape, shape, chunk) for kind in kinds)
        if len(shape.rows) > 1:  # The last row leaves with its whole group.
            operations.update(
                Operation("remove", shape, GroupShape(shape.rows[:i] + shape.rows[i + 1 :]), chunk)
                for i in range(len(shape.rows))
            )
    largest: dict[PoolId, int] = {}
    for operation in operations:
        for pool, size in engine._memory.transient(operation).items():
            largest[pool] = max(largest.get(pool, 0), size)
    return largest


# Waiting requests that a lower budget makes impossible


def _impossible(engine: "Engine", budgets: Bytes) -> list["Request"]:
    facts = _with_budgets(engine._watch.idle_facts(), budgets)

    def fits(request: "Request") -> bool:
        try:
            needed = engine._policy.check_alone(
                request.shape, facts, engine._limits, engine._memory
            )
        except UncalibratedShape:
            return False
        return needed is None

    return [r for r in engine._in_state(RequestState.QUEUED) if not fits(r)]


def _end_impossible(engine: "Engine", request: "Request") -> None:
    engine._finish(
        request,
        RequestState.FAILED,
        Failed(
            request_id=request.id,
            code=ErrorCode.BUDGET_EXCEEDED,
            message=engine._too_big(request) or "This request does not fit the memory budget.",
            reason=ReasonCode.REJECT_BUDGET,
            param="max_tokens",
        ),
    )
