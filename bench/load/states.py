"""Seeded engines in the middle of heavy work: many running rows and many different waiting ones.

The engine, policy, memory model and ledger are those of the product. Only the model library, the
platform and the clock are simulated, and they answer at once.
"""

import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from functools import cached_property
from random import Random
from typing import Literal

import engine_app.policy
from engine_app.backends.fake.backend import FAKE_MODEL, FakeBackend, FakeConfig
from engine_app.contracts.backend import ModelInfo, RowSpec, StepResult
from engine_app.contracts.enums import PressureLevel, ReasonCode, RequestState, ServiceClass
from engine_app.contracts.memory import KIB, MIB, UNIFIED, Operation, RowShape
from engine_app.contracts.messages import ToGateway
from engine_app.contracts.policy import Plan, Policy, PressureState
from engine_app.contracts.requests import Limits
from engine_app.engine import Engine, EngineRequest, LearningModel, Ledger
from engine_app.engine.calibration import service_sizes
from engine_app.engine.loop import _Group
from engine_app.engine.request import Request
from engine_app.memory import (
    CalibrationPoint,
    CalibrationTable,
    LayoutMemoryModel,
    ReservationLedger,
    safety_margin,
)
from engine_app.memory.calibration import OPERATION_KINDS
from engine_app.platforms.fake.platform import FakePlatform

ACTIVE = 64
WAITING = 1000
CONTEXT = 32_768
GIVE_UP = 0.2
"""Share of the steps in which a waiting request is canceled."""
_I, _N, _B = ServiceClass.INTERACTIVE, ServiceClass.NORMAL, ServiceClass.BACKGROUND
_LONG = {_I: 512, _N: 2_000, _B: 8_000}
"""Typical prompt of each class. Most are shorter, a few are many times longer."""
_REPLIES = (64, 128, 256, 512, 1024, 2048)


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def monotonic(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        raise NotImplementedError


class Backend(FakeBackend):
    """Can start with rows that are already half done.

    A step copies the cache of its own group. The plain simulated model copies that of all groups,
    which no table of measured prices would cover.
    """

    _most_copied = 0

    def resume(self, group: int, row: RowSpec, consumed: int, produced: int) -> None:
        self.add_row(group, row)
        held = self._groups[group][-1]
        held.consumed, held.produced = consumed, produced

    def step(self, group: int, chunk_tokens: int) -> StepResult:
        rows = self._groups[group]
        held = max((row.positions for row in rows), default=0) + chunk_tokens
        self._most_copied = len(rows) * held * self.config.bytes_per_token
        return super().step(group, chunk_tokens)

    def _note_peak(self, value: int) -> None:
        super()._note_peak(min(value, self._active() + self._most_copied))

    def keep_buffers(self, size: int) -> None:
        self._pooled = size


class MeasuredEngine(Engine):
    """Notes how long each decision takes, with everything the engine does to reach it.

    That is finding the waiting requests, describing the work to the policy and up to three
    plans, but not the model step that follows.
    """

    def _decide(self, waiting: Iterable[Request]) -> Plan:
        started = time.perf_counter()
        plan = super()._decide(self._in_state(RequestState.QUEUED))
        self.decision_s.append(time.perf_counter() - started)
        return plan

    @cached_property
    def decision_s(self) -> list[float]:
        return []


@dataclass
class Loaded:
    """An engine full of work, and the parts a test needs to drive it."""

    engine: MeasuredEngine
    backend: Backend
    platform: FakePlatform
    clock: Clock
    random: Random
    sent: list[ToGateway]
    waiting_goal: int
    number: int = 0

    def arrive(self, service_class: ServiceClass | None = None) -> EngineRequest:
        """A new request, not yet submitted."""
        self.number += 1
        chosen = service_class or self.random.choices((_I, _N, _B), (5, 3, 2))[0]
        shape = some_shape(self.random, chosen)
        return EngineRequest(
            f"request-{self.number:06}",
            f"client-{self.random.randrange(40)}",
            chosen,
            (97,) * shape.prompt_tokens,
            shape.max_output_tokens,
        )

    def tick(self) -> None:
        """One decision and one step, then as many arrivals as requests left the queue.

        Now and then a client gives up, so that the queue also changes when no request starts.
        """
        self.sent.clear()
        if self.random.random() < GIVE_UP:
            self.engine.cancel(self.random.choice(self._waiting()).id)
        self.engine.tick()
        assert not self.engine.closed, "the engine stopped"
        self.clock.now += 0.05
        for _ in range(self.waiting_goal - len(self._waiting())):
            self.engine.submit(self.arrive())

    def counts(self) -> tuple[int, int]:
        """Running and waiting requests."""
        waiting = len(self._waiting())
        return len(self.engine._requests) - waiting, waiting

    def _waiting(self) -> list[Request]:
        return self.engine._in_state(RequestState.QUEUED)


def some_shape(random: Random, service_class: ServiceClass) -> RowShape:
    reply = random.choice(_REPLIES)
    prompt = round(random.lognormvariate(0, 0.8) * _LONG[service_class])
    return RowShape(max(16, min(prompt, CONTEXT - reply)), reply)


def prices(info: ModelInfo, limits: Limits) -> CalibrationTable:
    """As many points, at the same sizes, as a measured table for these limits has."""
    points = [
        CalibrationPoint(
            kind,
            size.most_rows,
            limits.chunk_tokens,
            size.positions,
            peak=40 * MIB
            + size.most_rows * size.positions * info.geometry.bytes_per_token * 9 // 8,
        )
        for size in service_sizes(limits, info, limits.max_active)
        for kind in OPERATION_KINDS
    ]
    return CalibrationTable("made up for the load measurement", tuple(points))


def loaded_engine(
    seed: int,
    active: int = ACTIVE,
    waiting: int = WAITING,
    policy: Policy = engine_app.policy,
    calm: bool = False,
) -> Loaded:
    """One engine per seed. `calm` leaves out pressure, for an engine that has to keep working."""
    random = Random(seed)  # noqa: S311 - repeatable, not secret
    groups = _groups(random, active)
    slots = random.choice((0, 0, 1, 2, 4, 8, 16))
    limits = Limits(
        max_active=active + slots,
        max_groups=len(groups) + random.choice((0, 0, 1, 2)),
        queue_requests=waiting,
        queue_requests_per_client=waiting,
        queue_prompt_tokens=1 << 40,
        queue_timeout_s=dict.fromkeys(ServiceClass, 1e6),
    )
    layout: Literal["dense", "cells"] = "cells" if random.random() < 0.25 else "dense"
    home = random.choice((UNIFIED, UNIFIED, "gpu:0"))
    positions = sum(shape.positions for _, rows in groups for shape in rows)
    config = FakeConfig(
        layout=layout,
        pool=home,
        pool_total=1 << 40,
        context_tokens=CONTEXT,
        bytes_per_token=random.choice((28, 56)) * KIB,
        cells=round(positions * random.uniform(1.0, 1.3)),
        max_rows_per_group=limits.max_active,
        max_groups=limits.max_groups,
        reply=lambda row: (97,) * row.max_output_tokens,
    )
    clock, backend, sent = Clock(), Backend(config), list[ToGateway]()
    platform = FakePlatform(
        clock=clock, total=1 << 40, pressure_source="estimated", separate_gpu=home != UNIFIED
    )
    pools = [p.id for p in (*platform.pools(), *backend.device_pools())]

    def memory(info: ModelInfo) -> tuple[LearningModel, Ledger]:
        device = home if layout == "cells" else None
        model = LayoutMemoryModel(info.geometry, prices(info, limits), device)
        return model, ReservationLedger(model)

    engine = MeasuredEngine(
        backend=backend,
        platform=platform,
        clock=clock,
        policy=policy,
        memory=memory,
        budgets=dict.fromkeys(pools, 1 << 39),
        emit=sent.append,
        limits=limits,
    )
    engine.load(FAKE_MODEL)
    result = Loaded(engine, backend, platform, clock, random, sent, waiting)
    _start(result, groups)
    is_protecting = random.random() < 0.5
    for _ in range(waiting):
        _wait(result, is_protecting)
    engine._cycle_position = random.randrange(7)
    if layout == "dense" and random.random() < 0.7:  # llama.cpp keeps no buffers for reuse.
        backend.keep_buffers(random.randrange(1, 2048) * MIB)
    engine._watch.measure()
    _fill(result, home, random)
    if not calm:
        engine._watch.state = _pressure(random)
    return result


def _groups(random: Random, active: int) -> list[tuple[ServiceClass, list[RowShape]]]:
    """Rows of one group are of similar length, because joins with much padding are refused."""
    count = min(active, random.choice((3, 4, 6, 8, 12)))
    classes = [_I, _N, _B, *random.choices((_I, _N, _B), (2, 3, 2), k=max(0, count - 3))][:count]
    sizes = [active // count + (i < active % count) for i in range(count)]
    result = []
    for service_class, rows in zip(classes, sizes, strict=True):
        longest = some_shape(random, service_class)
        shapes = []
        for _ in range(rows):
            prompt = round(longest.prompt_tokens * random.uniform(0.75, 1))
            shapes.append(replace(longest, prompt_tokens=max(1, prompt)))
        result.append((service_class, shapes))
    return result


def _start(to: Loaded, groups: Sequence[tuple[ServiceClass, list[RowShape]]]) -> None:
    engine = to.engine
    for id, (service_class, shapes) in enumerate(groups, 1):
        group = engine._groups[id] = _Group(id, service_class)
        to.backend.create_group(id)
        for shape in shapes:
            request = _request(to, service_class, shape)
            request.reservation = engine._ledger.reserve(id, request.id, shape)
            group.rows.append(request)
            engine._admissions += 1
            request.admit(id, engine._admissions, ReasonCode.ADMITTED_JOIN)
            if to.random.random() < 0.75:
                request.prompt_done = shape.prompt_tokens
                request.generated = to.random.randrange(shape.max_output_tokens)
                request.move(RequestState.DECODE)
            else:
                request.prompt_done = to.random.randrange(shape.prompt_tokens)
            to.backend.resume(id, request.as_row(), request.prompt_done, request.generated)
        engine._dispatches = group.last_dispatch = to.random.randrange(1, 1000)
        if to.random.random() < 0.1:
            engine.pause_group(id)
    engine._dispatches = 1000
    engine._next_group_id = len(groups) + 1


def _wait(to: Loaded, is_protecting: bool) -> None:
    request = _request(to, None, None)
    # Most were never passed by a younger one. Some are close to protection, or past it.
    passed = to.random.choices((0, 3, 7, 8), (90, 6, 3, 1))[0]
    request.bypasses = passed if is_protecting else min(passed, 3)
    if to.random.random() < 0.002:
        request.expires_at = to.clock.now - 1


def _request(to: Loaded, service_class: ServiceClass | None, shape: RowShape | None) -> Request:
    request = to.arrive(service_class)
    if shape is not None:
        request = replace(
            request,
            prompt=(97,) * shape.prompt_tokens,
            max_output_tokens=shape.max_output_tokens,
        )
    engine = to.engine
    engine._ids.add(request.request_id)
    engine._requests[request.request_id] = held = Request(request)
    engine._arrivals += 1
    held.queue(engine._arrivals, to.clock.now + 1e6, engine._tokenizer)
    return held


def _fill(to: Loaded, home: str, random: Random) -> None:
    """Set the budget of the model's pool a little below or above what the running work needs."""
    engine = to.engine
    reserved = engine._ledger.reserved().get(home, 0)
    temporary = max(
        size
        for group in engine._groups.values()
        for size in engine._memory.transient(
            Operation("decode", group.shape, group.shape, engine._limits.chunk_tokens)
        ).values()
    )
    needed = engine._watch.idle_facts()[home].baseline + reserved + temporary
    # The margin is a tenth of the budget.
    budget = max(needed * 10 // 9, needed + safety_margin(0))
    engine._watch.set_budgets({home: round(budget * random.uniform(0.98, 1.12))})


def _pressure(random: Random) -> PressureState:
    level = random.choices(
        list(PressureLevel), [{PressureLevel.NORMAL: 85}.get(v, 5) for v in PressureLevel]
    )[0]
    if level is not PressureLevel.NORMAL:
        return PressureState(level, "closed")
    return PressureState(level, "one" if random.random() < 0.05 else "open")
