"""The memory-aware engine: the real loop, policy, memory model and ledger, in this process.

Pressure comes from the trace only, so every system replays the same script. The real state of
the machine is not read, and the memory of the Python process itself is not counted. The FIFO
control works the same way.
"""

from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, cast

import psutil

import engine_app.policy as policy
from engine_app.contracts.backend import (
    BackendMemory,
    GroupId,
    ModelBackend,
    ModelInfo,
    RowSpec,
    StepResult,
    Tokenizer,
)
from engine_app.contracts.enums import PressureLevel, ReasonCode
from engine_app.contracts.errors import AllocationFailed
from engine_app.contracts.memory import HOST, UNIFIED, Bytes, GroupShape, PoolCapacity, RowShape
from engine_app.contracts.messages import Admitted, Delta, Failed, Finished, ToGateway
from engine_app.contracts.platform import (
    AppPaths,
    MemoryReading,
    PressureEvent,
    PressureMarks,
)
from engine_app.contracts.requests import Limits, ModelRef
from engine_app.engine import Engine, EngineClosed, EngineRequest, LearningModel, Ledger
from engine_app.engine.calibration import warm_up
from engine_app.memory import LayoutMemoryModel, ReservationLedger

from ..calibration import describe
from ..target import (
    Outcome,
    Recorder,
    Schedule,
    Setting,
    build_prompt,
    digest_prompts,
)
from ..timing import BenchClock, charged
from ..trace import Trace, TraceRequest

HEARTBEAT_S = 0.5


class EngineTarget:
    def __init__(
        self,
        backend: ModelBackend,
        model: ModelRef,
        budgets: Bytes,
        memory_model: Callable[[ModelInfo], LayoutMemoryModel],
        limits: Limits | None = None,
        warm: bool = False,
    ) -> None:
        self._backend = backend
        self._model = model
        self._budgets = budgets
        self._make_memory = memory_model
        self._limits = limits or Limits()
        self._warm = warm
        self._engine: Engine | None = None
        self._recorder: Recorder | None = None

    def prepare(self, trace: Trace) -> None:
        self._trace = trace
        self._schedule = Schedule(trace)
        self._open: set[str] = set()
        self._clock = _EngineClock()
        self._tap = _Tap(self._backend, {r.id: _shape(r) for r in trace.requests})
        platform = ScriptedPlatform(self._clock, self._backend.device_pools())
        extra = {p.id: p.total for p in platform.pools() if p.id not in self._budgets}
        self._engine = Engine(
            backend=cast(ModelBackend, self._tap),
            platform=platform,
            clock=self._clock,
            policy=policy,
            memory=self._load_memory,
            budgets={**self._budgets, **extra},
            emit=self._emit,
            limits=self._limits,
        )
        self._engine.load(self._model)

    def _load_memory(self, info: ModelInfo) -> tuple[LearningModel, Ledger]:
        """Called right after loading, before the engine measures its idle baseline."""
        tokenizer = self._backend.tokenizer()
        self._prompts = {r.id: build_prompt(r, tokenizer.render) for r in self._trace.requests}
        if self._warm:
            prompt = next(iter(self._prompts.values()))
            warm_up(self._backend, prompt, self._limits.chunk_tokens)
        model = self._make_memory(info)
        self._start = model
        self._ledger = ReservationLedger(model)
        self._tap.use(info)
        return model, self._ledger

    @property
    def ledger(self) -> ReservationLedger:
        return self._ledger

    @property
    def prompt_digest(self) -> str:
        return digest_prompts(self._prompts)

    def settings(self) -> Mapping[str, Setting]:
        limits = self._limits
        rows = min(limits.max_active, self._backend.capabilities().max_rows_per_group)
        budgets = {f"budget_bytes.{pool}": size for pool, size in sorted(self._budgets.items())}
        return {
            "max_active": rows,
            "max_groups": limits.max_groups,
            "chunk_tokens": limits.chunk_tokens,
            "queue_requests": limits.queue_requests,
            **budgets,
            **describe(self._start.calibration),
        }

    def run(self, clock: BenchClock, recorder: Recorder) -> None:
        engine = self._engine
        assert engine is not None, "call prepare first"
        self._recorder = recorder
        self._clock.follow(clock)
        self._tap.start(clock, recorder)
        level, beat_at = PressureLevel.NORMAL, 0.0
        while True:
            now = clock.now()
            for item in self._schedule.due(now):
                if isinstance(item, TraceRequest):
                    self._submit(engine, item)
                elif item.kind == "cancel" and item.request is not None:
                    engine.cancel(item.request)
                elif item.level is not None:
                    level, beat_at = item.level, now
            if now >= beat_at:
                # A native source repeats its level, and the engine slows down if it stops.
                engine.pressure(PressureEvent(now, level))
                beat_at = now + HEARTBEAT_S
            wait = engine.tick()
            times = [] if self._schedule.next_at is None else [self._schedule.next_at]
            if not self._open and not times:
                break
            if wait is not None:
                times += [clock.now() + wait, beat_at] if wait else [clock.now()]
            clock.wait_until(min(times))
        if not engine.closed:
            self._tap.measure()

    def close(self) -> None:
        self._recorder = None
        if self._engine is None:
            self._backend.close()
        else:
            self._engine.close()

    def _submit(self, engine: Engine, request: TraceRequest) -> None:
        recorder = self._recorder
        assert recorder is not None
        recorder.submitted(request.id)
        self._open.add(request.id)
        try:
            engine.submit(
                EngineRequest(
                    request_id=request.id,
                    client_id=request.client,
                    service_class=request.service_class,
                    prompt=self._prompts[request.id],
                    max_output_tokens=request.max_output_tokens,
                )
            )
        except EngineClosed:
            self._open.discard(request.id)
            recorder.ended(request.id, "failed", ReasonCode.FAILED_DEVICE)

    def _emit(self, message: ToGateway) -> None:
        recorder = self._recorder
        if recorder is None:
            return
        if isinstance(message, Admitted):
            recorder.admitted(message.request_id)
        elif isinstance(message, Delta):
            # The tokens were counted at the step. Some of them complete no text.
            recorder.output(message.request_id, 0, message.text)
        elif isinstance(message, Finished):
            self._open.discard(message.request_id)
            recorder.ended(message.request_id, "finished", message.finish_reason)
        elif isinstance(message, Failed):
            self._open.discard(message.request_id)
            recorder.ended(message.request_id, _outcome(message), message.reason or message.code)


class _Tap:
    """Passes everything on to the backend, and tells the recorder what happened there.

    It also hides the end tokens, so every reply reaches its limit.
    """

    def __init__(self, backend: ModelBackend, shapes: Mapping[str, RowShape]) -> None:
        self._backend = backend
        self._shapes = shapes
        self._groups: dict[GroupId, dict[str, RowShape]] = {}
        self._recorder: Recorder | None = None

    def use(self, info: ModelInfo) -> None:
        self._geometry = info.geometry

    def start(self, clock: BenchClock, recorder: Recorder) -> None:
        self._backend = charged(self._backend, clock)
        self._recorder = recorder

    def __getattr__(self, name: str) -> Any:
        return getattr(self._backend, name)

    def tokenizer(self) -> Tokenizer:
        return cast(Tokenizer, _NoEnd(self._backend.tokenizer()))

    def measure(self) -> BackendMemory:
        memory = self._backend.measure()
        if self._recorder is not None:
            self._recorder.memory(memory)
        return memory

    def create_group(self, group: GroupId) -> None:
        self._watched(lambda: self._backend.create_group(group))
        self._groups[group] = {}

    def add_row(self, group: GroupId, row: RowSpec) -> None:
        self._watched(lambda: self._backend.add_row(group, row))
        self._groups[group][row.request_id] = self._shapes[row.request_id]
        self._layout()

    def step(self, group: GroupId, chunk_tokens: int) -> StepResult:
        result = self._watched(lambda: self._backend.step(group, chunk_tokens))
        assert self._recorder is not None
        finished = False
        for row in result.rows:
            if row.prompt_consumed:
                self._recorder.first_chunk(row.request_id)
            if row.tokens:
                self._recorder.output(row.request_id, len(row.tokens), "")
            if row.finish is not None:
                del self._groups[group][row.request_id]
                finished = True
        if finished:
            self._layout()
        return result

    def remove_rows(self, group: GroupId, rows: Sequence[str]) -> None:
        self._watched(lambda: self._backend.remove_rows(group, rows))
        for id in rows:
            self._groups[group].pop(id, None)
        self._layout()

    def destroy_group(self, group: GroupId) -> None:
        if self._groups.pop(group, None):
            self._layout()
        self._watched(lambda: self._backend.destroy_group(group))

    def _watched[T](self, work: Callable[[], T]) -> T:
        try:
            return work()
        except AllocationFailed:
            if self._recorder is not None:
                self._recorder.allocation_failed()
            raise

    def _layout(self) -> None:
        if self._recorder is not None:
            shapes = [GroupShape(tuple(rows.values())) for rows in self._groups.values()]
            dense = self._geometry.layout == "dense"
            self._recorder.layout(shapes, self._geometry.block_tokens, dense)


class _NoEnd:
    def __init__(self, tokenizer: Tokenizer) -> None:
        self._tokenizer = tokenizer

    end_token_ids: frozenset[int] = frozenset()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._tokenizer, name)


class _EngineClock:
    """Benchmark time for the engine. It stands still until the replay starts."""

    def __init__(self) -> None:
        self._clock: BenchClock | None = None

    def follow(self, clock: BenchClock) -> None:
        self._clock = clock

    def monotonic(self) -> float:
        return 0.0 if self._clock is None else self._clock.now()

    async def sleep(self, seconds: float) -> None:
        raise NotImplementedError("the benchmark drives the engine one tick at a time")


class ScriptedPlatform:
    """A healthy machine. Pressure is delivered to the engine by the replay."""

    pressure_source: Literal["native", "estimated"] = "native"

    def __init__(self, clock: _EngineClock, devices: Sequence[PoolCapacity]) -> None:
        self._clock = clock
        total = psutil.virtual_memory().total
        self._pool = (
            PoolCapacity(HOST, "host", total)
            if devices
            else PoolCapacity(UNIFIED, "unified", total)
        )

    def pools(self) -> Sequence[PoolCapacity]:
        return (self._pool,)

    def pressure_marks(self) -> PressureMarks:
        return PressureMarks()

    def read_memory(self) -> MemoryReading:
        return MemoryReading(self._clock.monotonic(), None, {self._pool.id: self._pool.total})

    async def pressure_events(self) -> AsyncIterator[PressureEvent]:
        no_events: tuple[PressureEvent, ...] = ()
        for event in no_events:
            yield event

    def paths(self) -> AppPaths:
        raise NotImplementedError

    def write_private(self, path: Path, data: bytes) -> None:
        raise NotImplementedError

    def is_private(self, path: Path) -> bool:
        raise NotImplementedError

    def stop_process(self, pid: int, grace_s: float) -> None:
        raise NotImplementedError


def _shape(request: TraceRequest) -> RowShape:
    return RowShape(request.prompt_tokens, request.max_output_tokens)


def _outcome(message: Failed) -> Outcome:
    match message.reason:
        case (
            ReasonCode.CANCELED_CLIENT | ReasonCode.CANCELED_PRESSURE | ReasonCode.CANCELED_SHUTDOWN
        ):
            return "canceled"
        case ReasonCode.EXPIRED:
            return "expired"
        case ReasonCode.FAILED_DEVICE | ReasonCode.FAILED_WORKER:
            return "failed"
        case _:
            return "rejected"
