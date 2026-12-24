"""The control: strict arrival order and one dense group, with the same memory checks.

It never reorders, never separates classes and never looks at padding. The oldest request
starts as soon as a row is free and the memory formula allows it. Until then nobody else does.
"""

from collections import deque
from collections.abc import Callable, Mapping
from contextlib import suppress
from dataclasses import dataclass, field

from engine_app.contracts.backend import (
    BackendMemory,
    IncrementalDetokenizer,
    ModelBackend,
    ModelInfo,
    RowProgress,
    RowSpec,
)
from engine_app.contracts.enums import PressureLevel, ReasonCode
from engine_app.contracts.errors import (
    AllocationFailed,
    BackendError,
    CapacityExceeded,
    ErrorCode,
    UnknownGroup,
)
from engine_app.contracts.memory import (
    Bytes,
    GroupShape,
    MemoryModel,
    Operation,
    PoolFacts,
    PoolId,
    RowShape,
    UncalibratedShape,
)
from engine_app.contracts.requests import Limits, ModelRef
from engine_app.engine.calibration import warm_up
from engine_app.memory import LayoutMemoryModel

from ..calibration import describe
from ..target import Recorder, Schedule, Setting, build_prompt, digest_prompts
from ..timing import BenchClock, charged
from ..trace import Trace, TraceEvent, TraceRequest

SAMPLE_EVERY_STEPS = 16


@dataclass(slots=True)
class _Active:
    shape: RowShape
    text: IncrementalDetokenizer = field(repr=False)


class FifoTarget:
    def __init__(
        self,
        backend: ModelBackend,
        model: ModelRef,
        budgets: Bytes,
        memory_model: Callable[[ModelInfo], MemoryModel],
        limits: Limits | None = None,
        warm_up: bool = False,
    ) -> None:
        self._backend = backend
        self._model = model
        self._budgets = budgets
        self._make_memory = memory_model
        self._limits = limits or Limits()
        self._warm_up = warm_up

    def prepare(self, trace: Trace) -> None:
        backend = self._backend
        self._info = info = backend.load(self._model, self._budgets)
        self._memory = self._make_memory(info)
        self._max_rows = min(self._limits.max_active, backend.capabilities().max_rows_per_group)
        self._tokenizer = backend.tokenizer()
        self._schedule = Schedule(trace)
        self._prompts = {r.id: build_prompt(r, self._tokenizer.render) for r in trace.requests}
        self._digest = digest_prompts(self._prompts)
        if self._warm_up:
            warm_up(backend, next(iter(self._prompts.values())), self._limits.chunk_tokens)
        self._baseline = backend.measure().active

    @property
    def prompt_digest(self) -> str:
        return self._digest

    def settings(self) -> Mapping[str, Setting]:
        budgets = {f"budget_bytes.{pool}": size for pool, size in sorted(self._budgets.items())}
        memory = self._memory
        prices = describe(memory.calibration) if isinstance(memory, LayoutMemoryModel) else {}
        return {
            "max_active": self._max_rows,
            "chunk_tokens": self._limits.chunk_tokens,
            "queue_requests": self._limits.queue_requests,
            **budgets,
            **prices,
        }

    def run(self, clock: BenchClock, recorder: Recorder) -> None:
        self._clock = clock
        self._recorder = recorder
        self._timed = charged(self._backend, clock)
        self._waiting: deque[TraceRequest] = deque()
        self._active: dict[str, _Active] = {}
        self._group = 0
        self._steps = 0
        self._level = PressureLevel.NORMAL
        self._lost = False
        self._sample()
        while True:
            try:
                wake = self._turn()
            except BackendError:
                self._lose_device()
                continue
            if wake is None:
                break
            clock.wait_until(wake)
        if not self._lost:
            self._sample()

    def close(self) -> None:
        self._backend.close()

    def _turn(self) -> float | None:
        """Work until there is nothing to do. Return when to continue, or None at the end."""
        while True:
            now = self._clock.now()
            for item in self._schedule.due(now):
                if isinstance(item, TraceEvent):
                    self._event(item)
                else:
                    self._submit(item)
            self._expire(now)
            self._admit()
            if self._active and self._level is not PressureLevel.UNKNOWN:
                self._step()
                continue
            times = [self._expires_at(r) for r in self._waiting]
            if self._schedule.next_at is not None:
                times.append(self._schedule.next_at)
            return min(times, default=None)

    # Arrivals and events

    def _submit(self, request: TraceRequest) -> None:
        self._recorder.submitted(request.id)
        if self._lost:
            self._recorder.ended(request.id, "failed", ReasonCode.FAILED_DEVICE)
        elif reason := self._refusal(request):
            self._recorder.ended(request.id, "rejected", reason)
        else:
            self._waiting.append(request)

    def _refusal(self, request: TraceRequest) -> str | None:
        limits, shape = self._limits, _shape(request)
        if self._level is PressureLevel.CRITICAL:
            return ErrorCode.CRITICAL_PRESSURE
        if shape.positions > self._info.context_tokens:
            return ReasonCode.REJECT_CONTEXT
        idle = {pool: 0 for pool in self._baseline}
        if not self._fits(GroupShape(), shape, self._facts(self._baseline, idle)):
            return ReasonCode.REJECT_BUDGET
        same_client = sum(r.client == request.client for r in self._waiting)
        tokens = sum(r.prompt_tokens for r in self._waiting) + request.prompt_tokens
        if (
            len(self._waiting) >= limits.queue_requests
            or same_client >= limits.queue_requests_per_client
            or tokens > limits.queue_prompt_tokens
        ):
            return ReasonCode.REJECT_QUEUE_FULL
        return None

    def _event(self, event: TraceEvent) -> None:
        if event.kind == "cancel" and event.request is not None:
            self._cancel(event.request, ReasonCode.CANCELED_CLIENT)
        elif event.level is not None and not self._lost:
            self._level = event.level
            if event.level in (PressureLevel.CONSTRAINED, PressureLevel.CRITICAL):
                self._backend.release_unused()
            if event.level is PressureLevel.CRITICAL and self._active:
                # Simulated pressure cannot be relieved, so one signal costs one victim.
                self._cancel(next(reversed(self._active)), ReasonCode.CANCELED_PRESSURE)

    def _cancel(self, id: str, reason: ReasonCode) -> None:
        if id in self._active:
            self._backend.synchronize()
            self._backend.remove_rows(self._group, [id])
            self._leave([id])
        elif all(r.id != id for r in self._waiting):
            return
        self._waiting = deque(r for r in self._waiting if r.id != id)
        self._recorder.ended(id, "canceled", reason)

    def _expires_at(self, request: TraceRequest) -> float:
        return (request.at_s or 0.0) + self._limits.queue_timeout_s[request.service_class]

    def _expire(self, now: float) -> None:
        for request in [r for r in self._waiting if self._expires_at(r) <= now]:
            self._waiting.remove(request)
            self._recorder.ended(request.id, "expired", ReasonCode.EXPIRED)

    # Admission

    def _admit(self) -> None:
        while (
            self._waiting
            and self._level is PressureLevel.NORMAL
            and len(self._active) < self._max_rows
        ):
            request = self._waiting[0]
            before, shape = self._group_shape(), _shape(request)
            if not self._fits(before, shape, self._measured_facts()):
                self._backend.release_unused()
                if not self._fits(before, shape, self._measured_facts()):
                    return
            self._waiting.popleft()
            self._start(request, shape)

    def _start(self, request: TraceRequest, shape: RowShape) -> None:
        row = RowSpec(request.id, self._prompts[request.id], request.max_output_tokens)
        self._active[request.id] = _Active(shape, self._tokenizer.detokenizer())
        try:
            if len(self._active) == 1:
                self._group += 1
                self._backend.create_group(self._group)
            self._backend.add_row(self._group, row)
        except AllocationFailed:
            self._recorder.allocation_failed()
            self._lose_group()
        except CapacityExceeded:
            self._recorder.ended(request.id, "failed", "capacity_exceeded")
            self._leave([request.id])
        else:
            self._recorder.admitted(request.id)
            self._layout()

    def _fits(self, before: GroupShape, row: RowShape, facts: Mapping[PoolId, PoolFacts]) -> bool:
        """PRD section 7, with the costliest operation the larger group can meet."""
        after = GroupShape((*before.rows, row))
        chunk = self._limits.chunk_tokens
        operations = [
            Operation("join", before, after, chunk),
            Operation("prefill", after, after, chunk),
            Operation("finish_prefill", after, after, chunk),
            Operation("decode", after, after, chunk),
            Operation("remove", after, before, chunk),
        ]
        worst: dict[PoolId, int] = {}
        try:
            for operation in operations:
                for pool, size in self._memory.transient(operation).items():
                    worst[pool] = max(worst.get(pool, 0), size)
        except UncalibratedShape:
            return False
        peak = self._memory.projected_peak(facts, self._memory.reserved(after), worst)
        return all(size <= facts[pool].budget for pool, size in peak.items())

    def _facts(self, in_use: Bytes, live: Bytes) -> dict[PoolId, PoolFacts]:
        facts = {
            pool: PoolFacts(
                budget=self._budgets[pool],
                baseline=self._baseline.get(pool, 0),
                in_use=size,
                live_cache=live.get(pool, 0),
            )
            for pool, size in in_use.items()
        }
        if (cells := self._info.cells_pool) is not None:
            used = live.get(cells.id, 0)
            facts[cells.id] = PoolFacts(cells.budget, 0, used, used)
        return facts

    def _measured_facts(self) -> dict[PoolId, PoolFacts]:
        memory = self._sample()
        in_use = {pool: size + memory.pooled.get(pool, 0) for pool, size in memory.active.items()}
        return self._facts(in_use, memory.live_cache)

    # Running

    def _step(self) -> None:
        constrained = self._level is not PressureLevel.NORMAL
        limits = self._limits
        chunk = limits.constrained_chunk_tokens if constrained else limits.chunk_tokens
        self._steps += 1
        try:
            result = self._timed.step(self._group, chunk)
        except AllocationFailed:
            self._recorder.allocation_failed()
            self._lose_group()
            return
        for row in result.rows:
            self._report(row)
        if finished := [r.request_id for r in result.rows if r.finish is not None]:
            self._leave(finished)
        if self._steps % SAMPLE_EVERY_STEPS == 0:
            self._sample()

    def _report(self, row: RowProgress) -> None:
        id, text = row.request_id, self._active[row.request_id].text
        if row.prompt_consumed:
            self._recorder.first_chunk(id)
        if row.tokens:
            self._recorder.output(id, len(row.tokens), "".join(map(text.add, row.tokens)))
        if row.finish is not None:
            self._recorder.output(id, 0, text.finish())
            self._recorder.ended(id, "finished", row.finish)

    def _leave(self, ids: list[str]) -> None:
        """Forget rows the backend no longer holds, and the group with its last row."""
        for id in ids:
            del self._active[id]
        if not self._active:
            self._backend.destroy_group(self._group)
        self._layout()

    def _lose_group(self) -> None:
        for id in self._active:
            self._recorder.ended(id, "failed", ReasonCode.FAILED_DEVICE)
        self._active.clear()
        self._layout()
        with suppress(UnknownGroup):
            self._backend.destroy_group(self._group)

    def _lose_device(self) -> None:
        self._lost = True
        for id in [*self._active, *(r.id for r in self._waiting)]:
            self._recorder.ended(id, "failed", ReasonCode.FAILED_DEVICE)
        self._active.clear()
        self._waiting.clear()

    def _group_shape(self) -> GroupShape:
        return GroupShape(tuple(a.shape for a in self._active.values()))

    def _layout(self) -> None:
        geometry = self._info.geometry
        dense = geometry.layout == "dense"
        self._recorder.layout([self._group_shape()], geometry.block_tokens, dense)

    def _sample(self) -> BackendMemory:
        self._backend.synchronize()
        memory = self._backend.measure()
        self._recorder.memory(memory)
        return memory


def _shape(request: TraceRequest) -> RowShape:
    return RowShape(request.prompt_tokens, request.max_output_tokens)
