"""TEST ONLY. An engine on the fake backend, platform and clock, driven one tick at a time."""

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace

from engine import simple_policy

from engine_app.backends.fake.backend import FAKE_MODEL, FakeBackend, FakeConfig
from engine_app.backends.fake.memory_model import FakeMemoryModel
from engine_app.contracts.backend import (
    BackendMemory,
    GroupId,
    ModelInfo,
    RowSpec,
    StepResult,
)
from engine_app.contracts.enums import PressureLevel, ServiceClass, WorkerState
from engine_app.contracts.memory import (
    MIB,
    UNIFIED,
    Bytes,
    GroupShape,
    MemoryModel,
    Operation,
    PoolFacts,
    PoolId,
    RowShape,
)
from engine_app.contracts.messages import (
    Admitted,
    Delta,
    Failed,
    Finished,
    Queued,
    State,
    ToGateway,
)
from engine_app.contracts.platform import PressureEvent
from engine_app.contracts.policy import Policy
from engine_app.contracts.requests import Limits
from engine_app.engine import Engine, EngineRequest, LearningModel, Ledger
from engine_app.platforms.fake.clock import FakeClock
from engine_app.platforms.fake.platform import FakePlatform

type Event = Queued | Admitted | Delta | Finished | Failed


@dataclass(eq=False)
class Row:
    group: GroupId
    shape: RowShape
    ending: bool = False


class SimpleLedger:
    """TEST ONLY. Charges whole groups and fails loudly when used in the wrong order."""

    def __init__(self, model: MemoryModel, log: list[str]) -> None:
        self.rows: list[Row] = []
        self._model = model
        self._log = log

    def reserve(self, group_id: GroupId, request_id: str, shape: RowShape) -> Row:
        self._log.append(f"reserve {group_id}")
        self.rows.append(row := Row(group_id, shape))
        return row

    def begin_release(self, row: Row) -> bool:
        first = row in self.rows and not row.ending
        row.ending = True
        return first

    def finish_release(self, row: Row) -> bool:
        assert row.ending and row in self.rows, "released twice, or before it ended"
        self._log.append(f"release {row.group}")
        self.rows.remove(row)
        return True

    def groups(self) -> set[GroupId]:
        return {row.group for row in self.rows}

    def reserved(self) -> Bytes:
        result: dict[PoolId, int] = {}
        for group in self.groups():
            shape = GroupShape(tuple(row.shape for row in self.rows if row.group == group))
            for pool, size in self._model.reserved(shape).items():
                result[pool] = result.get(pool, 0) + size
        return result


@dataclass(frozen=True)
class Seen:
    model: "SimpleModel"


@dataclass(frozen=True)
class SimpleModel(FakeMemoryModel):
    """TEST ONLY. One temporary size for everything, raised by any larger measurement."""

    seen: list[tuple[Operation, Bytes]] = field(default_factory=list)
    """Every measurement, shared by all corrected copies."""

    def observe(
        self,
        op: Operation,
        facts: Mapping[PoolId, PoolFacts],
        reserved: Bytes,
        before: BackendMemory,
        after: BackendMemory,
    ) -> Seen:
        temporary = {
            pool: peak - max(before.active[pool], after.active[pool])
            for pool, peak in after.peak.items()
        }
        self.seen.append((op, temporary))
        highest = max(self.transient_bytes, *temporary.values())
        return Seen(replace(self, transient_bytes=highest))


class LoggingBackend(FakeBackend):
    """Notes the order of calls. `faults_on` raises once when a call is made."""

    def __init__(self, config: FakeConfig | None, log: list[str]) -> None:
        super().__init__(config)
        self.log = log
        self.faults_on: dict[str, Exception] = {}
        self.groups: set[GroupId] = set()

    def _note(self, call: str, group: GroupId) -> None:
        self.log.append(f"{call} {group}")
        if (fault := self.faults_on.pop(call, None)) is not None:
            raise fault

    def create_group(self, group: GroupId) -> None:
        self._note("create", group)
        super().create_group(group)
        self.groups.add(group)

    def add_row(self, group: GroupId, row: RowSpec) -> None:
        self._note("add", group)
        super().add_row(group, row)

    def step(self, group: GroupId, chunk_tokens: int) -> StepResult:
        self.log.append(f"step {group} {chunk_tokens}")
        return super().step(group, chunk_tokens)

    def remove_rows(self, group: GroupId, rows: Sequence[str]) -> None:
        self._note("remove", group)
        super().remove_rows(group, rows)

    def destroy_group(self, group: GroupId) -> None:
        self._note("destroy", group)
        super().destroy_group(group)
        self.groups.discard(group)

    def release_unused(self) -> None:
        self.log.append("release_unused")
        super().release_unused()

    def pooled(self) -> int:
        return self._pooled

    def peek(self) -> BackendMemory:
        """Read memory without restarting the peak."""
        peak = self._peak
        memory = self.measure()
        self._peak = peak
        return memory


@dataclass
class Harness:
    config: FakeConfig | None = None
    budget: Bytes = field(default_factory=lambda: {UNIFIED: 8192 * MIB})
    limits: Limits = field(default_factory=Limits)
    policy: Policy = simple_policy
    loaded: bool = True
    victim_order: int = 0

    def __post_init__(self) -> None:
        self.log: list[str] = []
        self.events: list[ToGateway] = []
        self.clock = FakeClock()
        self.platform = FakePlatform(clock=self.clock)
        self.backend = LoggingBackend(self.config, self.log)
        self.native = PressureLevel.NORMAL
        self.heartbeat = True
        self.engine = Engine(
            backend=self.backend,
            platform=self.platform,
            clock=self.clock,
            policy=self.policy,
            memory=self._memory,
            budgets=self.budget,
            emit=self._emit,
            limits=self.limits,
        )
        if self.loaded:
            self.engine.load(FAKE_MODEL, victim_order=self.victim_order)
            self.idle = self.backend.peek().active

    def _memory(self, info: ModelInfo) -> tuple[LearningModel, Ledger]:
        self.seen: list[tuple[Operation, Bytes]] = []
        model = SimpleModel(info.geometry, seen=self.seen)
        self.ledger = SimpleLedger(model, self.log)
        return model, self.ledger

    @property
    def model(self) -> MemoryModel:
        """The model the engine uses now, with its corrections."""
        return self.engine._memory

    @property
    def estimate(self) -> int:
        shape = GroupShape((RowShape(1, 1),))
        return max(self.model.transient(Operation("decode", shape, shape, 1)).values())

    def _emit(self, message: ToGateway) -> None:
        self.events.append(message)

    # Driving

    def submit(
        self,
        name: str,
        prompt: int | str = 10,
        output: int = 5,
        service: ServiceClass = ServiceClass.NORMAL,
        client: str = "client",
        stop: tuple[str, ...] = (),
    ) -> None:
        tokens = tuple(prompt.encode()) if isinstance(prompt, str) else (97,) * prompt
        self.engine.submit(EngineRequest(name, client, service, tokens, output, stop=stop))

    def signal(self, level: PressureLevel) -> None:
        self.native = level
        self.engine.pressure(PressureEvent(self.clock.monotonic(), level))

    async def pass_time(self, seconds: float) -> None:
        """Move the clock, keeping the native heartbeat alive."""
        end = self.clock.monotonic() + seconds
        while self.clock.monotonic() < end:
            await self.clock.advance(min(0.25, end - self.clock.monotonic()))
            if self.heartbeat:
                self.engine.pressure(PressureEvent(self.clock.monotonic(), self.native))

    async def ticks(self, count: int) -> None:
        for _ in range(count):
            wait = self.engine.tick()
            if wait:
                await self.pass_time(wait)

    async def until_idle(self, limit: int = 20_000) -> None:
        for _ in range(limit):
            await self.ticks(1)
            if self.engine.closed or not self.engine.report().requests:
                return
        raise AssertionError("requests never finished")

    # Looking

    def of(self, name: str) -> list[Event]:
        return list(self._requests(name))

    def _requests(self, name: str) -> Iterator[Event]:
        for event in self.events:
            if (
                isinstance(event, Queued | Admitted | Delta | Finished | Failed)
                and event.request_id == name
            ):
                yield event

    def text(self, name: str) -> str:
        return "".join(event.text for event in self.of(name) if isinstance(event, Delta))

    def end(self, name: str) -> Finished | Failed:
        """The final event. Fails unless there is exactly one and it is last."""
        events = self.of(name)
        finals = [event for event in events if isinstance(event, Finished | Failed)]
        assert len(finals) == 1, f"{name} has {len(finals)} final events"
        assert events[-1] is finals[0], f"{name} had events after its end"
        return finals[0]

    def failure(self, name: str) -> Failed:
        end = self.end(name)
        assert isinstance(end, Failed)
        return end

    def ended(self, name: str) -> bool:
        return any(isinstance(event, Finished | Failed) for event in self.of(name))

    def worker_states(self) -> list[WorkerState]:
        return [event.state for event in self.events if isinstance(event, State)]

    def states(self) -> Mapping[str, str]:
        return {r.id: r.state.value for r in self.engine.report().requests}

    def assert_baseline(self) -> None:
        """Nothing is reserved, live or remembered."""
        assert self.ledger.rows == []
        assert self.backend.groups == set()
        assert self.engine.report().requests == ()
        assert self.engine.report().groups == ()
        if not self.backend.closed:
            assert self.backend.peek().active == self.idle
