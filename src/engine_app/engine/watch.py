"""Memory and pressure as the engine sees them. Used only on the device thread."""

from collections.abc import Mapping, Sequence
from dataclasses import replace

from engine_app.contracts.backend import BackendMemory, ModelBackend, ModelInfo
from engine_app.contracts.enums import PressureLevel
from engine_app.contracts.memory import Bytes, Pool, PoolCapacity, PoolFacts, PoolId
from engine_app.contracts.platform import Clock, MemoryReading, Platform, PressureEvent
from engine_app.contracts.policy import Policy, PressureInput, PressureState
from engine_app.contracts.status import PoolStatus
from engine_app.memory import memory_in_use

from .wait import VictimWait

READING_INTERVAL_S = 0.25
SENSOR_STALE_S = 2.0


class MemoryWatch:
    def __init__(
        self,
        backend: ModelBackend,
        platform: Platform,
        policy: Policy,
        clock: Clock,
        budgets: Bytes,
        victim_order: int = 0,
    ) -> None:
        self._backend = backend
        self._platform = platform
        self._policy = policy
        self._clock = clock
        self._system = tuple(platform.pools())
        self._pools = self._with_budgets((*self._system, *backend.device_pools()), budgets)
        self._marks = platform.pressure_marks()
        self._cells: Pool | None = None
        self._overhead: dict[PoolId, int] = {}
        """Process memory the backend does not know about, from the last reading."""
        self._baseline: dict[PoolId, int] = {}
        self._percent: dict[PoolId, int] = {}
        self._native: PressureEvent | None = None
        self._urgent = False
        self._allocation_failed = False
        self._trial_admitted = False
        self._relieved_at: float | None = None
        self._victim_order = victim_order
        self._wait: VictimWait | None = None

    @staticmethod
    def _with_budgets(found: Sequence[PoolCapacity], budgets: Bytes) -> tuple[Pool, ...]:
        if {pool.id for pool in found} != set(budgets):
            raise ValueError("every memory pool needs exactly one budget")
        return tuple(Pool(p.id, p.kind, p.total, budgets[p.id]) for p in found)

    @property
    def pools(self) -> tuple[Pool, ...]:
        """Pools whose budget may change. The cells of a model are fixed when it loads."""
        return self._pools

    def set_budgets(self, budgets: Bytes) -> None:
        """Use new budgets from the next check on. Pools that are not named keep theirs."""
        self._pools = tuple(replace(p, budget=budgets.get(p.id, p.budget)) for p in self._pools)

    def start(self, info: ModelInfo) -> None:
        """Record the idle baseline. Call right after the model is loaded."""
        self._cells = info.cells_pool
        if info.geometry.pool not in {p.id for p in (*self._pools, info.cells_pool) if p}:
            raise ValueError("the model keeps its cache in a pool without a budget")
        now = self._clock.monotonic()
        if self._platform.pressure_source == "native":
            # No signal yet. This goes stale by itself if none ever arrives.
            self._native = self._native or PressureEvent(now, PressureLevel.NORMAL)
        self.state = PressureState(since=now)
        self.measure()
        self.release_unused()
        self._read(now)
        self._baseline = {pool.id: self._in_use(pool.id) for pool in self._pools}

    # Measuring

    def measure(self) -> BackendMemory:
        """Device work must be finished first, or its memory would be missed."""
        self._backend.synchronize()
        self.usage = self._backend.measure()
        return self.usage

    def release_unused(self) -> None:
        if self.has_reusable:
            self._backend.release_unused()
            self.measure()

    @property
    def has_reusable(self) -> bool:
        """The library holds freed buffers. They count as in use until they are released."""
        return any(self.usage.pooled.values())

    def refresh(self) -> None:
        """Measure, and update the pressure state when a reading is due.

        Recovery counts readings that are 250 ms apart, so good news waits for its turn.
        Bad news does not.
        """
        self.measure()
        if not self._within_budget():
            self.release_unused()
        now = self._clock.monotonic()
        overrun = self.state.level is PressureLevel.NORMAL and not self._within_budget()
        if now >= self._next_reading or self._urgent or overrun:
            self._read(now)
        self._check_wait()

    @property
    def wait_s(self) -> float:
        """Seconds until the next reading is due, or the wait for a victim ends."""
        if self._urgent:
            return 0.0
        due = self._next_reading
        if self._wait is not None and not self._wait.over:
            due = min(due, self._wait.until)
        return max(0.0, due - self._clock.monotonic())

    @property
    def reading_at(self) -> float:
        return self._reading.at

    def _read(self, now: float) -> None:
        self._reading: MemoryReading = self._platform.read_memory()
        self._next_reading = now + READING_INTERVAL_S
        self._urgent = False
        available = self._reading.available
        complete = all(pool.id in available for pool in self._system)
        self._percent = (
            {p.id: 100 * available[p.id] // p.total for p in self._system} if complete else {}
        )
        if (process := self._reading.process_bytes) is not None:
            known = memory_in_use(self.usage)
            for pool in self._system:
                self._overhead[pool.id] = max(0, process - known.get(pool.id, 0))
        before, own_failure = self.state.level, self._allocation_failed
        self._update()
        turned_critical = (
            self.state.level is PressureLevel.CRITICAL and before is not PressureLevel.CRITICAL
        )
        if self.state.level is not PressureLevel.NORMAL and self.has_reusable:
            self.release_unused()
            if turned_critical:
                self.relieved()
        if turned_critical and not own_failure:
            self._begin_wait()

    def _update(self) -> None:
        native = self._native
        self.state = self._policy.update_pressure(
            self.state,
            PressureInput(
                now=self._clock.monotonic(),
                reading_at=self._reading.at,
                available_percent=self._percent,
                native_level=native.level if native else None,
                native_at=native.at if native else None,
                within_budget=self._within_budget(),
                allocation_failed=self._allocation_failed,
                trial_admitted=self._trial_admitted,
            ),
            self._marks,
        )
        self._allocation_failed = self._trial_admitted = False

    # News that affects pressure

    def native_event(self, event: PressureEvent) -> None:
        if self._platform.pressure_source != "native":
            return
        worse = event.level in (PressureLevel.CONSTRAINED, PressureLevel.CRITICAL)
        self._urgent |= worse and (self._native is None or event.level is not self._native.level)
        self._native = event

    def allocation_failed(self) -> None:
        self._allocation_failed = self._urgent = True
        self._drop_wait("its own allocation failed")

    def trial_admitted(self) -> None:
        """Take a reading before the next decision, once the trial has run its first step."""
        self._trial_admitted = self._urgent = True

    def relieved(self) -> None:
        """Memory was just given back, so older readings no longer justify a victim."""
        now = self._clock.monotonic()
        self._relieved_at = now
        self._next_reading = now + READING_INTERVAL_S

    def victim_canceled(self) -> None:
        """The wait is for the first victim only."""
        self._drop_wait("a victim was canceled")
        self.relieved()

    def may_cancel_victim(self) -> bool:
        """False until pressure has been measured again after the last relief.

        A native critical signal repeats at most once a second. Acting twice on one signal
        would cancel more requests than the event needed.
        """
        if (wait := self._wait) is not None and not (wait.over and self._still_bad(wait)):
            return False
        relieved = self._relieved_at
        if relieved is None or self._clock.monotonic() - relieved >= SENSOR_STALE_S:
            return True
        if self._reading.at < relieved + READING_INTERVAL_S:
            return False
        if any(percent < self._marks.critical for percent in self._percent.values()):
            return True
        native = self._native
        return native is None or native.level is not PressureLevel.CRITICAL or native.at > relieved

    # The wait before the first victim, see docs/adr/0026

    def _begin_wait(self) -> None:
        if self._victim_order and self._why_act_now() is None:
            now = self._clock.monotonic()
            self._wait = VictimWait(self._victim_order, now, self._reading.available)

    def _check_wait(self) -> None:
        if (wait := self._wait) is None:
            return
        now = self._clock.monotonic()
        if self.state.level is not PressureLevel.CRITICAL:
            self._drop_wait("pressure eased")
        elif (why := self._why_act_now()) is not None:
            wait.end(now, why, self._reading.available)
        elif now >= wait.until:
            wait.end(now, "time is up", self._reading.available)

    def _drop_wait(self, why: str) -> None:
        if self._wait is not None:
            self._wait.end(self._clock.monotonic(), why, self._reading.available)
            self._wait = None

    def _why_act_now(self) -> str | None:
        """Why this worker may not leave the first move to another one."""
        if not self._within_budget():
            return "it uses more than its share"
        if not self._percent:
            return "available memory is unknown"
        if self._clock.monotonic() - self._reading.at > SENSOR_STALE_S:
            return "the memory reading is too old"
        if 2 * min(self._percent.values()) < self._marks.critical:
            return "available memory is very low"
        return None

    def _still_bad(self, wait: VictimWait) -> bool:
        """An earlier worker may have acted meanwhile, so only news from after the start counts."""
        low = any(percent < self._marks.critical for percent in self._percent.values())
        if low and self._reading.at > wait.began_at:
            return True
        native = self._native
        return (
            native is not None
            and native.level is PressureLevel.CRITICAL
            and native.at > wait.began_at
        )

    # Views

    def _in_use(self, pool: PoolId) -> int:
        """A in PRD section 7, as `memory_in_use` defines it, between two platform readings."""
        return memory_in_use(self.usage).get(pool, 0) + self._overhead.get(pool, 0)

    def _within_budget(self) -> bool:
        return all(self._in_use(pool.id) <= pool.budget for pool in self._pools)

    def facts(self, reserved: Bytes, *, released: bool = False) -> Mapping[PoolId, PoolFacts]:
        """With `released`, the facts to expect after release_unused()."""
        spare = self.usage.pooled if released else {}
        live = self.usage.live_cache
        # More cache than was promised means that some of it is not inside K. Then L is 0.
        known = {pool: size if size <= reserved.get(pool, 0) else 0 for pool, size in live.items()}
        result = {
            p.id: PoolFacts(
                budget=p.budget,
                baseline=self._baseline[p.id],
                in_use=self._in_use(p.id) - spare.get(p.id, 0),
                live_cache=known.get(p.id, 0),
            )
            for p in self._pools
        }
        if (cells := self._cells) is not None:
            # The supply was allocated at load, so only cells in use count.
            result[cells.id] = PoolFacts(
                cells.budget, 0, live.get(cells.id, 0), known.get(cells.id, 0)
            )
        return result

    def idle_facts(self) -> Mapping[PoolId, PoolFacts]:
        result = {
            p.id: PoolFacts(p.budget, self._baseline[p.id], self._baseline[p.id])
            for p in self._pools
        }
        if self._cells is not None:
            result[self._cells.id] = PoolFacts(self._cells.budget, 0, 0)
        return result

    def missing_sensors(self) -> tuple[str, ...]:
        missing = []
        if not self._percent:
            missing.append("available_memory")
        if self._reading.process_bytes is None:
            missing.append("process_memory")
        native = self._native
        if native is not None and self._clock.monotonic() - native.at > SENSOR_STALE_S:
            missing.append("pressure")
        return tuple(missing)

    def pool_status(self, reserved: Bytes, peak: Bytes) -> tuple[PoolStatus, ...]:
        """`peak` is the projected peak. A pool without one, or without a reading, has none."""
        facts = self.facts(reserved)
        pools = (*self._pools, *((self._cells,) if self._cells else ()))
        return tuple(
            PoolStatus(
                id=pool.id,
                kind=pool.kind,
                total=pool.total,
                budget=pool.budget,
                baseline=facts[pool.id].baseline,
                in_use=facts[pool.id].in_use if self._is_measured(pool.id) else None,
                reserved=reserved.get(pool.id, 0),
                available=self._reading.available.get(pool.id),
                projected_peak=peak.get(pool.id) if self._is_measured(pool.id) else None,
            )
            for pool in pools
        )

    def _is_measured(self, pool: PoolId) -> bool:
        return (
            pool in self.usage.active
            or pool in self.usage.live_cache
            or self._reading.process_bytes is not None
        )
