"""A long mixed run of the whole service, and what its memory looks like before and after.

What counts as memory, always with an idle service:

    what the service reports as in use, over all byte pools   (weights, cache, worker process)
  + the resident memory of all its other processes            (gateway, launcher)

Each reading is the median over some time. Just before it, a short simulated warning makes the
worker give back buffers it only keeps for reuse, as real pressure would. The value without that
is recorded as well.

On macOS the first number covers the whole worker process. Where llama.cpp has promised more memory
than its process touched yet, small growth of the process can hide below that promise. So the
resident memory of the workers, seen from outside, is recorded too. It is not part of the sum,
because it leaves out memory of a GPU and memory that the system has compressed.

Pressure is only simulated. The run never takes memory away from the computer, and it ends early
if little is left. It writes one line per minute, and the output of the service has a limit.
"""

import json
import math
import statistics
import time
from collections import Counter
from collections.abc import Callable
from contextlib import suppress
from dataclasses import asdict, dataclass, field
from pathlib import Path
from random import Random
from typing import Any

import httpx
import psutil
from e2e.clients import Json, Stream, raw_request
from e2e.processes import HarnessError
from e2e.service import LONG_TASK, START_S, Installation, Service, words

MOST_REQUESTS = 24
"""At the same time. More would only wait."""
STUCK_S = 3 * 3600.0
"""Far more than the time limit of the queue and the slowest reply together."""
MOST_SILENCE = 5
"""Status requests in a row that may stay without an answer."""
MOST_OUTPUT = 200 * 1024 * 1024
"""Bytes the service may write to its log."""
LEAST_AVAILABLE_PERCENT = 4
"""The service itself stops starting work long before. Three readings below end the run."""
GAP_S = 60.0
"""The run looks at the clocks every second or so. After a longer gap, the computer slept."""
JUMP_S = 5.0
"""Largest difference between the two clocks from one look to the next."""
GAPS = 2.0, 15.0, 60.0
"""Mean time between two requests, in busy, calm and nearly silent times."""


class Ended(Exception):
    """The run cannot count. The message is one plain sentence."""


@dataclass(frozen=True, slots=True)
class Plan:
    """Times in seconds. A short trial shrinks them all, but then it proves nothing."""

    duration: float
    progress: float = 60.0
    settle: float = 60.0
    warning: tuple[float, float] = 1200.0, 30.0
    """How often, and for how long."""
    critical: tuple[float, float] = 7200.0, 10.0
    kill: float = 4 * 3600.0
    phase: float = 900.0
    """Busy, calm and nearly silent times take turns."""
    gaps: tuple[float, ...] = GAPS

    @classmethod
    def of(cls, duration: float) -> "Plan":
        """At least two warnings, one critical moment and one killed worker, however short."""
        if duration >= 12 * 3600:
            return cls(duration)
        return cls(
            duration,
            progress=min(60.0, duration / 10),
            settle=min(60.0, max(3.0, duration / 20)),
            warning=(min(1200.0, duration / 4), min(30.0, max(2.0, duration / 40))),
            critical=(min(7200.0, duration / 2.5), min(10.0, max(1.0, duration / 60))),
            kill=min(4 * 3600.0, duration / 3),
            phase=min(900.0, duration / 9),
            gaps=(0.3, 1.0, 3.0) if duration < 1800 else GAPS,
        )

    @property
    def warm_up(self) -> float:
        return min(600.0, self.duration / 10)

    def kills(self) -> list[float]:
        """Only in the first half, so that the last worker has to last for the other one."""
        most = math.floor(self.duration / 2 / self.kill)
        return [self.kill * (n + 1) for n in range(most)]


class Clocks:
    """Notices sleep and changes of the clock.

    The steady clock of macOS and Linux stops while the computer sleeps, that of Windows goes on.
    So a sleep shows as a difference between the clocks or as a long gap.
    """

    def __init__(
        self,
        steady: Callable[[], float] = time.monotonic,
        wall: Callable[[], float] = time.time,
    ) -> None:
        self._steady, self._wall = steady, wall
        self._last = steady(), wall()

    def check(self) -> None:
        now = self._steady(), self._wall()
        steady, wall = now[0] - self._last[0], now[1] - self._last[1]
        self._last = now
        if max(steady, wall) > GAP_S:
            raise Ended(f"The computer slept or stood still for {max(steady, wall):.0f} seconds.")
        if abs(steady - wall) > JUMP_S:
            raise Ended(f"The clock jumped by {wall - steady:.0f} seconds.")


@dataclass(slots=True)
class Result:
    """What is kept at the end, also of a run that does not count."""

    planned_s: float
    lasted_s: float = 0.0
    """Without warm-up and the readings before and after."""
    problem: str = ""
    before: Json = field(default_factory=dict)
    after: Json = field(default_factory=dict)
    ledger_empty: bool | None = None
    left: Json = field(default_factory=dict)
    """What an idle service still held at the end."""
    sent: dict[str, int] = field(default_factory=dict)
    endings: dict[str, int] = field(default_factory=dict)
    done: dict[str, int] = field(default_factory=dict)
    """Warnings, critical moments, kills, cancels and clients that hung up."""
    highest_in_use: dict[str, int] = field(default_factory=dict)
    highest_over_budget: int = 0
    most_requests: int = 0


@dataclass(slots=True)
class _Request:
    kind: str
    id: str
    key: str
    stream: Stream
    started: float
    cancel_at: float | None


class Endurance:
    def __init__(
        self,
        installation: Installation,
        service: Service,
        keys: dict[str, str],
        operator: str,
        plan: Plan,
        folder: Path,
        seed: int = 23,
    ) -> None:
        self._installation = installation
        self._service = service
        self._keys = keys
        """By the kind of work: editor, chat and review."""
        self._operator = operator
        self._plan = plan
        self._folder = folder
        self._random = Random(seed)
        self._clocks = Clocks()
        self._running: list[_Request] = []
        self._number = 0
        self._low = 0
        self._silent = 0
        self._sent: Counter[str] = Counter()
        self._endings: Counter[str] = Counter()
        self._done: Counter[str] = Counter()
        self.result = Result(plan.duration)

    def run(self) -> Result:
        """The result is written in any case, also after Ctrl-C."""
        try:
            self._run()
        except Ended as problem:
            self.result.problem = str(problem)
        except (AssertionError, httpx.HTTPError) as error:
            # Only the first line. The rest is output of the service.
            text = str(error).split("\n", 1)[0]
            self.result.problem = f"The service stopped working: {text}"
        except KeyboardInterrupt:
            self.result.problem = "The run was interrupted."
            raise
        finally:
            self._installation.set_pressure("normal")
            self.result.sent = dict(self._sent)
            self.result.endings = dict(self._endings)
            self.result.done = dict(self._done)
            text = json.dumps(asdict(self.result), indent=1)
            (self._folder / "result.json").write_text(text + "\n", encoding="utf-8")
        return self.result

    def _run(self) -> None:
        for kind in ("review", "chat", "editor"):
            self._send(kind)
        self._work(self._plan.warm_up, events=False)
        self.result.before = self._read_idle()
        self._sent.clear()
        self._endings.clear()
        begun = time.monotonic()
        try:
            self._work(self._plan.duration, events=True)
        finally:
            self.result.lasted_s = round(time.monotonic() - begun, 1)
        self.result.after = self._read_idle()

    # The load

    def _work(self, duration: float, *, events: bool) -> None:
        plan, begun = self._plan, time.monotonic()
        kills = plan.kills() if events else []
        next_send = next_progress = 0.0
        next_warning, next_critical = plan.warning[0], plan.critical[0]
        calm_at: float | None = None
        while (now := time.monotonic() - begun) < duration:
            self._clocks.check()
            self._collect()
            if now >= next_send:
                if len(self._running) < MOST_REQUESTS:
                    self._send(self._random.choices(("editor", "chat", "review"), (6, 3, 1))[0])
                mean = plan.gaps[int(now / plan.phase) % len(plan.gaps)]
                next_send = now + self._random.expovariate(1 / mean)
            if calm_at is not None and now >= calm_at:
                self._installation.set_pressure("normal")
                calm_at = None
            elif events and calm_at is None and now >= next_critical:
                self._installation.set_pressure("critical")
                self._done["critical"] += 1
                calm_at, next_critical = now + plan.critical[1], now + plan.critical[0]
            elif events and calm_at is None and now >= next_warning:
                self._installation.set_pressure("warning")
                self._done["warning"] += 1
                calm_at, next_warning = now + plan.warning[1], now + plan.warning[0]
            if kills and now >= kills[0] and (workers := self._service.workers()):
                kills.pop(0)
                workers[0].kill()
                self._done["killed"] += 1
            if events and now >= next_progress:
                next_progress = now + plan.progress
                self._note_progress(now)
            time.sleep(min(0.2, plan.gaps[0] / 4))
        self._installation.set_pressure("normal")

    def _send(self, kind: str) -> None:
        random, key = self._random, self._keys[kind]
        self._number += 1
        id = f"endurance-{self._number}"
        tokens, reply = {
            "editor": (random.randrange(50, 700), random.randrange(8, 96)),
            "chat": (random.randrange(20, 2500), random.randrange(64, 512)),
            "review": (random.randrange(4000, 7500), random.randrange(200, 600)),
        }[kind]
        prompt = f"{words(tokens, seed=self._number)} {LONG_TASK}"
        self._sent[kind] += 1
        chance = random.random()
        if chance < 0.05:
            self._hang_up(key, prompt, reply, id)
            return
        now = time.monotonic()
        cancel_at = now + random.uniform(0, 10) if chance < 0.1 else None
        stream = self._service.stream(key, prompt, reply, id=id)
        self._running.append(_Request(kind, id, key, stream, now, cancel_at))

    def _hang_up(self, key: str, prompt: str, reply: int, id: str) -> None:
        self._done["hung_up"] += 1
        with suppress(OSError):  # The service may be restarting. Then it hangs up first.
            client = raw_request(self._service.port, key, self._service.body(prompt, reply), id)
            with client:
                time.sleep(self._random.uniform(0, 1))

    def _collect(self) -> None:
        now = time.monotonic()
        for request in list(self._running):
            if not request.stream.is_alive():
                self._running.remove(request)
                self._endings[_ending(request.stream)] += 1
            elif now - request.started > STUCK_S:
                raise Ended("A request did not end within three hours.")
            elif request.cancel_at is not None and now >= request.cancel_at:
                request.cancel_at = None
                self._done["canceled"] += 1
                headers = {"Authorization": f"Bearer {request.key}"}
                with suppress(httpx.HTTPError):  # Then the reply just goes on.
                    self._service.http.delete(f"/api/requests/{request.id}", headers=headers)

    # What is recorded

    def _note_progress(self, now: float) -> None:
        if self._service.child.exit_code is not None:
            raise Ended("The service ended by itself.")
        if self._service.child.output_bytes() > MOST_OUTPUT:
            raise Ended("The service wrote too much output.")
        available = psutil.virtual_memory()
        self._low = self._low + 1 if 100 - available.percent < LEAST_AVAILABLE_PERCENT else 0
        if self._low >= 3:
            raise Ended("The computer had too little free memory.")
        line: Json = {"at_s": round(now, 1), "available": available.available}
        try:
            response = self._service.get(self._operator, "/api/status")
            self._silent = 0
        except httpx.HTTPError:
            response = None
            self._silent += 1
            if self._silent >= MOST_SILENCE:
                raise Ended("The service did not answer any more.") from None
        if response is not None and response.status_code == 200:
            status = response.json()
            self._note_status(status)
            line |= {
                "in_use": _in_use(status),
                "reserved": _reserved(status),
                "requests": len(status["requests"]),
                "state": status["state"],
                "pressure": status["pressure"],
            }
        workers, others = self._resident()
        line |= {"workers_resident": workers, "other_processes": others}
        line |= {"sent": sum(self._sent.values())}
        line |= {"endings": dict(self._endings), "done": dict(self._done)}
        with (self._folder / "progress.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps(line) + "\n")

    def _note_status(self, status: Json) -> None:
        result = self.result
        result.most_requests = max(result.most_requests, len(status["requests"]))
        budgets = {pool["id"]: pool["budget"] for pool in status["pools"]}
        for id, value in _in_use(status).items():
            result.highest_in_use[id] = max(result.highest_in_use.get(id, 0), value)
            result.highest_over_budget = max(result.highest_over_budget, value - budgets[id])

    def _resident(self) -> tuple[int, int]:
        """Of the workers, and of all other processes of the service."""
        workers = {p.pid for p in self._service.workers()}
        inside = outside = 0
        for process in self._service.child.members():
            with suppress(psutil.Error):
                size = process.memory_info().rss
                if process.pid in workers:
                    inside += size
                else:
                    outside += size
        return inside, outside

    def _read_idle(self) -> Json:
        """Wait until nothing runs, then read the memory twice. See the text at the top."""
        deadline = time.monotonic() + STUCK_S
        while self._running:
            self._clocks.check()
            self._collect()
            if time.monotonic() > deadline:
                raise Ended("A request did not end within three hours.")
            time.sleep(0.2)
        # A request whose client hung up can take a moment longer, and so can a restart.
        try:
            status = self._service.wait_status(self._operator, _is_idle, "idle service", START_S)
        except HarnessError:
            status = self._service.status(self._operator)
            self.result.ledger_empty = False
            self.result.left = _left(status)
            raise Ended("The service still held work after every request had ended.") from None
        with_buffers = self._median()
        self._installation.set_pressure("warning")
        self._wait_pressure("constrained")
        self._installation.set_pressure("normal")
        self._wait_pressure("normal")
        found = self._median()
        status = self._service.status(self._operator)
        self.result.ledger_empty, self.result.left = _is_idle(status), _left(status)
        return {**found, "total_with_reusable_buffers": with_buffers["total"]}

    def _wait_pressure(self, level: str) -> None:
        self._service.wait_status(
            self._operator, lambda s: s["pressure"] == level, f"{level} pressure", 120.0
        )

    def _median(self) -> Json:
        pools: list[dict[str, int]] = []
        resident: list[tuple[int, int]] = []
        for _ in range(12):
            self._clocks.check()
            pools.append(_in_use(self._service.status(self._operator)))
            resident.append(self._resident())
            time.sleep(self._plan.settle / 12)
        in_use = {id: int(statistics.median(p[id] for p in pools)) for id in pools[0]}
        workers, others = (int(statistics.median(r[i] for r in resident)) for i in (0, 1))
        return {
            "pools": in_use,
            "other_processes": others,
            "total": sum(in_use.values()) + others,
            "workers_resident": workers,
        }


def _in_use(status: Json) -> dict[str, int]:
    """Cells are not bytes of their own. They lie inside the memory of the worker."""
    return {
        pool["id"]: pool["in_use"]
        for pool in status["pools"]
        if pool["kind"] != "cells" and pool["in_use"] is not None
    }


def _reserved(status: Json) -> dict[str, int]:
    return {pool["id"]: pool["reserved"] for pool in status["pools"]}


def _left(status: Json) -> Json:
    return {
        "reserved": _reserved(status),
        "requests": len(status["requests"]),
        "groups": len(status["groups"]),
    }


def _is_idle(status: Json) -> bool:
    left = _left(status)
    ready = status["state"] == "ready" and bool(_in_use(status))
    empty = not any(left["reserved"].values()) and not left["requests"] and not left["groups"]
    return ready and empty


def _ending(stream: Stream) -> str:
    """`completed`, the error code, or `broken` for a reply that ended without a reason."""
    try:
        end: Any = stream.wait_end(1)
    except AssertionError:
        return "broken"
    return "completed" if end.complete else str(end.code or "broken")
