"""What the final test reports beside gate G4, on the real platform of this computer.

Every number is recorded for the report. With the tiny model they only show that this works.
A second installed model is named by ENGINE_E2E_SECOND_MODEL.
"""

import json
import os
import statistics
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from itertools import pairwise
from threading import Event, Thread
from typing import Any

import httpx
import psutil
import pytest
from e2e.clients import Json, Transcript
from e2e.fake_engine import OTHER_ALIAS
from e2e.processes import HarnessError
from e2e.service import (
    CALIBRATE_S,
    LONG_TASK,
    MODEL,
    REAL_MODEL,
    REPLY_S,
    SOON_S,
    START_S,
    Installation,
    Service,
    StartService,
    words,
)
from e2e.test_memory import highest, pools
from e2e.test_several_models import Watch, all_ready

from engine_app.contracts.memory import MIB
from engine_app.gateway.controls.routes import LOWEST_BUDGET_MIB

SECOND = os.environ.get("ENGINE_E2E_SECOND_MODEL") or (None if REAL_MODEL else OTHER_ALIAS)
SCRAPE_S = 1.0
STEP_REPLY = 300 if REAL_MODEL else 200
type Record = Callable[[str, object], None]


def is_idle(status: Json) -> bool:
    return not status["requests"] and not any(pools(status, "reserved").values())


def send(service: Service, operator: str, method: str, path: str, **more: Any) -> httpx.Response:
    headers = {"Authorization": f"Bearer {operator}", **more.pop("headers", {})}
    return service.http.request(method, path, headers=headers, **more)


@contextmanager
def watched(service: Service, operator: str) -> Iterator[list[Json]]:
    watch = Watch(service, operator)
    try:
        yield watch.reports
    finally:
        watch.stop()


def test_scl_01_two_real_models_share_one_budget(
    launch: StartService,
    installation: Installation,
    chat: str,
    operator: str,
    record_property: Record,
) -> None:
    """One worker is killed, the other keeps answering. Then pressure hits both."""
    if SECOND is None:
        pytest.skip("no second model is installed")
    if REAL_MODEL:
        installation.run("calibrate", SECOND, timeout_s=CALIBRATE_S)
    models = [{"alias": MODEL}, {"alias": SECOND}]
    service: Service = launch({"models": models}, alias=None)
    try:
        service.wait_ready()
    except HarnessError:
        if "These models need at least" in service.child.output():
            pytest.skip("both models together do not fit the budget of this computer")
        raise
    service.wait_status(operator, all_ready, "two ready models", START_S)

    with watched(service, operator) as reports:
        streams = {
            alias: service.stream(chat, LONG_TASK, 600, model=alias) for alias in (MODEL, SECOND)
        }
        for stream in streams.values():
            stream.wait_text(REPLY_S)
        killed = service.workers()[0]
        resident, before = killed.memory_info().rss, psutil.virtual_memory().available
        killed.kill()
        killed.wait(SOON_S)
        killed_at, freed = time.monotonic(), psutil.virtual_memory().available - before
        ends = {alias: stream.wait_end(REPLY_S) for alias, stream in streams.items()}
        (lost,) = [alias for alias, end in ends.items() if end.code == "device_unavailable"]
        (other,) = [alias for alias, end in ends.items() if end.complete]
        assert any(at > killed_at for at in ends[other].text_at), "it went on after the kill"
        assert service.stream(chat, "hello", 8, model=other).wait_end(REPLY_S).complete
        service.wait_status(operator, all_ready, "the lost model again", START_S)
        again_s = time.monotonic() - killed_at
        assert service.stream(chat, "hello", 8, model=lost).wait_end(REPLY_S).complete
        waits = _pressure_on_both(service, installation, chat, operator, record_property)
        shown = list(reports)

    peak = highest(shown, "in_use")
    budget = pools(shown[0], "budget")
    record_property("models", [MODEL, SECOND])
    record_property("killed_model", lost)
    record_property("back_after_s", round(again_s, 1))
    record_property("killed_worker_resident_bytes", resident)
    record_property("available_gained_by_the_kill_bytes", freed)
    record_property("budget_bytes", budget)
    record_property("highest_in_use_bytes", peak)
    record_property("victim_waits", waits)
    for report in shown:
        for id, limit in pools(report, "budget").items():
            shares = [worker["share"].get(id, 0) for worker in report["workers"]]
            assert sum(shares) <= limit, f"the shares of {id} are above its budget"
    for id, value in peak.items():
        assert value <= budget[id], f"{id} was above its budget"
    assert service.stop() == 0


def _pressure_on_both(
    service: Service, installation: Installation, chat: str, operator: str, record: Record
) -> list[Json]:
    """Critical pressure while both models write. The second one waits before it cancels."""
    streams = [service.stream(chat, LONG_TASK, 3000, model=alias) for alias in (MODEL, SECOND)]
    for stream in streams:
        stream.wait_text(REPLY_S)
    installation.set_pressure("critical")
    try:
        service.wait_status(operator, lambda s: s["pressure"] == "critical", "critical pressure")
        deadline = time.monotonic() + SOON_S
        while not (waits := victim_waits(service))[-1:] or waits[-1]["what"] != "ended":
            if time.monotonic() > deadline:
                break  # Allowed: nothing has to wait if the pressure ends or one model is idle.
            time.sleep(0.1)
    finally:
        installation.set_pressure("normal")
    ends: list[Transcript] = []
    for stream in streams:
        ends.append(stream.wait_end(REPLY_S))
    record("endings_under_critical_pressure", [end.code or "completed" for end in ends])
    return waits


def victim_waits(service: Service) -> list[Json]:
    """The lines of src/engine_app/engine/wait.py. Each has the available memory at that time."""
    found = []
    for line in service.child.warnings().splitlines():
        _, mark, rest = line.partition("victim wait ")
        what, _, facts = rest.partition(" ")
        if mark and what in ("started", "ended"):
            with suppress(ValueError):  # The last line may not be complete yet.
                found.append({"what": what, **json.loads(facts)})
    return found


def test_ops_02_a_lower_budget_holds_during_a_long_review(
    start: StartService, review: str, operator: str, record_property: Record
) -> None:
    service: Service = start(step_s=0.02)
    stream = service.stream(review, f"{words(8100, seed=1)} {LONG_TASK}", 256, id="review")
    service.wait_request(review, "review", "prefill", timeout_s=REPLY_S)
    # During a long step the service answers with an older report. One from before the review shows
    # too little memory, and a budget made from it is refused.
    status = service.wait_status(
        operator, lambda s: any(pools(s, "reserved").values()), "the review's memory", REPLY_S
    )
    pool = next(p for p in status["pools"] if p["id"] in ("unified", "gpu:0"))
    # As low as the service itself says is safe now, and a little more for its next steps. A tiny
    # model needs less than the lowest budget that the service accepts.
    lower = max(-(-pool["projected_peak"] // MIB) + 32, LOWEST_BUDGET_MIB)
    old = pool["budget"] // MIB
    if lower >= old:
        pytest.skip("the review needs the whole budget of this computer, so nothing can be lowered")
    change = {"generation": status["generation"], "budget_mib": {pool["id"]: lower}}
    answer = send(service, operator, "PUT", "/api/settings", json={"mode": "apply", **change})
    assert answer.status_code == 200 and answer.json()["applied"], answer.text
    with watched(service, operator) as reports:
        end = stream.wait_end(REPLY_S)
        service.wait_status(operator, is_idle, "idle service")
        peak = highest(reports, "in_use")[pool["id"]]
        samples = len(reports)
    record_property("budget_before_mib", old)
    record_property("budget_after_mib", lower)
    record_property("highest_in_use_after_mib", round(peak / MIB, 1))
    record_property("samples", samples)
    assert end.complete, "the review went on"
    assert peak <= lower * MIB, "memory was above the new budget"


def test_ops_01_a_paused_reply_has_the_same_text(
    start: StartService, chat: str, operator: str, record_property: Record
) -> None:
    service: Service = start(step_s=0.02)
    prompt, tokens = f"{words(200)} {LONG_TASK}", STEP_REPLY
    plain = service.stream(chat, prompt, tokens).wait_end(REPLY_S)
    assert plain.complete
    service.wait_status(operator, is_idle, "idle service")

    stream = service.stream(chat, prompt, tokens)
    stream.wait_text(REPLY_S)
    (group,) = service.status(operator)["groups"]
    path = f"/api/groups/{group['id']}"
    match = {"If-Match": str(group["version"])}
    assert send(service, operator, "POST", f"{path}/pause", headers=match).status_code == 200
    paused_at = time.monotonic()
    time.sleep(1)  # What was written before the pause has arrived by now.
    written = len(stream.result.text)
    time.sleep(2)
    assert len(stream.result.text) == written, "a paused reply must not go on"
    assert stream.is_alive(), "the reply was too short to be paused"
    (group,) = service.status(operator)["groups"]
    assert group["paused"]
    match = {"If-Match": str(group["version"])}
    assert send(service, operator, "POST", f"{path}/resume", headers=match).status_code == 200
    paused_s = time.monotonic() - paused_at
    end = stream.wait_end(REPLY_S)
    record_property("paused_s", round(paused_s, 1))
    record_property("characters", len(plain.text))
    record_property("characters_before_the_pause", written)
    record_property("same_text", end.text == plain.text)
    assert end.complete and end.text == plain.text


def test_obs_01_step_times_with_and_without_a_scrape(
    start: StartService, chat: str, operator: str, record_property: Record
) -> None:
    """The time between two pieces of text is that of one step, as a client sees it."""
    service: Service = start()
    service.stream(chat, "hello", 8).wait_end(REPLY_S)
    gaps: dict[str, list[float]] = {"without": [], "with": []}
    scrapes: list[float] = []
    # Taking turns, so that a slow change of the computer hits both alike.
    for name in ("without", "with", "with", "without"):
        end = Event()
        reader = Thread(target=_scrape, args=(service, operator, end, scrapes), daemon=True)
        if name == "with":
            reader.start()
        try:
            streams = [
                service.stream(chat, f"{words(100, seed=i)} {LONG_TASK}", STEP_REPLY)
                for i in range(4)
            ]
            replies = [stream.wait_end(REPLY_S) for stream in streams]
        finally:
            end.set()
            if name == "with":
                reader.join(SOON_S)
        for reply in replies:
            assert reply.complete
            at = reply.text_at
            gaps[name] += [b - a for a, b in pairwise(at)]
    for name, values in gaps.items():
        ordered = sorted(values)
        assert ordered, "no text was seen"
        record_property(
            f"step_ms_{name}_scrape",
            {
                "count": len(ordered),
                "p50": round(statistics.median(ordered) * 1000, 2),
                "p99": round(ordered[max(0, -(-len(ordered) * 99 // 100) - 1)] * 1000, 2),
                "max": round(ordered[-1] * 1000, 2),
            },
        )
    assert scrapes, "nothing was scraped"
    record_property("scrapes", len(scrapes))
    record_property("scrape_ms_p50", round(statistics.median(scrapes) * 1000, 2))


def _scrape(service: Service, operator: str, end: Event, took: list[float]) -> None:
    headers = {"Authorization": f"Bearer {operator}"}
    with httpx.Client(base_url=service.url, trust_env=False, timeout=30) as client:
        while True:
            began = time.monotonic()
            if client.get("/metrics", headers=headers).status_code == 200:
                took.append(time.monotonic() - began)
            if end.wait(SCRAPE_S):
                return
