"""Real memory use under mixed work. The final test keeps the recorded values."""

import time
from collections.abc import Callable

import psutil
from e2e.clients import Json
from e2e.service import LONG_TASK, REPLY_S, Installation, Service, StartService, words

SAMPLE_S = 0.1


def pools(status: Json, field: str) -> dict[str, int]:
    return {pool["id"]: pool[field] for pool in status["pools"] if pool[field] is not None}


def highest(samples: list[Json], field: str) -> dict[str, int]:
    found: dict[str, int] = {}
    for sample in samples:
        for id, value in pools(sample, field).items():
            found[id] = max(found.get(id, 0), value)
    return found


def test_mem_03_memory_stays_in_the_budget_and_is_given_back(
    start: StartService,
    installation: Installation,
    operator: str,
    review: str,
    chat: str,
    editor: str,
    record_property: Callable[[str, object], None],
) -> None:
    # Waiting is fine here. Only the memory counts.
    service: Service = start({"queue_timeout_s": {"interactive": 900, "normal": 900}}, step_s=0.02)
    # One request first, so that the idle level includes what the first use allocates for good.
    assert service.stream(chat, "hello", 8).wait_end(REPLY_S).complete
    idle = service.wait_status(operator, lambda s: not any(pools(s, "reserved").values()), "idle")
    swap = psutil.swap_memory().used

    work = [service.stream(review, f"{words(8100, seed=1)} {LONG_TASK}", 256)]
    work += [service.stream(chat, f"{words(2000, seed=i)} {LONG_TASK}", 256) for i in range(2)]
    work += [service.stream(editor, words(512, seed=i), 64) for i in range(4)]
    samples = []
    deadline = time.monotonic() + REPLY_S
    while any(stream.is_alive() for stream in work) and time.monotonic() < deadline:
        samples.append(service.status(operator))
        time.sleep(SAMPLE_S)
    assert all(stream.wait_end(REPLY_S).complete for stream in work)
    after = service.wait_status(
        operator, lambda s: not any(pools(s, "reserved").values()), "release of all memory"
    )

    budget, peak = pools(idle, "budget"), highest(samples, "in_use")
    record_property("budget_bytes", budget)
    record_property("idle_bytes", pools(idle, "in_use"))
    record_property("highest_in_use_bytes", peak)
    record_property("highest_reserved_bytes", highest(samples, "reserved"))
    record_property("after_bytes", pools(after, "in_use"))
    record_property("samples", len(samples))
    record_property("swap_growth_bytes", psutil.swap_memory().used - swap)
    assert peak and any(highest(samples, "reserved").values()), "the work was seen"
    for id, value in peak.items():
        assert value <= budget[id], f"{id} was above its budget"
    assert not after["requests"] and not after["groups"]
