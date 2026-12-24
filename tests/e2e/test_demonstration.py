"""The demonstration of PRD section 13, step by step."""

import time
from itertools import takewhile

import pytest
from e2e.clients import Transcript
from e2e.service import (
    LONG_TASK,
    REAL_MODEL,
    REPLY_S,
    SOON_S,
    Installation,
    Service,
    StartService,
    words,
)

REVIEW = f"Review these words. {words(8100, seed=1)} {LONG_TASK}"
REVIEW_OUTPUT = 600 if REAL_MODEL else 200
"""Simulated steps can take five times as long as asked on a busy test machine."""
RECOVER_S = 60.0


def same_text(alone: Transcript, together: Transcript) -> None:
    """Step 6. The simulated model must agree. A real one may differ, but says where."""
    if alone.text == together.text:
        return
    pairs = zip(alone.text, together.text, strict=False)
    shared = len(list(takewhile(lambda pair: pair[0] == pair[1], pairs)))
    difference = f"the texts differ after {shared} of {len(alone.text)} characters"
    assert REAL_MODEL, difference
    print(f"{difference}. Batch size changes the order of floating point sums.")


def test_demonstration_1_2_3_and_6_all_classes_progress(
    start: StartService, review: str, chat: str, editor: str
) -> None:
    service: Service = start(step_s=0.01)
    alone = service.stream(review, REVIEW, REVIEW_OUTPUT).wait_end(REPLY_S)
    assert alone.complete

    long = service.stream(review, REVIEW, REVIEW_OUTPUT, id="review")
    talk = service.stream(chat, LONG_TASK, 200, id="talk")
    service.wait_request(review, "review", "prefill", timeout_s=REPLY_S)
    asked = time.monotonic()
    answers = [service.stream(editor, words(512, seed=i), 32) for i in range(3)]
    done = [answer.wait_end(REPLY_S) for answer in answers]
    talked, reviewed = talk.wait_end(REPLY_S), long.wait_end(REPLY_S)

    assert all(result.complete for result in (*done, talked, reviewed))
    first = min(result.text_at[0] for result in done)
    print(f"first answer after {first - asked:.2f} s, review ended after ", end="")
    print(f"{reviewed.ended_at - asked:.2f} s")
    assert first < reviewed.ended_at
    assert talked.text_at[0] < reviewed.ended_at
    same_text(alone, reviewed)


def test_demonstration_4_a_full_queue_explains_itself(
    start: StartService, chat: str, editor: str
) -> None:
    service: Service = start({"limits": {"max_active": 1, "queue_requests": 2}})
    running = service.stream(chat, LONG_TASK, 4000, id="running")
    running.wait_text(REPLY_S)
    waiting = [service.stream(chat, "hello", 8, id=f"waiting-{i}") for i in range(2)]
    for stream in waiting:
        assert stream.wait_comment("reason=wait_", SOON_S).status == 200
    found = service.wait_request(chat, "waiting-0", "queued")
    assert found["reason"].startswith("wait_") and found["reason_text"]

    refused = service.stream(chat, "hello", 8, queue_events=False).wait_end(SOON_S)
    assert refused.status == 429 and refused.code == "queue_full"
    assert int(refused.headers["retry-after"]) >= 1

    path = "/api/requests/waiting-0"
    assert service.get(editor, path).status_code == 404
    answer = service.http.delete(path, headers={"Authorization": f"Bearer {chat}"})
    assert answer.status_code in (200, 202)
    assert waiting[0].wait_end(SOON_S).code == "request_canceled"
    assert service.request(chat, "waiting-0")["state"] == "canceled"

    service.http.delete("/api/requests/running", headers={"Authorization": f"Bearer {chat}"})
    assert running.wait_end(SOON_S).code == "request_canceled"
    assert waiting[1].wait_end(REPLY_S).complete


@pytest.mark.parametrize("queue_events", [True, False])
def test_demonstration_5_pressure_slows_explains_and_recovers(
    start: StartService,
    installation: Installation,
    operator: str,
    chat: str,
    editor: str,
    queue_events: bool,
) -> None:
    service: Service = start({"queue_timeout_s": {"interactive": 120}})
    running = service.stream(chat, LONG_TASK, 4000)
    running.wait_text(REPLY_S)

    installation.set_pressure("warning")
    service.wait_status(operator, lambda s: s["pressure"] == "constrained", "warning")
    waiting = service.stream(editor, "hello", 8, id="waiting", queue_events=queue_events)
    if queue_events:
        waiting.wait_comment("reason=wait_pressure", SOON_S)
    assert service.wait_request(editor, "waiting", "queued")["reason"] == "wait_pressure"
    assert running.is_alive(), "running work continues under a warning"

    installation.set_pressure("critical")
    service.wait_status(operator, lambda s: s["state"] == "critical", "critical")
    refused = service.stream(editor, "hello", 8, queue_events=False).wait_end(SOON_S)
    assert refused.status == 503 and refused.code == "critical_pressure"
    assert service.http.get("/readyz").status_code == 503

    installation.set_pressure("normal")
    begun = time.monotonic()
    service.wait_status(operator, lambda s: s["state"] == "ready", "recovery", RECOVER_S)
    print(f"recovered {time.monotonic() - begun:.1f} s after the pressure ended")
    assert waiting.wait_end(REPLY_S).complete
