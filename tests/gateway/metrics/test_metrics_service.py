"""Metrics and diagnostics of the real service: HTTP, registry, supervisor and worker process.

Only the machine, the model and the catalog are simulated, by tests/e2e/fake_engine.py.
"""

import json
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from e2e import fake_engine
from e2e.clients import raw_request
from e2e.service import (
    LONG_TASK,
    MODEL,
    REPLY_S,
    SOON_S,
    START_S,
    Installation,
    Service,
    fake_only,
    words,
)
from gateway.chat.chat_harness import Call, body, steered
from gateway.metrics.scenario import Secrets, Series, hidden_forms, parse, value

from engine_app.gateway.factory import create_app
from engine_app.gateway.fake import OPERATOR_KEY
from engine_app.platforms.fake.clock import FakeClock

pytestmark = fake_only
ENDED = "engine_requests_ended_total"


class Running:
    """One service with a client and an operator. The secrets are in it from the start."""

    def __init__(self, folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.secrets = Secrets()
        for name in ("HF_TOKEN", "HOSTNAME", "COMPUTERNAME", "USERNAME", "LOGNAME"):
            monkeypatch.setenv(name, self.secrets(f"environment {name}"))
        self.installation = Installation(folder / self.secrets("user folder"))
        self.installation.calibrate()
        self.client = self.secrets("client name")
        self.key = self.installation.create_key("normal", self.client)
        self.operator = self.installation.operator_key()
        settings = folder / f"{self.secrets('settings file name')}.toml"
        settings.write_text(
            f"# {self.secrets('comment in the settings file')}\n"
            f'model = "{fake_engine.OTHER_ALIAS}"\n[limits]\nmax_active = 5\n'
        )
        # The last --config wins, and the command line wins over the model in the file.
        self.service = Service(self.installation, None, "--config", str(settings))
        self.service.wait_ready()

    def text(self, path: str) -> str:
        response = self.service.get(self.operator, path)
        assert response.status_code == 200, response.text
        return response.text + str(response.headers)

    def scrape(self) -> Series:
        return parse(self.service.get(self.operator, "/metrics").text)

    def export(self) -> Any:
        return self.service.get(self.operator, "/api/diagnostics").json()

    def ended(self) -> Counter[tuple[str, str]]:
        """Final outcomes by outcome and reason, from the metrics."""
        found: Counter[tuple[str, str]] = Counter()
        for (name, labels), count in self.scrape().items():
            if name == ENDED:
                named = dict(labels)
                assert named["class"] == "normal"
                found[named["outcome"], named["reason"]] += int(count)
        return found

    def in_registry(self) -> Counter[tuple[str, str]]:
        """The same from the records that the operator sees."""
        records = self.service.get(self.operator, "/api/requests").json()["requests"]
        return Counter(
            (r["state"], "none" if r["state"] == "completed" else r["reason"]) for r in records
        )

    def cancel(self, key: str, request_id: str) -> None:
        response = self.service.http.delete(
            f"/api/requests/{request_id}", headers={"Authorization": f"Bearer {key}"}
        )
        assert response.status_code in (200, 202), response.text

    def close(self) -> None:
        self.service.close()
        self.installation.close()


@pytest.fixture
def running(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Running]:
    running = Running(tmp_path, monkeypatch)
    try:
        yield running
    finally:
        running.close()


def test_ops_03_every_request_is_counted_once_and_no_secret_appears(running: Running) -> None:
    service, key, secret = running.service, running.key, running.secrets
    replies: list[str] = []

    # Success, as a stream and in one piece.
    prompt = f"Repeat: {secret('prompt')}"
    replies.append(service.stream(key, prompt, 64, id=secret("public ID")).wait_end(REPLY_S).text)
    done = service.post(key, service.body(prompt, 64)).json()
    replies.append(done["choices"][0]["message"]["content"])
    expected = Counter({("completed", "none"): 2})
    assert running.ended() == expected
    found = running.scrape()
    assert value(found, "engine_completion_seconds_count", class_="normal") == 2
    assert value(found, "engine_first_text_seconds_count", class_="normal") == 2
    assert value(found, "engine_completion_tokens_total", class_="normal") == 128

    # Refusals. Bad fields and bad keys never become requests.
    too_long = f"{secret('refused prompt')} {words(40_000)}"
    assert service.post(key, service.body(too_long, 64)).status_code == 422
    assert service.stream(key, too_long, 64, queue_events=False).wait_end(REPLY_S).status == 422
    assert service.post(key, {**service.body("x"), secret("field"): 1}).status_code == 400
    assert service.post(secret("wrong key"), service.body("x")).status_code == 401
    expected["rejected", "reject_context"] = 2
    assert running.ended() == expected
    found = running.scrape()
    for code, times in (("context_exceeded", 2), ("unsupported_field", 1), ("invalid_key", 1)):
        assert value(found, "engine_api_errors_total", code=code) == times

    # The client leaves, from a stream and while it waits for a whole reply.
    with raw_request(service.port, key, service.body(LONG_TASK, 4000), "leaves"):
        service.wait_request(key, "leaves", "decode")
    service.wait_request(key, "leaves", "canceled")
    with pytest.raises(httpx.ReadTimeout):
        service.http.post(
            "/v1/chat/completions",
            json=service.body(LONG_TASK, 4000),
            headers={"Authorization": f"Bearer {key}", "X-Request-ID": "gives-up"},
            timeout=0.5,
        )
    service.wait_request(key, "gives-up", "canceled")
    expected["canceled", "canceled_client"] = 2
    assert running.ended() == expected

    # Canceled through the API, by the owner and by the operator.
    own = service.stream(key, LONG_TASK, 4000, id=secret("own ID"))
    own.wait_text(REPLY_S)
    running.cancel(key, secret.made["own ID"])
    own.wait_end(SOON_S)
    other = service.stream(key, LONG_TASK, 4000, id="other")
    other.wait_text(REPLY_S)
    (active,) = service.status(running.operator)["requests"]
    running.cancel(running.operator, active["id"])
    other.wait_end(SOON_S)
    expected += Counter({("canceled", "canceled_client"): 1, ("canceled", "canceled_operator"): 1})
    assert running.ended() == expected

    # The worker dies. Nothing that was counted is lost or counted again.
    lost = service.stream(key, f"{secret('lost prompt')} {LONG_TASK}", 4000)
    lost.wait_text(REPLY_S)
    before = running.scrape()
    assert value(before, "engine_worker_restarts_total") == 0
    service.worker().kill()
    replies.append(lost.wait_end(SOON_S).text)
    service.child.wait_until(service.is_ready, START_S, "ready again")
    expected["failed", "failed_worker"] = 1
    assert running.ended() == expected
    after = running.scrape()
    assert value(after, "engine_worker_restarts_total") == 1
    assert value(after, "engine_model_state", model=MODEL, state="ready") == 1
    for (name, labels), count in before.items():
        if name.endswith(("_total", "_count", "_bucket")):
            assert after[name, labels] >= count, name

    # The registry of the operator tells the same story.
    assert running.in_registry() == expected
    assert value(after, "engine_requests_received_total", class_="normal") == expected.total()
    export = running.export()
    totals = {(e["outcome"], e["reason"]): e["count"] for e in export["decisions"]["ended"]}
    assert totals == expected
    assert export["worker"] == {"state": "ready", "restarts": 1, "models": 1}

    # The serve command gave the settings to the export.
    assert export["settings"]["service"]["limits"]["max_active"] == 5
    assert "service settings" not in export["not_available"]

    # Nothing private is in either output.
    key_files = [f for f in running.installation.home.rglob("*") if f.is_file() and "key" in f.name]
    verifiers = [text for file in key_files for text in _long_words(file)]
    assert verifiers, "the key store was searched"
    private = [*running.installation.keys, *verifiers]
    # The killed worker may have sent only a letter or two, which any output contains.
    texts = [r[:40] for r in replies if len(r) >= 20]
    assert len(texts) >= 2, "the finished replies are searched"
    whole = [*texts, str(running.installation.home), "rev-1"]
    for path in ("/metrics", "/api/diagnostics"):
        output = running.text(path)
        assert secret.leaks(output) == [], path
        assert not [i for i, text in enumerate(private) if any(hidden_forms(text, output))], path
        assert not [text for text in whole if text in output], path


def _long_words(file: Path) -> list[str]:
    """Key verifiers and salts. Names of fields and clients are shorter."""

    def strings(value: Any) -> Iterator[str]:
        if isinstance(value, dict):
            for item in value.values():
                yield from strings(item)
        elif isinstance(value, list):
            for item in value:
                yield from strings(item)
        elif isinstance(value, str) and len(value) >= 32:
            yield value

    try:
        return list(strings(json.loads(file.read_text(encoding="utf-8"))))
    except ValueError:
        return []


async def test_a_reader_that_is_too_slow_is_counted_once() -> None:
    clock = FakeClock()
    worker, context = steered(clock)
    app = create_app(context)
    call = Call(app, body(stream=True))
    request_id = (await worker.next_submit()).request_id
    worker.admitted(request_id)
    await call.until(b"assistant")
    call.reading.clear()
    for index in range(context.intake.stream_events + 10):
        worker.delta(request_id, f"s{index}", index + 1)
    await worker.until_closed(request_id)
    call.reading.set()
    await call.done()
    await clock.advance(1)
    # The steered worker has no status, and the counters do not need one.
    scrape = await Call(app, path="/metrics", method="GET", key=OPERATOR_KEY).done()
    found = parse(scrape.body.decode())
    ended = {labels: count for (name, labels), count in found.items() if name == ENDED}
    labels = {"class": "interactive", "outcome": "canceled", "reason": "canceled_slow_consumer"}
    assert ended == {tuple(sorted(labels.items())): 1}
