"""Gate G2: starting, stopping, losing parts, and keeping prompts private."""

import time
from pathlib import Path

import pytest
from e2e import fake_engine
from e2e.clients import raw_request
from e2e.service import (
    LONG_TASK,
    MODEL,
    REPLY_S,
    SOON_S,
    START_S,
    STOP_S,
    Installation,
    Service,
    StartService,
    fake_only,
)

RESTART_S = START_S + 10


def refused(installation: Installation, *arguments: str) -> str:
    """The output of a command that must fail with a message and leave nothing behind."""
    code, child = installation.attempt(*arguments, timeout_s=START_S)
    assert code == 2, child.output()
    assert "Traceback" not in child.output()
    assert str(installation.home) not in child.output()
    return child.output()


def test_an_unknown_model_or_setting_is_a_clear_failure(
    installation: Installation, tmp_path: Path
) -> None:
    refused(installation, "serve", "unknown")
    file = tmp_path / "settings.toml"
    assert "does not exist" in refused(installation, "serve", MODEL, "--config", str(file))
    file.write_text("colour = 1\n")
    assert "colour" in refused(installation, "serve", MODEL, "--config", str(file))


def test_mem_06_a_budget_out_of_range_names_the_range(installation: Installation) -> None:
    for command in ("serve", "calibrate"):
        assert "1,024 to " in refused(installation, command, MODEL, "--budget", "1023")


@fake_only
def test_mem_07_a_model_larger_than_the_budget_is_refused(
    installation: Installation,
) -> None:
    text = refused(installation, "serve", MODEL, "--budget", "1024")
    assert "needs about" in text and "The budget is 1,024 MiB" in text


@fake_only
def test_serving_needs_measurements_and_every_alias_shares_them(tmp_path: Path) -> None:
    installation = Installation(tmp_path)
    assert "Run: engine calibrate fake" in refused(installation, "serve", MODEL)
    installation.calibrate()
    service = Service(installation, alias=fake_engine.OTHER_ALIAS)
    try:
        service.wait_ready()
    finally:
        service.close()


@pytest.mark.parametrize("how", ["terminate", "interrupt"])
def test_stopping_ends_running_work_and_leaves_nothing(
    start: StartService, chat: str, how: str
) -> None:
    service: Service = start({"shutdown_grace_s": 1})
    stream = service.stream(chat, LONG_TASK, 4000)
    stream.wait_text(REPLY_S)
    getattr(service.child, how)()
    result = stream.wait_end(STOP_S)
    assert not result.done and result.error is not None
    assert service.child.wait(STOP_S) == 0
    service.child.wait_gone(SOON_S)


def test_a_short_reply_finishes_during_the_grace_period(start: StartService, chat: str) -> None:
    service: Service = start()
    stream = service.stream(chat, LONG_TASK, 200)
    stream.wait_text(REPLY_S)
    assert service.stop() == 0
    assert stream.wait_end(SOON_S).complete


def test_prs_04_a_killed_worker_is_reported_and_replaced(start: StartService, chat: str) -> None:
    service: Service = start()
    stream = service.stream(chat, LONG_TASK, 4000, id="lost")
    stream.wait_text(REPLY_S)
    service.worker().kill()
    result = stream.wait_end(SOON_S)
    assert result.code == "device_unavailable" and not result.done
    assert service.request(chat, "lost")["reason"] == "failed_worker"
    service.child.wait_until(service.is_ready, RESTART_S, "ready again")
    assert service.stream(chat, "hello", 8).wait_end(REPLY_S).complete


def test_prs_05_a_lost_pressure_signal_is_shown_and_slows_down(
    start: StartService, installation: Installation, chat: str, operator: str
) -> None:
    service: Service = start()
    installation.set_pressure("stop")
    service.wait_status(operator, lambda s: "pressure" in s["missing_sensors"], "missing signal")
    # The report names the lost signal at once. The engine reacts with its next reading.
    service.wait_status(operator, lambda s: s["pressure"] == "constrained", "slowing down")
    waiting = service.stream(chat, "hello", 8)
    waiting.wait_comment("reason=wait_pressure", SOON_S)
    installation.set_pressure("normal")
    assert waiting.wait_end(REPLY_S + 60).complete


@fake_only
def test_api_05_a_client_that_does_not_read_is_dropped(
    start: StartService, chat: str, editor: str
) -> None:
    # Small limits, because the buffers of the operating system come first.
    service: Service = start({"intake": {"stream_events": 4, "stream_bytes": 1024}}, step_s=0)
    with raw_request(service.port, chat, service.body(LONG_TASK, 30_000), "stalled"):
        found = service.wait_request(chat, "stalled", "canceled", "completed", timeout_s=REPLY_S)
        assert service.stream(editor, "hello", 8).wait_end(REPLY_S).complete
        assert found["reason"] == "canceled_slow_consumer"


def test_sec_04_no_prompt_reply_or_key_in_any_output_or_file(
    start: StartService, installation: Installation, chat: str
) -> None:
    service: Service = start()
    marker = f"marker-{time.time_ns()}"
    replies = [
        service.stream(chat, f"Repeat: {marker}", 64, id="private").wait_end(REPLY_S).text,
        service.post(chat, service.body(marker, 64)).json()["choices"][0]["message"]["content"],
    ]
    service.post(chat, {**service.body(marker), marker: 1})
    service.post(chat, service.body(marker, temperature=9))
    service.http.get(f"/{marker}")
    stream = service.stream(chat, f"{marker} {LONG_TASK}", 4000)
    stream.wait_text(REPLY_S)
    service.worker().kill()
    replies.append(stream.wait_end(SOON_S).text)
    service.child.wait_until(service.is_ready, RESTART_S, "ready again")
    assert service.stop() == 0

    private = [marker, *(r[:40] for r in replies if len(r) >= 40), *installation.keys]
    # What `engine key create` prints is the key itself, and that is its purpose.
    files = [f for f in installation.folder.rglob("*") if f.is_file() and "-key." not in f.name]
    files += [f for f in installation.home.rglob("*") if f.is_file() and "models" not in f.parts]
    assert len(files) > 3, "logs, settings, keys and measurements"
    for file in files:
        data = file.read_bytes()
        assert not [p for p in private if p.encode() in data], f"private text in {file.name}"
