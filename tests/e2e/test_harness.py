"""The harness itself, against `create_app` with the fake context in a real process."""

import sys
import time
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest
from e2e import stand_in
from e2e.clients import Stream, curl, openai_client, raw_request, transcript
from e2e.processes import Child, HarnessError
from e2e.service import SERVICE_EXISTS, Installation, fake_only, free_port, settings_text, words
from openai.types.chat import ChatCompletionMessageParam

from engine_app.cli import wiring
from engine_app.gateway.fake import DEFAULT_KEYS

KEY = next(iter(DEFAULT_KEYS))


@pytest.fixture
def served(tmp_path: Path) -> Iterator[tuple[Child, str]]:
    port = free_port()
    url = f"http://127.0.0.1:{port}"
    child = Child([sys.executable, stand_in.__file__, str(port)], tmp_path / "log")

    def answers() -> bool:
        try:
            return httpx.get(f"{url}/healthz", trust_env=False).status_code == 200
        except httpx.TransportError:
            return False

    try:
        child.wait_until(answers, 60, "an answer")
        yield child, url
    finally:
        child.kill()


def body(text: str, **more: object) -> dict[str, object]:
    return {
        "model": stand_in.ALIAS,
        "messages": [{"role": "user", "content": text}],
        **more,
    }


def test_the_switch_is_on_once_the_service_exists() -> None:
    """Nobody can wire the service and leave the scenarios behind."""
    assert hasattr(wiring, "NotWired") != SERVICE_EXISTS


@pytest.mark.parametrize("how", ["terminate", "interrupt"])
def test_a_server_stops_cleanly_and_leaves_nothing(served: tuple[Child, str], how: str) -> None:
    child, _ = served
    assert child.members()
    getattr(child, how)()
    assert child.wait(30) == 0
    child.wait_gone(10)
    assert "stopped cleanly" in child.output()


def test_api_01_the_openai_client_works(served: tuple[Child, str]) -> None:
    _, url = served
    client = openai_client(url, KEY)
    messages: list[ChatCompletionMessageParam] = [{"role": "user", "content": "hello"}]
    whole = client.chat.completions.create(model=stand_in.ALIAS, messages=messages)
    parts = client.chat.completions.create(model=stand_in.ALIAS, messages=messages, stream=True)
    text = "".join(p.choices[0].delta.content or "" for p in parts if p.choices)
    assert text == whole.choices[0].message.content == "Hello, world."
    assert [m.id for m in client.models.list()] == [stand_in.ALIAS]


def test_api_01_curl_works(served: tuple[Child, str]) -> None:
    _, url = served
    result = transcript(
        curl(url, KEY, "/v1/chat/completions", body("hello", stream=True)).splitlines()
    )
    assert result.complete and result.text == "Hello, world." and result.finish == "stop"


def test_a_stream_can_be_followed_while_it_runs(served: tuple[Child, str]) -> None:
    _, url = served
    stream = Stream(url, KEY, body("hello"), {})
    assert stream.wait_text(10).text
    result = stream.wait_end(10)
    assert result.complete and result.ended_at >= result.text_at[0]


def test_api_04_a_failure_is_not_a_complete_reply(served: tuple[Child, str]) -> None:
    _, url = served
    result = Stream(url, KEY, body(stand_in.BREAK), {}).wait_end(10)
    assert result.code == "engine_error" and result.text and not result.complete


def test_api_03_an_error_status_keeps_its_code(served: tuple[Child, str]) -> None:
    _, url = served
    result = Stream(url, "wrong", body("hello"), {}).wait_end(10)
    assert result.status == 401 and result.code == "invalid_key"


def test_a_killed_server_is_noticed(served: tuple[Child, str]) -> None:
    child, _ = served
    for process in child.members():
        process.kill()
    with pytest.raises(HarnessError, match="before: never"):
        child.wait_until(lambda: False, 10, "never")


STUBBORN = """
import signal, subprocess, sys, time
for name in ("SIGTERM", "SIGINT", "SIGBREAK"):
    if hasattr(signal, name):
        signal.signal(getattr(signal, name), signal.SIG_IGN)
if len(sys.argv) > 1:
    options = {} if sys.platform == "win32" else {"start_new_session": True}
    subprocess.Popen([sys.executable, "-c", sys.argv[1]], **options)
    if sys.argv[2] == "leave":
        raise SystemExit
print("up", flush=True)
time.sleep(600)
"""


def test_orphans_in_another_group_are_found_and_killed(tmp_path: Path) -> None:
    child = Child([sys.executable, "-c", STUBBORN, STUBBORN, "leave"], tmp_path / "log")
    try:
        assert child.wait(30) == 0
        with pytest.raises(HarnessError, match="left processes behind"):
            child.wait_gone(0.2)
    finally:
        child.kill()
    assert not child.members()


def test_a_program_that_ignores_signals_runs_into_the_limit(tmp_path: Path) -> None:
    child = Child([sys.executable, "-c", STUBBORN, STUBBORN, "stay"], tmp_path / "log")
    try:
        child.wait_until(lambda: child.output().count("up") == 2, 30, "both started")
        child.terminate()
        begun = time.monotonic()
        with pytest.raises(HarnessError, match="still running"):
            child.wait(0.5)
        assert time.monotonic() - begun < 5
    finally:
        child.kill()
    assert not child.members()
    child.kill()


def test_settings_follow_the_format_of_the_prd() -> None:
    import tomllib

    settings = {"budget": 3072, "limits": {"max_active": 2}, "queue_timeout_s": {"normal": 1.5}}
    assert tomllib.loads(settings_text(settings)) == settings


@fake_only
def test_commands_run_on_the_simulated_machine(tmp_path: Path) -> None:
    """The one command that needs nothing from the other packages."""
    installation = Installation(tmp_path)
    _, child = installation.attempt("doctor")
    for name in ("System", "Port", "Memory", "Memory pressure", "Private files"):
        assert f"ok       {name}: " in child.printed(), child.output()
    installation.set_pressure("critical")
    _, child = installation.attempt("doctor")
    assert "Memory pressure: the system reports critical memory pressure" in child.printed()


def test_a_raw_request_can_hang_up(served: tuple[Child, str]) -> None:
    child, url = served
    with raw_request(int(url.rpartition(":")[2]), KEY, body("hello"), "raw-1") as client:
        assert client.recv(12) == b"HTTP/1.1 200"
    assert child.exit_code is None


@fake_only
def test_prompts_have_about_the_size_that_was_asked_for() -> None:
    assert 0.9 * 8192 < len(words(8192)) < 1.1 * 8192
    assert words(512, 1) != words(512, 2)
