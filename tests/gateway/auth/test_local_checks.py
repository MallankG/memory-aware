import asyncio
from collections.abc import AsyncIterator, MutableMapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx
import httpx2
import pytest
from fastapi import FastAPI, Request
from openai import AsyncOpenAI, DefaultAsyncHttpxClient

from engine_app.contracts.errors import ApiError, ErrorCode
from engine_app.contracts.requests import ModelRef
from engine_app.gateway.auth.routes import LocalOnly, PrivateErrors
from engine_app.gateway.deps import Caller
from engine_app.gateway.factory import create_app
from engine_app.gateway.fake import fake_context
from engine_app.platforms.fake.clock import FakeClock

PORT = 9123


@pytest.fixture
def app() -> FastAPI:
    context = fake_context(FakeClock(), ModelRef("coder", "fake", Path("x"), "0"))
    app = create_app(replace(context, port=PORT))

    @app.post("/test/v1/chat/completions")
    async def chat(who: Caller) -> dict[str, Any]:
        message = {"role": "assistant", "content": who.client_id}
        choice = {"index": 0, "finish_reason": "stop", "message": message}
        return {
            "id": "x",
            "object": "chat.completion",
            "created": 0,
            "model": "coder",
            "choices": [choice],
        }

    @app.get("/test/fail")
    async def fail(request: Request) -> None:
        request.state.request_id = "req_7"
        raise ValueError("private")

    @app.get("/test/known")
    async def known() -> None:
        raise ApiError(ErrorCode.QUEUE_FULL, "Full.")

    return app


@pytest.fixture
async def http(app: FastAPI) -> AsyncIterator[httpx.AsyncClient]:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url=f"http://127.0.0.1:{PORT}") as c:
        yield c


@pytest.mark.parametrize("name", ["localhost", "127.0.0.1", "[::1]", "LocalHost"])
async def test_sec_01_local_names_work(http: httpx.AsyncClient, name: str) -> None:
    host = f"{name}:{PORT}"
    assert (await http.get("/healthz", headers={"Host": host})).status_code == 200
    headers = {"Host": host, "Origin": f"http://{name}:{PORT}"}
    assert (await http.get("/healthz", headers=headers)).status_code == 200


@pytest.mark.parametrize(
    "host",
    [
        f"evil.example:{PORT}",
        "localhost",
        "localhost:9000",
        f"localhost.:{PORT}",
        f"localhost.evil.example:{PORT}",
        f"127.0.0.2:{PORT}",
        f"0.0.0.0:{PORT}",
        f"[::]:{PORT}",
        f"localhost:{PORT}@evil.example",
        "",
    ],
)
async def test_sec_01_other_hosts_are_refused(http: httpx.AsyncClient, host: str) -> None:
    for path in ("/healthz", "/no-such-route"):
        response = await http.get(path, headers={"Host": host})
        assert response.status_code == 400
        body = response.json()
        assert body["error"]["code"] == "invalid_request" and body["error"]["param"] == "Host"
        assert set(body) == {"error", "request_id", "retryable"}
        assert "evil" not in response.text


async def test_sec_01_two_hosts_are_refused(http: httpx.AsyncClient) -> None:
    twice = [("Host", f"localhost:{PORT}"), ("Host", "evil.example")]
    assert (await http.get("/healthz", headers=twice)).status_code == 400


@pytest.mark.parametrize(
    "origin",
    [
        "null",
        "",
        "https://evil.example",
        f"http://evil.example:{PORT}",
        "http://localhost",
        "http://localhost:3000",
        f"https://localhost:{PORT}",
        f"http://localhost:{PORT}.evil.example",
        f"http://localhost:{PORT}/",
    ],
)
async def test_sec_01_foreign_pages_are_refused(http: httpx.AsyncClient, origin: str) -> None:
    for method in ("GET", "POST", "OPTIONS"):
        response = await http.request(method, "/healthz", headers={"Origin": origin})
        assert response.status_code == 400 and response.json()["error"]["param"] == "Origin"
        assert not [h for h in response.headers if h.startswith("access-control")]


async def test_sec_01_the_openai_client_works(app: FastAPI) -> None:
    client = AsyncOpenAI(
        api_key="editor-key",
        base_url=f"http://localhost:{PORT}/test/v1",
        http_client=DefaultAsyncHttpxClient(transport=httpx2.ASGITransport(app=app)),
    )
    answer = await client.chat.completions.create(
        model="coder", messages=[{"role": "user", "content": "hi"}]
    )
    assert answer.choices[0].message.content == "editor"


async def test_sec_04_unexpected_errors_use_the_envelope(http: httpx.AsyncClient) -> None:
    response = await http.get("/test/fail")
    assert response.status_code == 500 and "private" not in response.text
    assert response.json()["error"]["code"] == "engine_error"
    assert response.json()["request_id"] == response.headers["X-Request-ID"] == "req_7"
    assert (await http.get("/test/known")).status_code == 429


def scope(kind: str = "http", host: str = f"localhost:{PORT}") -> dict[str, Any]:
    return {"type": kind, "method": "GET", "path": "/", "headers": [(b"host", host.encode())]}


async def test_sec_01_streams_pass_piece_by_piece() -> None:
    sent: asyncio.Queue[MutableMapping[str, Any]] = asyncio.Queue()
    release = asyncio.Event()

    async def app(_: Any, receive: Any, send: Any) -> None:
        assert (await receive())["body"] == b"in"
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"one", "more_body": True})
        await release.wait()
        await send({"type": "http.response.body", "body": b"two"})

    async def receive() -> MutableMapping[str, Any]:
        return {"type": "http.request", "body": b"in"}

    running = asyncio.create_task(LocalOnly(PrivateErrors(app), PORT)(scope(), receive, sent.put))
    assert (await sent.get())["type"] == "http.response.start"
    assert (await sent.get())["body"] == b"one" and not running.done()
    release.set()
    await running
    assert sent.get_nowait()["body"] == b"two"


async def test_sec_01_websockets_are_checked_too() -> None:
    sent: asyncio.Queue[MutableMapping[str, Any]] = asyncio.Queue()

    async def app(*_: Any) -> None:
        raise AssertionError("reached the application")

    async def receive() -> MutableMapping[str, Any]:
        return {"type": "websocket.connect"}

    await LocalOnly(app, PORT)(scope("websocket", "evil.example"), receive, sent.put)
    assert sent.get_nowait()["type"] == "websocket.close"


async def test_sec_01_the_standard_port_may_be_left_out() -> None:
    reached = []

    async def app(*_: Any) -> None:
        reached.append(1)

    async def nothing(*_: Any) -> Any:
        return None

    for host in ("localhost", "localhost:80"):
        await LocalOnly(app, 80)(scope(host=host), nothing, nothing)
    assert len(reached) == 2
