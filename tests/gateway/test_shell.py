from collections.abc import AsyncIterator
from pathlib import Path

import httpx
import pytest

from engine_app.contracts.enums import ReasonCode, RequestState, ServiceClass
from engine_app.contracts.errors import ApiError, ErrorCode
from engine_app.contracts.gateway import GatewayContext
from engine_app.contracts.messages import Failed, Submit
from engine_app.contracts.requests import ChatMessage, ModelRef
from engine_app.gateway.deps import Caller, Operator
from engine_app.gateway.factory import create_app
from engine_app.gateway.fake import (
    DEFAULT_KEYS,
    OPERATOR_KEY,
    FakeAuthenticator,
    FakeRegistry,
    FakeWorkerClient,
    fake_context,
)
from engine_app.platforms.fake.clock import FakeClock
from engine_app.worker.fake import Script

MODEL = ModelRef("coder", "fake", Path("x"), "0")


@pytest.fixture
def context() -> GatewayContext:
    return fake_context(FakeClock(), MODEL)


@pytest.fixture
async def client(context: GatewayContext) -> AsyncIterator[httpx.AsyncClient]:
    app = create_app(context)

    @app.get("/test/caller")
    async def caller(who: Caller) -> str:
        return who.client_id

    @app.get("/test/operator")
    async def operator(who: Operator) -> str:
        return who.client_id

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:9000") as http:
        yield http


async def test_health_route_was_discovered(client: httpx.AsyncClient) -> None:
    response = await client.get("/healthz")
    assert response.status_code == 200 and response.json() == {"status": "ok"}


async def test_api_documentation_is_not_public(client: httpx.AsyncClient) -> None:
    for path in ("/docs", "/redoc", "/openapi.json"):
        assert (await client.get(path)).status_code == 404


async def test_caller_and_operator_checks(client: httpx.AsyncClient) -> None:
    async def get(path: str, header: str | None) -> httpx.Response:
        headers = {} if header is None else {"Authorization": header}
        return await client.get(path, headers=headers)

    assert (await get("/test/caller", "Bearer editor-key")).json() == "editor"
    assert (await get("/test/operator", f"Bearer {OPERATOR_KEY}")).status_code == 200
    denied = await get("/test/operator", "Bearer editor-key")
    assert denied.status_code == 403
    assert denied.json()["error"]["code"] == "insufficient_scope"
    for header in (None, "Bearer wrong", "Basic editor-key", "Bearer"):
        response = await get("/test/caller", header)
        assert response.status_code == 401
        assert response.headers["WWW-Authenticate"] == "Bearer"


def submit(request_id: str) -> Submit:
    return Submit(
        request_id=request_id,
        client_id="editor",
        service_class=ServiceClass.INTERACTIVE,
        messages=(ChatMessage("user", "hi"),),
        max_output_tokens=8,
    )


async def test_worker_client_and_registry_follow_a_request(context: GatewayContext) -> None:
    editor = DEFAULT_KEYS["editor-key"]
    record = context.registry.open(editor, "mine", "coder")
    async for event in context.worker.submit(submit(record.id)):
        record = context.registry.record(record.id, event)
    assert record.state is RequestState.COMPLETED and record.completion_tokens == 4
    assert context.registry.find(editor, "mine") == record
    assert context.registry.find(DEFAULT_KEYS[OPERATOR_KEY], record.id) == record
    with pytest.raises(ApiError):
        context.registry.find(DEFAULT_KEYS["chat-key"], "mine")
    with pytest.raises(ApiError):
        context.registry.open(editor, "mine", "coder")
    context.registry.open(DEFAULT_KEYS["chat-key"], "mine", "coder")


async def test_leaving_early_cancels_the_request() -> None:
    worker = FakeWorkerClient(MODEL, lambda _: Script(wait=ReasonCode.WAIT_MEMORY))
    events = worker.submit(submit("a"))
    assert (await anext(events)).type == "queued"
    assert len((await worker.status()).requests) == 1
    await events.aclose()
    assert (await worker.status()).requests == ()


def test_a_client_is_active_until_its_last_key_is_gone() -> None:
    editor = DEFAULT_KEYS["editor-key"]
    keys = FakeAuthenticator({"one": editor, "two": editor})
    del keys.keys["one"]
    assert keys.is_active("editor")
    del keys.keys["two"]
    assert not keys.is_active("editor")


def test_a_new_class_is_noted_until_the_request_ends() -> None:
    registry = FakeRegistry(FakeClock())
    request = registry.open(DEFAULT_KEYS["chat-key"], None, "coder")
    changed = registry.set_class(request.id, ServiceClass.INTERACTIVE)
    assert changed.service_class is ServiceClass.INTERACTIVE
    registry.record(
        request.id, Failed(request_id=request.id, code=ErrorCode.REQUEST_CANCELED, message="")
    )
    ended = registry.set_class(request.id, ServiceClass.BACKGROUND)
    assert ended.service_class is ServiceClass.INTERACTIVE
