"""The OpenAI client and raw sockets against a real local server with the fake worker."""

import asyncio
import json
from collections.abc import AsyncIterator, Callable, Iterator
from dataclasses import replace
from typing import Any

import httpx
import httpx2
import openai
import pytest
from gateway.chat.chat_harness import MARKER, MODEL, PATH, body, events, serve, steered, text_of
from openai.types.chat import ChatCompletionMessageParam

from engine_app.contracts.enums import ReasonCode, RequestState
from engine_app.contracts.errors import ErrorCode
from engine_app.contracts.gateway import GatewayContext, RequestRecord
from engine_app.contracts.messages import Submit
from engine_app.contracts.requests import IntakeLimits
from engine_app.gateway.fake import (
    DEFAULT_KEYS,
    OPERATOR_KEY,
    FakeWorkerClient,
    fake_context,
)
from engine_app.platforms.fake.clock import FakeClock
from engine_app.worker.fake import Script

HELLO: list[ChatCompletionMessageParam] = [{"role": "user", "content": "say hello"}]
PIECES = ("H", "é", "日本", "😀", "\u2028", "\x85", "\r\n\n", "data: x", ".")


def script(submit: Submit) -> Script:
    word = submit.messages[-1].content.split()[0]
    return {
        "wait": Script(wait=ReasonCode.WAIT_MEMORY),
        "fail": Script(fail_after=2),
        "full": Script(reject=ErrorCode.QUEUE_FULL),
        "big": Script(reject=ErrorCode.CONTEXT_EXCEEDED),
    }.get(word, Script(pieces=PIECES))


@pytest.fixture
def context() -> GatewayContext:
    return fake_context(FakeClock(), MODEL, script)


@pytest.fixture
async def url(context: GatewayContext) -> AsyncIterator[str]:
    async with serve(context) as address:
        yield address


@pytest.fixture
async def client(url: str) -> AsyncIterator[openai.AsyncOpenAI]:
    async with openai.AsyncOpenAI(base_url=f"{url}/v1", api_key="editor-key", max_retries=0) as api:
        yield api


async def test_api_01_openai_client_gets_the_same_in_both_modes(
    client: openai.AsyncOpenAI,
) -> None:
    whole = await client.chat.completions.create(model="coder", messages=HELLO)
    assert whole.choices[0].message.content == "".join(PIECES)
    assert whole.choices[0].finish_reason == "stop" and whole.usage is not None
    stream = await client.chat.completions.create(
        model="coder", messages=HELLO, stream=True, stream_options={"include_usage": True}
    )
    chunks = [chunk async for chunk in stream]
    text = "".join(c.choices[0].delta.content or "" for c in chunks if c.choices)
    assert text == whole.choices[0].message.content
    assert chunks[0].choices[0].delta.role == "assistant"
    assert chunks[-2].choices[0].finish_reason == "stop"
    assert chunks[-1].choices == [] and chunks[-1].usage == whole.usage
    assert all(c.usage is None for c in chunks[:-1]) and len({c.id for c in chunks}) == 1
    plain = await client.chat.completions.create(model="coder", messages=HELLO, stream=True)
    assert all([c.usage is None and c.choices async for c in plain])


async def test_api_01_blocking_openai_client_and_model_list(url: str) -> None:
    def use() -> tuple[list[str], str]:
        with openai.OpenAI(base_url=f"{url}/v1", api_key="editor-key", max_retries=0) as api:
            names = [model.id for model in api.models.list()]
            with api.chat.completions.stream(model="coder", messages=HELLO) as stream:
                return names, stream.get_final_completion().choices[0].message.content or ""

    assert await asyncio.to_thread(use) == (["coder"], "".join(PIECES))


async def test_api_01_a_reply_can_be_sent_back_as_history(client: openai.AsyncOpenAI) -> None:
    first = await client.chat.completions.create(model="coder", messages=HELLO)
    history: list[Any] = [*HELLO, first.choices[0].message, {"role": "user", "content": "more"}]
    again = await client.chat.completions.create(model="coder", messages=history)
    assert again.choices[0].finish_reason == "stop"


async def test_api_03_openai_client_raises_its_own_errors(
    client: openai.AsyncOpenAI, context: GatewayContext
) -> None:
    async def error(word: str, **extra: Any) -> openai.APIStatusError:
        with pytest.raises(openai.APIStatusError) as caught:
            await client.chat.completions.create(
                messages=[{"role": "user", "content": word}], **{"model": "coder", **extra}
            )
        return caught.value

    full = await error("full")
    assert isinstance(full, openai.RateLimitError) and full.code == "queue_full"
    assert full.response.headers["retry-after"] == "1"
    assert full.request_id == full.response.headers["x-request-id"]
    assert (await error("big")).status_code == 422
    assert isinstance(await error("a", model="other"), openai.NotFoundError)
    assert (await error("a", seed=1)).param == "seed"
    assert isinstance(await error("fail"), openai.InternalServerError)
    bad = client.with_options(api_key="wrong")
    with pytest.raises(openai.AuthenticationError):
        await bad.models.list()


async def test_api_04_openai_client_sees_a_failure_after_partial_text(
    client: openai.AsyncOpenAI,
) -> None:
    stream = await client.chat.completions.create(
        model="coder", messages=[{"role": "user", "content": "fail"}], stream=True
    )
    seen = ""
    with pytest.raises(openai.APIError) as caught:
        async for chunk in stream:
            seen += chunk.choices[0].delta.content or ""
    assert seen == "Hello, " and caught.value.code == "engine_error"


class _Split(httpx2.AsyncByteStream):
    def __init__(self, parts: list[bytes]) -> None:
        self._parts = parts

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for part in self._parts:
            yield part


def _splits(raw: bytes) -> Iterator[list[bytes]]:
    yield [raw[i : i + 1] for i in range(len(raw))]
    for cut in range(1, len(raw)):
        yield [raw[:cut], raw[cut:]]


async def test_api_04_streams_survive_splitting_at_every_byte(url: str) -> None:
    async with httpx.AsyncClient(base_url=url) as http:
        reply = await http.post(
            PATH,
            json=body(stream=True, stream_options={"include_usage": True}),
            headers={"Authorization": "Bearer editor-key"},
        )
    raw = reply.content
    assert raw.isascii() and text_of(events(raw)) == "".join(PIECES)
    # Every piece of an ASCII stream decodes alone, so careless readers are safe as well.
    parts: list[bytes] = []
    headers = {"content-type": reply.headers["content-type"]}
    transport = httpx2.MockTransport(
        lambda _: httpx2.Response(200, headers=headers, stream=_Split(parts))
    )
    async with openai.AsyncOpenAI(
        base_url="http://test/v1", api_key="k", http_client=httpx2.AsyncClient(transport=transport)
    ) as api:
        for parts in _splits(raw):  # noqa: B007
            stream = await api.chat.completions.create(model="coder", messages=HELLO, stream=True)
            chunks = [chunk async for chunk in stream]
            text = "".join(c.choices[0].delta.content or "" for c in chunks if c.choices)
            assert text == "".join(PIECES) and chunks[-1].usage is not None


async def _poll[T](look: Callable[[], T | None]) -> T:
    """A real connection has no event to wait for on this side."""
    async with asyncio.timeout(10):
        while True:
            found = look()
            if found is not None:
                return found
            await asyncio.sleep(0.005)


async def _until_waiting(context: GatewayContext) -> str:
    records = context.registry.list
    return await _poll(
        lambda: next(
            (r.id for r in records(DEFAULT_KEYS[OPERATOR_KEY]) if r.state is RequestState.QUEUED),
            None,
        )
    )


@pytest.mark.parametrize("stream", [False, True])
async def test_api_06_closing_the_connection_cancels_a_waiting_request(
    client: openai.AsyncOpenAI, context: GatewayContext, stream: bool
) -> None:
    async def ask() -> None:
        await client.chat.completions.create(
            model="coder", messages=[{"role": "user", "content": "wait"}], stream=stream
        )

    task = asyncio.create_task(ask())
    rid = await _until_waiting(context)
    assert len((await context.worker.status()).requests) == 1
    task.cancel()

    def ended() -> RequestRecord | None:
        record = context.registry.find(DEFAULT_KEYS[OPERATOR_KEY], rid)
        return record if record.state.is_final else None

    assert (await _poll(ended)).state is RequestState.CANCELED
    worker = context.worker
    assert isinstance(worker, FakeWorkerClient)
    await _poll(lambda: None if worker.worker.waiting else True)


async def test_api_02_queue_events_through_the_real_server(
    url: str, context: GatewayContext
) -> None:
    async with openai.AsyncOpenAI(
        base_url=f"{url}/v1", api_key="editor-key", default_headers={"X-Queue-Events": "1"}
    ) as api:
        # Returns before admission, because the headers come at once.
        stream = await api.chat.completions.create(
            model="coder", messages=[{"role": "user", "content": "wait"}], stream=True
        )
        rid = await _until_waiting(context)
        assert isinstance(context.worker, FakeWorkerClient)
        context.worker.release(rid)
        text = "".join([c.choices[0].delta.content or "" async for c in stream])
    assert text == "Hello, world."


async def test_api_05_an_oversized_upload_still_reads_its_413() -> None:
    small = replace(fake_context(FakeClock(), MODEL), intake=IntakeLimits(body_bytes=1000))
    huge = b" " * (8 * 1024 * 1024)

    async def chunks() -> AsyncIterator[bytes]:
        for start in range(0, len(huge), 65536):
            yield huge[start : start + 65536]

    headers = {"Authorization": "Bearer editor-key"}
    async with serve(small) as url, httpx.AsyncClient(base_url=url, trust_env=False) as http:
        for content in (huge, chunks()):
            reply = await http.post(PATH, content=content, headers=headers)
            assert reply.status_code == 413
            assert reply.json()["error"]["code"] == "body_too_large"


async def test_api_05_a_reader_that_stops_on_a_real_socket_is_canceled() -> None:
    worker, context = steered()
    async with serve(context) as url:
        port = int(url.rpartition(":")[2])
        reader, writer = await asyncio.open_connection("127.0.0.1", port, limit=1024)
        payload = json.dumps(body(stream=True)).encode()
        writer.write(
            f"POST {PATH} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
            f"Authorization: Bearer editor-key\r\nContent-Length: {len(payload)}\r\n\r\n".encode()
            + payload
        )
        rid = (await worker.next_submit()).request_id
        # The client reads nothing. Its system buffers fill first, then ours.
        while rid not in worker.closed:
            worker.delta(rid, "x" * 50_000)
            await asyncio.sleep(0)
        assert worker.canceled == [(rid, ReasonCode.CANCELED_SLOW_CONSUMER)]
        async with openai.AsyncOpenAI(base_url=f"{url}/v1", api_key="chat-key") as api:
            asking = asyncio.create_task(api.chat.completions.create(model="coder", messages=HELLO))
            other = (await worker.next_submit(2)).request_id
            worker.delta(other, "fine")
            worker.finished(other)
            assert (await asking).choices[0].message.content == "fine"
        received = b""
        while b"request_canceled" not in received[-2000:]:
            piece = await asyncio.wait_for(reader.read(65536), 10)
            assert piece, "the connection closed without the error event"
            received += piece
        assert b"[DONE]" not in received
        writer.close()


async def test_sec_04_no_text_reaches_the_logs(
    url: str, caplog: pytest.LogCaptureFixture, capfd: pytest.CaptureFixture[str]
) -> None:
    caplog.set_level("DEBUG")
    async with httpx.AsyncClient(base_url=url, trust_env=False) as http:
        for payload in (body(), body(stream=True), body(model=MARKER), body(n=MARKER)):
            await http.post(PATH, json=payload, headers={"Authorization": "Bearer editor-key"})
    output = capfd.readouterr()
    assert MARKER not in caplog.text + output.out + output.err
