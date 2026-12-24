"""A worker the test steers, a client that can stall or leave, and a real local server."""

import asyncio
import json
import socket
from collections.abc import AsyncGenerator, AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any

import uvicorn

from engine_app.contracts.enums import FinishReason, ReasonCode, WorkerState
from engine_app.contracts.gateway import GatewayContext
from engine_app.contracts.messages import (
    Admitted,
    Control,
    Delta,
    Failed,
    Finished,
    Queued,
    Reply,
    RequestEvent,
    Submit,
)
from engine_app.contracts.platform import Clock
from engine_app.contracts.requests import ModelRef, Usage
from engine_app.contracts.status import StatusReport
from engine_app.gateway.factory import create_app
from engine_app.gateway.fake import fake_context
from engine_app.platforms.fake.clock import FakeClock

MODEL = ModelRef("coder", "fake", Path("x"), "0")
MARKER = "zebra-marker"
PATH = "/v1/chat/completions"


def body(**extra: object) -> dict[str, Any]:
    return {"model": "coder", "messages": [{"role": "user", "content": MARKER}], **extra}


class SteeredWorker:
    """Sends only what the test says, and notes how each request ended."""

    def __init__(self) -> None:
        self.state = WorkerState.READY
        self.models: Sequence[str] = ["coder"]
        self.submitted: list[Submit] = []
        self.canceled: list[tuple[str, ReasonCode]] = []
        self.closed: list[str] = []
        self.error: Exception | None = None
        self.changed = asyncio.Event()
        self._queues: dict[str, asyncio.Queue[RequestEvent | None]] = {}

    def _queue(self, request_id: str) -> asyncio.Queue[RequestEvent | None]:
        return self._queues.setdefault(request_id, asyncio.Queue())

    async def submit(self, request: Submit) -> AsyncGenerator[RequestEvent]:
        self.submitted.append(request)
        self.changed.set()
        try:
            if self.error is not None:
                raise self.error
            while (event := await self._queue(request.request_id).get()) is not None:
                yield event
        finally:
            self.closed.append(request.request_id)
            self.changed.set()

    async def cancel(self, request_id: str, reason: ReasonCode) -> None:
        self.canceled.append((request_id, reason))

    async def status(self) -> StatusReport:
        raise NotImplementedError

    async def control(self, command: Control) -> Reply:
        raise NotImplementedError

    async def next_submit(self, count: int = 1) -> Submit:
        while len(self.submitted) < count:
            self.changed.clear()
            await self.changed.wait()
        return self.submitted[count - 1]

    async def until_closed(self, request_id: str) -> None:
        while request_id not in self.closed:
            self.changed.clear()
            await self.changed.wait()

    def queued(self, rid: str, reason: ReasonCode | None = None) -> None:
        self._queue(rid).put_nowait(Queued(request_id=rid, prompt_tokens=3, reason=reason))

    def admitted(self, rid: str) -> None:
        reason = ReasonCode.ADMITTED_NEW_GROUP
        self._queue(rid).put_nowait(Admitted(request_id=rid, prompt_tokens=3, reason=reason))

    def delta(self, rid: str, text: str, count: int = 1) -> None:
        # model_construct lets a test send text that a real pipe could not carry.
        self._queue(rid).put_nowait(
            Delta.model_construct(request_id=rid, text=text, completion_tokens=count)
        )

    def finished(self, rid: str, count: int = 1) -> None:
        self._queue(rid).put_nowait(
            Finished(request_id=rid, finish_reason=FinishReason.STOP, usage=Usage(3, count))
        )

    def failed(self, event: Failed) -> None:
        self._queue(event.request_id).put_nowait(event)

    def vanish(self, rid: str) -> None:
        self._queue(rid).put_nowait(None)


def steered(clock: Clock | None = None) -> tuple[SteeredWorker, GatewayContext]:
    worker = SteeredWorker()
    return worker, replace(fake_context(clock or FakeClock(), MODEL), worker=worker)


class Call:
    """One request made directly to the application, with full control of the connection."""

    def __init__(
        self,
        app: Any,
        payload: object = None,
        *,
        chunks: Sequence[bytes] | None = None,
        headers: Mapping[str, str] | None = None,
        key: str = "editor-key",
        path: str = PATH,
        method: str = "POST",
    ) -> None:
        self.incoming: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self.body_reads = 0
        self.status: int | None = None
        self.headers: dict[str, str] = {}
        self.body = b""
        self.complete = False
        self.reading = asyncio.Event()
        """Clear it to make the client stop reading."""
        self.reading.set()
        self.changed = asyncio.Event()
        if chunks is None and payload is not None:
            chunks = [json.dumps(payload).encode()]
        for index, chunk in enumerate(chunks or ()):
            more = index < len(chunks or ()) - 1
            self.send_body(chunk, more=more)
        given = {"host": "127.0.0.1:9000", "authorization": f"Bearer {key}", **(headers or {})}
        scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1",
            "method": method,
            "scheme": "http",
            "path": path,
            "raw_path": path.encode(),
            "query_string": b"",
            "root_path": "",
            "headers": [(k.lower().encode(), v.encode("latin-1")) for k, v in given.items()],
            "client": ("127.0.0.1", 1),
            "server": ("127.0.0.1", 9000),
        }
        self.task = asyncio.create_task(app(scope, self._receive, self._send))

    def send_body(self, chunk: bytes, *, more: bool) -> None:
        self.incoming.put_nowait({"type": "http.request", "body": chunk, "more_body": more})

    def leave(self) -> None:
        self.incoming.put_nowait({"type": "http.disconnect"})

    async def _receive(self) -> dict[str, Any]:
        self.body_reads += 1
        self.changed.set()
        return await self.incoming.get()

    async def _send(self, message: dict[str, Any]) -> None:
        await self.reading.wait()
        if message["type"] == "http.response.start":
            self.status = message["status"]
            self.headers = {k.decode(): v.decode() for k, v in message["headers"]}
        else:
            self.body += message["body"]
            self.complete = not message.get("more_body", False)
        self.changed.set()

    async def until(self, text: bytes) -> None:
        while text not in self.body:
            assert not self.task.done(), f"the reply ended without {text!r}: {self.status}"
            self.changed.clear()
            await self.changed.wait()

    async def until_reading_body(self) -> None:
        while not self.body_reads:
            self.changed.clear()
            await self.changed.wait()

    async def done(self) -> "Call":
        await asyncio.wait_for(self.task, 10)
        return self

    def json(self) -> Any:
        return json.loads(self.body)

    @property
    def error(self) -> Any:
        return self.json()["error"]


def events(raw: bytes) -> list[Any]:
    """Data frames of a stream. [DONE] stays text."""
    frames = [f[6:] for f in raw.decode("ascii").split("\n\n") if f.startswith("data: ")]
    return [f if f == "[DONE]" else json.loads(f) for f in frames]


def text_of(frames: Sequence[Any]) -> str:
    return "".join(
        choice["delta"].get("content", "")
        for frame in frames
        if frame != "[DONE]" and "choices" in frame
        for choice in frame["choices"]
    )


@asynccontextmanager
async def serve(context: GatewayContext) -> AsyncIterator[str]:
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    # Requests are refused unless they name the real port.
    context = replace(context, port=listener.getsockname()[1])
    server = uvicorn.Server(
        uvicorn.Config(create_app(context), log_level="warning", lifespan="off")
    )
    task = asyncio.create_task(server.serve(sockets=[listener]))
    while not server.started:
        assert not task.done()
        await asyncio.sleep(0.01)
    try:
        yield f"http://127.0.0.1:{listener.getsockname()[1]}"
    finally:
        server.should_exit = True
        await asyncio.wait_for(task, 10)
