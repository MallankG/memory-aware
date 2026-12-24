"""One chat request from the first body byte to the last reply byte."""

import asyncio
import logging
import time
from collections.abc import Callable
from dataclasses import replace

from fastapi.responses import JSONResponse, Response
from starlette.datastructures import Headers
from starlette.types import Message, Receive, Scope, Send

from engine_app.contracts.enums import ReasonCode, WorkerState
from engine_app.contracts.errors import ApiError, ErrorCode
from engine_app.contracts.gateway import GatewayContext, Principal
from engine_app.contracts.messages import (
    Admitted,
    Delta,
    Failed,
    Finished,
    Queued,
    RequestEvent,
    Submit,
)
from engine_app.contracts.requests import Usage
from engine_app.gateway.chat.intake import (
    ClientGone,
    Intake,
    Slot,
    check_declared_size,
    finish,
    parse_json,
    read_body,
)
from engine_app.gateway.chat.stream import (
    DONE_FRAME,
    SlowConsumer,
    StreamBuffer,
    TextJoiner,
    data_frame,
    queue_frame,
)
from engine_app.gateway.chat.validation import (
    ChatRequest,
    effective_class,
    requested_id,
    validate,
)

QUEUE_COMMENT_S = 15.0
"""Repeat the wait reason this often, so that no timeout closes a waiting connection."""
STALL_S = 30.0
"""After the last frame is ready, how long the client may read nothing before we give up."""

_log = logging.getLogger(__name__)


def _log_unexpected(error: Exception) -> None:
    # Only the type: the text of an unexpected error could quote the prompt.
    _log.error("chat request failed: %s", type(error).__name__)


def _check_state(state: WorkerState) -> None:
    if state.accepts_requests:
        return
    code, message = {
        WorkerState.CRITICAL: (
            ErrorCode.CRITICAL_PRESSURE,
            "Memory is critically low. Try again shortly.",
        ),
        WorkerState.DRAINING: (ErrorCode.DRAINING, "The service is stopping."),
        WorkerState.FAILED: (ErrorCode.DEVICE_UNAVAILABLE, "The model worker is not available."),
    }.get(state, (ErrorCode.LOADING, "The model is still loading."))
    raise ApiError(code, message)


def _usage(usage: Usage) -> dict[str, int]:
    return {
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "total_tokens": usage.prompt_tokens + usage.completion_tokens,
    }


class Exchange(Response):
    """Owns the body, the worker request and the reply, so one place cleans up all of them."""

    def __init__(
        self,
        context: GatewayContext,
        intake: Intake,
        caller: Principal,
        name: str,
        headers: Headers,
    ) -> None:
        super().__init__()
        self._context = context
        self._intake = intake
        self._caller = caller
        self._name = name
        self._request_headers = headers

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        slot: Slot | None = None
        started = False

        async def tracked_send(message: Message) -> None:
            nonlocal started
            started = True
            await send(message)

        try:
            _check_state(self._context.worker.state)
            public_id = requested_id(self._request_headers.getlist("x-request-id"))
            service_class = effective_class(
                self._caller.service_class, self._request_headers.get("x-request-priority")
            )
            limits = self._context.intake
            check_declared_size(self._request_headers, limits.body_bytes)
            slot = self._intake.enter(limits)
            body = await read_body(receive, limits.body_bytes, self._context.clock)
            # The state may have changed while the body arrived.
            _check_state(self._context.worker.state)
            chat = validate(parse_json(body), self._context.worker.models, self._context.profiles)
            del body
            record = self._context.registry.open(
                replace(self._caller, service_class=service_class), public_id, chat.model
            )
            self._name = record.public_id
            submit = Submit(
                request_id=record.id,
                client_id=record.client_id,
                service_class=record.service_class,
                messages=chat.messages,
                max_output_tokens=chat.max_output_tokens,
                sampling=chat.sampling,
                stop=chat.stop,
            )
            run = _Run(self._context, submit, slot)
            if chat.stream:
                events = self._request_headers.get("x-queue-events") == "1"
                await _Stream(run, chat, self._name, events).serve(receive, tracked_send)
                return
            reply = await _complete(run, chat, self._name, receive)
        except ClientGone:
            return
        except ApiError:
            # The application turns it into a reply, as for every other route.
            scope["state"]["request_id"] = self._name
            raise
        except Exception as error:
            _log_unexpected(error)
            if started:
                return
            scope["state"]["request_id"] = self._name
            raise ApiError(ErrorCode.ENGINE_ERROR, "The request failed unexpectedly.") from None
        finally:
            if slot is not None:
                slot.release()
        await reply(scope, receive, send)


type Handler = Callable[[RequestEvent], None]


class _Run:
    """Follows one worker request and keeps its registry record right in every outcome."""

    def __init__(self, context: GatewayContext, submit: Submit, slot: Slot) -> None:
        self.context = context
        self._submit = submit
        self._slot = slot
        self._recorded_end = False

    async def follow(self, handle: Handler) -> None:
        """Pass on every event. The last one is always a single Finished or Failed."""
        source = self.context.worker.submit(self._submit)
        ended = False
        failure = self._failed(ErrorCode.ENGINE_ERROR, "The reply ended unexpectedly.")
        try:
            try:
                async for event in source:
                    # The worker has counted the tokens, so the body no longer waits.
                    self._slot.release()
                    self._record(event)
                    handle(event)
                    ended = isinstance(event, Finished | Failed)
                    if ended:
                        break
                    # Many events may be ready at once. Let the client be served in between.
                    await asyncio.sleep(0)
            except SlowConsumer:
                reason = ReasonCode.CANCELED_SLOW_CONSUMER
                failure = self._failed(
                    ErrorCode.REQUEST_CANCELED, "The client read the reply too slowly.", reason
                )
                self._record(failure)
                # Before closing the source, which would cancel with a less exact reason.
                await self.context.worker.cancel(self._submit.request_id, reason)
            finally:
                close = getattr(source, "aclose", None)
                if close is not None:
                    await close()
        except ApiError as error:
            failure = self._failed(error.code, error.message, None, error.param)
        except Exception as error:
            _log_unexpected(error)
        if not ended:
            self._record(failure)
            handle(failure)

    def abandon(self) -> None:
        """Record that the client left, unless the request already ended."""
        self._record(
            self._failed(
                ErrorCode.REQUEST_CANCELED, "The client disconnected.", ReasonCode.CANCELED_CLIENT
            )
        )

    def _record(self, event: RequestEvent) -> None:
        if not self._recorded_end:
            self._recorded_end = isinstance(event, Finished | Failed)
            self.context.registry.record(self._submit.request_id, event)

    def _failed(
        self,
        code: ErrorCode,
        message: str,
        reason: ReasonCode | None = ReasonCode.FAILED_WORKER,
        param: str | None = None,
    ) -> Failed:
        return Failed(
            request_id=self._submit.request_id,
            code=code,
            message=message,
            reason=reason,
            param=param,
        )


def _error(event: Failed) -> ApiError:
    return ApiError(event.code, event.message, param=event.param)


async def _until_gone(receive: Receive) -> None:
    while (await receive())["type"] != "http.disconnect":
        pass


async def _complete(run: _Run, chat: ChatRequest, name: str, receive: Receive) -> Response:
    joiner = TextJoiner()
    texts: list[str] = []
    ends: list[Finished | Failed] = []

    def handle(event: RequestEvent) -> None:
        if isinstance(event, Delta):
            texts.append(joiner.feed(event.text))
        elif isinstance(event, Finished | Failed):
            ends.append(event)

    following = asyncio.create_task(run.follow(handle))
    gone = asyncio.create_task(_until_gone(receive))
    try:
        await asyncio.wait({following, gone}, return_when=asyncio.FIRST_COMPLETED)
        if not following.done():
            raise ClientGone
        following.result()
    finally:
        run.abandon()
        await finish(following, gone)
    end = ends[0]
    if isinstance(end, Failed):
        raise _error(end)
    choice = {
        "index": 0,
        "message": {"role": "assistant", "content": "".join(texts) + joiner.finish()},
        "logprobs": None,
        "finish_reason": end.finish_reason.value,
    }
    return JSONResponse(
        {
            "id": f"chatcmpl-{name}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": chat.model,
            "choices": [choice],
            "usage": _usage(end.usage),
        },
        headers={"X-Request-ID": name},
    )


class _Stream:
    """Two tasks share a buffer: one follows the worker, the other writes to the client."""

    def __init__(self, run: _Run, chat: ChatRequest, name: str, queue_events: bool) -> None:
        self._run = run
        self._name = name
        self._queue_events = queue_events
        self._include_usage = chat.include_usage
        self._clock = run.context.clock
        limits = run.context.intake
        self._buffer = StreamBuffer(limits.stream_events, limits.stream_bytes)
        self._joiner = TextJoiner()
        self._opened = False
        self._wait_reason: ReasonCode | None = None
        self._refusal: Failed | None = None
        self._head: dict[str, object] = {
            "id": f"chatcmpl-{name}",
            "object": "chat.completion.chunk",
            "created": int(time.time()),
            "model": chat.model,
        }

    async def serve(self, receive: Receive, send: Send) -> None:
        """Raise ApiError if the request failed before any header was sent."""
        following = asyncio.create_task(self._run.follow(self._handle))
        writing = asyncio.create_task(self._write(send))
        reply = asyncio.create_task(self._deliver(following, writing))
        gone = asyncio.create_task(_until_gone(receive))
        reminding = asyncio.create_task(self._remind())
        try:
            await asyncio.wait({reply, gone}, return_when=asyncio.FIRST_COMPLETED)
            if not reply.done():
                raise ClientGone
            reply.result()
        finally:
            self._run.abandon()
            await finish(reply, gone, reminding, following, writing)
        if self._refusal is not None:
            raise _error(self._refusal)

    async def _deliver(self, following: asyncio.Task[None], writing: asyncio.Task[None]) -> None:
        await asyncio.wait({following, writing}, return_when=asyncio.FIRST_COMPLETED)
        while not writing.done():
            # Everything is in the buffer now. Wait only while the client keeps reading.
            sent = self._buffer.sent
            timer = asyncio.create_task(self._clock.sleep(STALL_S))
            try:
                await asyncio.wait({writing, timer}, return_when=asyncio.FIRST_COMPLETED)
            finally:
                await finish(timer)
            if not writing.done() and self._buffer.sent == sent:
                # Leaving the response unfinished makes the server close the connection.
                return
        try:
            writing.result()
        except OSError:
            raise ClientGone from None
        await following

    async def _write(self, send: Send) -> None:
        if not self._queue_events and not await self._buffer.wait():
            return
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [
                    (b"content-type", b"text/event-stream; charset=utf-8"),
                    (b"cache-control", b"no-cache"),
                    (b"x-request-id", self._name.encode("ascii")),
                ],
            }
        )
        while (batch := await self._buffer.take()) is not None:
            await send({"type": "http.response.body", "body": batch, "more_body": True})
        await send({"type": "http.response.body", "body": b"", "more_body": False})

    async def _remind(self) -> None:
        if not self._queue_events:
            return
        while True:
            await self._clock.sleep(QUEUE_COMMENT_S)
            if self._opened or self._buffer.is_closed:
                return
            if self._buffer.is_empty:
                self._buffer.push(queue_frame(self._wait_reason))

    def _handle(self, event: RequestEvent) -> None:
        match event:
            case Queued():
                self._wait_reason = event.reason
                if self._queue_events:
                    self._buffer.push(queue_frame(event.reason))
            case Admitted():
                self._open()
            case Delta():
                self._open()
                text = self._joiner.feed(event.text)
                if text:
                    self._buffer.push(self._chunk({"content": text}))
            case Finished():
                self._buffer.close(*self._last_frames(event))
            case Failed():
                if self._opened or self._queue_events:
                    self._buffer.close(data_frame(_error(event).envelope(self._name)))
                else:
                    self._refusal = event
                    self._buffer.close()

    def _open(self) -> None:
        if not self._opened:
            self._opened = True
            self._buffer.push(self._chunk({"role": "assistant", "content": ""}))

    def _last_frames(self, event: Finished) -> list[bytes]:
        self._open()
        frames = []
        tail = self._joiner.finish()
        if tail:
            frames.append(self._chunk({"content": tail}))
        frames.append(self._chunk({}, event.finish_reason.value))
        if self._include_usage:
            frames.append(data_frame({**self._head, "choices": [], "usage": _usage(event.usage)}))
        return [*frames, DONE_FRAME]

    def _chunk(self, delta: dict[str, str], finish_reason: str | None = None) -> bytes:
        choice = {"index": 0, "delta": delta, "logprobs": None, "finish_reason": finish_reason}
        chunk: dict[str, object] = {**self._head, "choices": [choice]}
        if self._include_usage:
            chunk["usage"] = None
        return data_frame(chunk)
