"""A stand-in service for the page: recorded answers, controlled by the browser checks."""

import asyncio
import base64
import json
from collections.abc import AsyncIterator, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from threading import Thread
from typing import Any

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from engine_app.contracts.codec import to_json
from engine_app.contracts.enums import (
    PressureLevel,
    ReasonCode,
    RequestState,
    ServiceClass,
    WorkerState,
)
from engine_app.contracts.errors import ApiError, ErrorCode
from engine_app.contracts.memory import MIB, UNIFIED
from engine_app.contracts.status import GroupStatus, PoolStatus, RequestStatus, StatusReport
from engine_app.gateway.factory import error_response
from engine_app.ui import controls
from engine_app.ui.routes import register

OPERATOR_KEY = "operator-key"
CLIENT_KEY = "chat-key"

_REVIEW = RequestStatus(
    id="req_1",
    client_id="review",
    service_class=ServiceClass.BACKGROUND,
    state=RequestState.PREFILL,
    reason=ReasonCode.ADMITTED_NEW_GROUP,
    group_id=1,
    prompt_tokens=8192,
    generated_tokens=0,
    max_output_tokens=256,
    projected={UNIFIED: 2791 * MIB},
)
REPORT = StatusReport(
    state=WorkerState.CONSTRAINED,
    state_reason="Memory is low. New work waits in the queue.",
    model="coder",
    generation=1,
    pressure=PressureLevel.CONSTRAINED,
    pressure_source="estimated",
    missing_sensors=("process_memory",),
    pools=(
        PoolStatus(
            id=UNIFIED,
            kind="unified",
            total=16384 * MIB,
            budget=3072 * MIB,
            baseline=1792 * MIB,
            in_use=2040 * MIB,
            reserved=294 * MIB,
            available=5120 * MIB,
            projected_peak=2600 * MIB,
        ),
        PoolStatus(
            id="gpu0",
            kind="device",
            total=8192 * MIB,
            budget=4096 * MIB,
            baseline=1024 * MIB,
            in_use=None,
            reserved=512 * MIB,
            available=None,
        ),
    ),
    groups=(
        GroupStatus(1, ServiceClass.BACKGROUND, 3, False, ("req_1",), {UNIFIED: 231 * MIB}, 0.0),
        GroupStatus(2, ServiceClass.INTERACTIVE, 1, True, ("req_2",), {UNIFIED: 63 * MIB}, 16.7),
    ),
    requests=(
        _REVIEW,
        replace(
            _REVIEW,
            id="req_2",
            client_id="editor",
            service_class=ServiceClass.INTERACTIVE,
            state=RequestState.DECODE,
            reason=ReasonCode.ADMITTED_JOIN,
            group_id=2,
            prompt_tokens=512,
            generated_tokens=40,
        ),
        *(
            replace(
                _REVIEW,
                id=f"req_{number}",
                client_id="chat",
                service_class=ServiceClass.NORMAL,
                state=RequestState.QUEUED,
                reason=reason,
                group_id=None,
                prompt_tokens=2000 + number,
                projected={UNIFIED: 3484 * MIB},
            )
            for number, reason in (
                (3, ReasonCode.WAIT_MEMORY),
                (4, ReasonCode.WAIT_MEMORY),
                (5, ReasonCode.WAIT_PADDING),
            )
        ),
    ),
)
REASONS = {
    "wait_memory": (
        "Waiting for memory. It starts when running requests finish and free enough. "
        "A shorter prompt or a lower reply limit needs less."
    ),
    "admitted_join": "Started. It shares a group with other requests of the same class.",
    "admitted_new_group": "Started in a group of its own.",
}
"""Has no text for wait_padding on purpose."""


WITHOUT_REPORT = StatusReport(
    state=WorkerState.LOADING,
    state_reason="The model is loading.",
    model="coder",
    generation=0,
    pressure=PressureLevel.UNKNOWN,
    pressure_source="estimated",
    missing_sensors=("available_memory", "process_memory", "pressure"),
)


def recorded_status(report: StatusReport = REPORT, age_s: float | None = 0.2) -> dict[str, Any]:
    """GET /api/status as docs/handoff/WP-13.md describes it. The page ignores the queue part."""
    body: dict[str, Any] = json.loads(to_json(report))
    waiting = [r for r in body["requests"] if r["state"] == "queued"]
    queue = {"waiting": len(waiting), "requests": waiting}
    return {**body, "report_age_s": age_s, "queue": queue, "decisions": [], "reasons": REASONS}


@dataclass(slots=True)
class Service:
    status: dict[str, Any] = field(default_factory=recorded_status)
    status_code: int = 200
    hold_status: bool = False
    """Do not answer polls until the page gives up."""
    chunks: list[bytes] = field(default_factory=list)
    hold_chat: bool = False
    """Keep the stream open after the last chunk."""
    chat_error: ErrorCode | None = None
    cancel_ends_at_once: bool = False
    running: int = 0
    log: dict[str, Any] = field(
        default_factory=lambda: {
            "polls": 0,
            "most_polls_at_once": 0,
            "chats": [],
            "closed_streams": 0,
            "deleted": [],
            "urls": [],
        }
    )

    def app(self) -> FastAPI:
        app = FastAPI(openapi_url=None)
        register(app)
        controls.register(app)

        def refuse(request: Request, *keys: str) -> JSONResponse | None:
            self.log["urls"].append(str(request.url))
            key = request.headers.get("authorization", "").removeprefix("Bearer ")
            if key in keys:
                return None
            known = key in (OPERATOR_KEY, CLIENT_KEY)
            code = ErrorCode.INSUFFICIENT_SCOPE if known else ErrorCode.INVALID_KEY
            return error_response(ApiError(code, "This needs the operator key."))

        @app.get("/api/status")
        async def status(request: Request) -> Response:
            if refusal := refuse(request, OPERATOR_KEY):
                return refusal
            self.log["polls"] += 1
            self.running += 1
            self.log["most_polls_at_once"] = max(self.running, self.log["most_polls_at_once"])
            try:
                if self.hold_status:
                    while (await request.receive())["type"] != "http.disconnect":
                        pass
            finally:
                self.running -= 1
            if self.status_code != 200:
                return error_response(ApiError(ErrorCode.LOADING, "The worker is restarting."))
            return JSONResponse(self.status)

        @app.delete("/api/requests/{request_id}")
        async def cancel(request: Request, request_id: str) -> Response:
            if refusal := refuse(request, OPERATOR_KEY):
                return refusal
            self.log["deleted"].append(request_id)
            done = self.cancel_ends_at_once
            body = {"id": request_id, "state": "canceled" if done else "decode"}
            return JSONResponse(body, status_code=200 if done else 202)

        @app.get("/v1/models")
        async def models(request: Request) -> Response:
            refusal = refuse(request, OPERATOR_KEY, CLIENT_KEY)
            return refusal or JSONResponse({"object": "list", "data": [{"id": "coder"}]})

        @app.post("/v1/chat/completions")
        async def chat(request: Request) -> Response:
            if refusal := refuse(request, OPERATOR_KEY, CLIENT_KEY):
                return refusal
            names = ("x-queue-events", "x-request-id")
            headers = {name: request.headers.get(name) for name in names}
            self.log["chats"].append({"body": await request.json(), "headers": headers})
            if self.chat_error is not None:
                return error_response(ApiError(self.chat_error, "The queue is full."))
            return StreamingResponse(self._stream(), media_type="text/event-stream")

        @app.post("/test/set")
        async def change(request: Request) -> Response:
            for name, value in (await request.json()).items():
                if name == "chunks":
                    value = [base64.b64decode(chunk) for chunk in value]
                elif name == "chat_error":
                    value = ErrorCode(value)
                setattr(self, name, value)
            return JSONResponse({})

        @app.post("/test/no-report")
        async def drop_report() -> Response:
            self.status = recorded_status(WITHOUT_REPORT, None)
            return JSONResponse({})

        @app.get("/test/log")
        async def show_log() -> Response:
            return JSONResponse(self.log)

        return app

    async def _stream(self) -> AsyncIterator[bytes]:
        sent = 0
        try:
            # More chunks may be added while the stream is open.
            while sent < len(self.chunks) or self.hold_chat:
                if sent < len(self.chunks):
                    yield self.chunks[sent]
                    sent += 1
                # Lets the browser receive chunks one by one.
                await asyncio.sleep(0.005)
        finally:
            self.log["closed_streams"] += 1


@contextmanager
def serve(app: FastAPI) -> Iterator[str]:
    """Run on a free loopback port. Yields the base address."""
    config = uvicorn.Config(
        app, host="127.0.0.1", port=0, log_level="warning", timeout_graceful_shutdown=1
    )
    server = uvicorn.Server(config)
    sock = config.bind_socket()
    # Early connections then wait for the server instead of being refused.
    sock.listen()
    thread = Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{sock.getsockname()[1]}"
    finally:
        server.should_exit = True
        thread.join(10)
        sock.close()
