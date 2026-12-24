"""A worker without an engine. It follows the message protocol from a script.

Run `python -m engine_app.worker.fake` for a real child process on standard input and output.
"""

import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import BinaryIO

from engine_app.contracts.backend import ModelInfo
from engine_app.contracts.enums import (
    FinishReason,
    PressureLevel,
    ReasonCode,
    RequestState,
    WorkerState,
)
from engine_app.contracts.errors import ErrorCode, ProtocolError
from engine_app.contracts.memory import KIB, MIB, UNIFIED, CacheGeometry
from engine_app.contracts.messages import (
    Admitted,
    Cancel,
    Delta,
    Drain,
    Failed,
    Finished,
    FrameReader,
    GetStatus,
    Hello,
    Load,
    Queued,
    Ready,
    Reply,
    State,
    Status,
    Submit,
    ToGateway,
    ToWorker,
    check_version,
    decode_for_worker,
    encode,
)
from engine_app.contracts.requests import Usage
from engine_app.contracts.status import PoolStatus, RequestStatus, StatusReport


@dataclass(frozen=True, slots=True)
class Script:
    """How the fake treats one request."""

    pieces: Sequence[str] = ("Hello", ", ", "world", ".")
    wait: ReasonCode | None = None
    """Report this reason and stay queued until release() or a cancel."""
    fail_after: int | None = None
    """Fail with engine_error after this many pieces."""
    reject: ErrorCode | None = None
    finish: FinishReason = FinishReason.STOP


@dataclass(slots=True)
class FakeWorker:
    script: Callable[[Submit], Script] = lambda _: Script()
    state: WorkerState = WorkerState.STARTING
    model: str | None = None
    generation: int = 1
    waiting: dict[str, tuple[Submit, Script]] = field(default_factory=dict)

    def handle(self, message: ToWorker) -> list[ToGateway]:
        """Return every message this command causes, in order."""
        check_version(message)
        match message:
            case Hello():
                return [Hello(), State(state=self.state)]
            case Load():
                self.state, self.model = WorkerState.READY, message.model.alias
                self.generation = message.first_generation
                geometry = CacheGeometry("dense", 28 * KIB, 256, UNIFIED)
                info = ModelInfo(message.model.alias, 32_768, geometry)
                return [State(state=WorkerState.LOADING), Ready(model=info), self._state()]
            case Submit():
                return self._submit(message)
            case Cancel():
                if self.waiting.pop(message.request_id, None) is None:
                    return []
                return [self._canceled(message.request_id, message.reason)]
            case Drain():
                self.state = WorkerState.DRAINING
                ids = list(self.waiting)
                self.waiting.clear()
                failures = [self._canceled(i, ReasonCode.CANCELED_SHUTDOWN) for i in ids]
                return [self._state(), *failures]
            case GetStatus():
                return [Status(call_id=message.call_id, report=self.report())]
            case _:
                return [
                    Reply(
                        call_id=message.call_id,
                        error=ErrorCode.INVALID_STATE,
                        message="The fake worker has no live controls.",
                    )
                ]

    def release(self, request_id: str) -> list[ToGateway]:
        """Admit a request that the script left waiting."""
        request, script = self.waiting.pop(request_id)
        return self._run(request, replace(script, wait=None))

    def report(self) -> StatusReport:
        return StatusReport(
            state=self.state,
            state_reason="",
            model=self.model,
            generation=self.generation,
            pressure=PressureLevel.NORMAL,
            pressure_source="estimated",
            pools=(
                PoolStatus(
                    id=UNIFIED,
                    kind="unified",
                    total=16384 * MIB,
                    budget=8192 * MIB,
                    baseline=1792 * MIB,
                    in_use=1792 * MIB,
                    reserved=0,
                    available=9000 * MIB,
                    projected_peak=1792 * MIB,
                ),
            ),
            requests=tuple(
                RequestStatus(
                    id=request.request_id,
                    client_id=request.client_id,
                    service_class=request.service_class,
                    state=RequestState.QUEUED,
                    reason=script.wait,
                    group_id=None,
                    prompt_tokens=_count(request),
                    generated_tokens=0,
                    max_output_tokens=request.max_output_tokens,
                )
                for request, script in self.waiting.values()
            ),
        )

    def _state(self) -> State:
        return State(state=self.state)

    @staticmethod
    def _canceled(request_id: str, reason: ReasonCode) -> Failed:
        shutdown = reason is ReasonCode.CANCELED_SHUTDOWN
        return Failed(
            request_id=request_id,
            code=ErrorCode.DRAINING if shutdown else ErrorCode.REQUEST_CANCELED,
            message="The service is stopping." if shutdown else "The request was canceled.",
            reason=reason,
        )

    def _submit(self, request: Submit) -> list[ToGateway]:
        if not self.state.accepts_requests:
            draining = self.state is WorkerState.DRAINING
            code = ErrorCode.DRAINING if draining else ErrorCode.LOADING
            return [Failed(request_id=request.request_id, code=code, message="Not ready.")]
        script = self.script(request)
        if script.reject is not None:
            return [
                Failed(
                    request_id=request.request_id, code=script.reject, message="Scripted refusal."
                )
            ]
        queued = Queued(
            request_id=request.request_id, prompt_tokens=_count(request), reason=script.wait
        )
        if script.wait is not None:
            self.waiting[request.request_id] = (request, script)
            return [queued]
        return [queued, *self._run(request, script)]

    @staticmethod
    def _run(request: Submit, script: Script) -> list[ToGateway]:
        rid, prompt = request.request_id, _count(request)
        out: list[ToGateway] = [
            Admitted(request_id=rid, prompt_tokens=prompt, reason=ReasonCode.ADMITTED_NEW_GROUP)
        ]
        for index, piece in enumerate(script.pieces):
            if index == script.fail_after:
                break
            out.append(Delta(request_id=rid, text=piece, completion_tokens=index + 1))
        if script.fail_after is not None:
            out.append(
                Failed(
                    request_id=rid,
                    code=ErrorCode.ENGINE_ERROR,
                    message="Scripted failure.",
                    reason=ReasonCode.FAILED_DEVICE,
                )
            )
        else:
            usage = Usage(prompt, len(script.pieces))
            out.append(Finished(request_id=rid, finish_reason=script.finish, usage=usage))
        return out


def _count(request: Submit) -> int:
    """One token per word plus one per message. Only the fake counts like this."""
    return sum(1 + len(m.content.split()) for m in request.messages)


def serve(source: BinaryIO, sink: BinaryIO, worker: FakeWorker | None = None) -> None:
    worker = worker or FakeWorker()
    reader = FrameReader()
    # os-level read returns as soon as any bytes arrive, on every system.
    read = getattr(source, "read1", source.read)
    while data := read(65536):
        for body in reader.feed(data):
            message = decode_for_worker(body)
            for answer in worker.handle(message):
                sink.write(encode(answer))
            sink.flush()
            if isinstance(message, Drain):
                return


def main() -> int:
    try:
        serve(sys.stdin.buffer, sys.stdout.buffer)
    except ProtocolError as error:
        print(f"protocol error: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
