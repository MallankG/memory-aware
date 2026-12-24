"""TEST ONLY. A small supervisor for real child processes, standing in for WP-09.

It has no heartbeat, no backoff and no version check. It does follow the rules of
ManagedWorker: collect the old process before starting the next, and ask for the share again.
"""

import asyncio
import sys
from collections.abc import AsyncGenerator, Callable, Sequence
from pathlib import Path

from gateway.routing.managed import Machine

from engine_app.contracts.enums import ReasonCode, WorkerState
from engine_app.contracts.errors import ErrorCode
from engine_app.contracts.messages import (
    Admitted,
    Cancel,
    Control,
    Delta,
    Drain,
    Failed,
    Finished,
    FrameReader,
    GetStatus,
    Hello,
    Load,
    Queued,
    Reply,
    RequestEvent,
    State,
    Status,
    Submit,
    ToWorker,
    decode_for_gateway,
    encode,
)
from engine_app.contracts.status import StatusReport
from engine_app.worker.registry import Share, WorkerSpec

PROGRAM = Path(__file__).with_name("paced_worker.py")


class ProcessWorker:
    def __init__(
        self, spec: WorkerSpec, share: Callable[[], Share], machine: Machine, restarts: int = 0
    ) -> None:
        self.alias = spec.alias
        self.starts = 0
        self.status_at: float | None = None
        self.process: asyncio.subprocess.Process | None = None
        self.exit_codes: list[int] = []
        self.ready = asyncio.Event()
        self._spec = spec
        self._share = share
        self._machine = machine
        self._restarts = restarts
        self._state = WorkerState.STARTING
        self._events: dict[str, asyncio.Queue[RequestEvent]] = {}
        self._answers: dict[str, asyncio.Future[Status | Reply]] = {}
        self._calls = 0
        self._stopping = False
        self._life: asyncio.Task[None] | None = None

    # ManagedWorker

    @property
    def ended(self) -> bool:
        return self._life is not None and self._life.done()

    async def start(self) -> None:
        await self._spawn()
        self._life = asyncio.create_task(self._supervise())

    async def stop(self, grace_s: float) -> None:
        self._stopping = True
        self._state = WorkerState.DRAINING
        if self._life is None or self.process is None:
            return
        self._send(Drain(grace_s=grace_s))
        try:
            await asyncio.wait_for(asyncio.shield(self._life), grace_s)
        except TimeoutError:
            self.kill()
            await self._life

    def kill(self) -> None:
        assert self.process is not None
        if self.process.returncode is None:
            self.process.kill()

    async def _spawn(self) -> None:
        self.starts += 1
        share = self._share()
        # Counted before the process exists, because it may use memory from its first moment.
        self._machine.take(self.alias, share)
        self._state = WorkerState.LOADING
        self.process = await asyncio.create_subprocess_exec(
            sys.executable,
            str(PROGRAM),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
        )
        self._send(Hello())
        self._send(Load(model=self._spec.model, budgets=share))

    async def _supervise(self) -> None:
        while True:
            assert self.process is not None and self.process.stdout is not None
            reader = FrameReader()
            while data := await self.process.stdout.read(65536):
                for body in reader.feed(data):
                    self._receive(body)
            self.exit_codes.append(await self.process.wait())
            self._machine.give_back(self.alias)
            self.ready.clear()
            again = not self._stopping and self._restarts > 0
            if not again:
                self._state = WorkerState.DRAINING if self._stopping else WorkerState.FAILED
            self._lose_everything()
            if not again:
                return
            self._restarts -= 1
            await self._spawn()

    def _lose_everything(self) -> None:
        for request_id, queue in self._events.items():
            queue.put_nowait(
                Failed(
                    request_id=request_id,
                    code=ErrorCode.DEVICE_UNAVAILABLE,
                    message="The model stopped working. The request was interrupted.",
                    reason=ReasonCode.FAILED_WORKER,
                )
            )
        for answer in self._answers.values():
            if not answer.done():
                answer.set_exception(ConnectionError("the worker is gone"))

    def _receive(self, body: bytes) -> None:
        match message := decode_for_gateway(body):
            case Queued() | Admitted() | Delta() | Finished() | Failed():
                if (queue := self._events.get(message.request_id)) is not None:
                    queue.put_nowait(message)
            case Status() | Reply():
                if (answer := self._answers.get(message.call_id)) and not answer.done():
                    answer.set_result(message)
            case State() if not self._stopping:
                self._state = message.state
                if message.state is WorkerState.READY:
                    self.ready.set()
            case _:
                pass

    def _send(self, message: ToWorker) -> None:
        assert self.process is not None and self.process.stdin is not None
        if not self.process.stdin.is_closing():
            self.process.stdin.write(encode(message))

    # WorkerClient

    @property
    def state(self) -> WorkerState:
        return self._state

    @property
    def models(self) -> Sequence[str]:
        return [self.alias]

    async def submit(self, request: Submit) -> AsyncGenerator[RequestEvent]:
        queue = self._events[request.request_id] = asyncio.Queue()
        ended = False
        try:
            self._send(request)
            while not ended:
                event = await queue.get()
                ended = isinstance(event, Finished | Failed)
                yield event
        finally:
            del self._events[request.request_id]
            if not ended:
                self._send(Cancel(request_id=request.request_id))

    async def cancel(self, request_id: str, reason: ReasonCode) -> None:
        self._send(Cancel(request_id=request_id, reason=reason))

    async def status(self) -> StatusReport:
        self._calls += 1
        answer = await self._ask(GetStatus(call_id=f"status-{self._calls}"))
        assert isinstance(answer, Status)
        return answer.report

    async def control(self, command: Control) -> Reply:
        answer = await self._ask(command)
        assert isinstance(answer, Reply)
        return answer

    async def _ask(self, command: Control | GetStatus) -> Status | Reply:
        if self.process is None or self.process.returncode is not None:
            raise ConnectionError("the worker is gone")
        answer: asyncio.Future[Status | Reply] = asyncio.get_running_loop().create_future()
        self._answers[command.call_id] = answer
        try:
            self._send(command)
            return await answer
        finally:
            del self._answers[command.call_id]
