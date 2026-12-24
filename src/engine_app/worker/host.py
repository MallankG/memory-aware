"""Runs one engine and speaks the message protocol.

Threads, and what they own:

- the thread that calls run() is the engine thread and owns the device
- the reader takes messages from the gateway and never waits for anything else
- the writer owns the outgoing pipe, so that a slow gateway cannot hold up the device
- the tokenizer turns messages into token IDs, one request at a time
- the pressure thread forwards the native signal of the platform
- the heartbeat thread shows that the process is alive while the device is busy
"""

import asyncio
import logging
import os
import queue
import threading
from collections.abc import Callable, Mapping
from typing import Never

from engine_app.contracts.backend import BackendPlugin, ModelBackend
from engine_app.contracts.enums import PressureLevel, ReasonCode, WorkerState
from engine_app.contracts.errors import (
    AllocationFailed,
    BackendError,
    DeviceLost,
    ErrorCode,
    PromptRejected,
    ProtocolError,
)
from engine_app.contracts.messages import (
    Cancel,
    Control,
    Drain,
    Failed,
    FrameReader,
    GetStatus,
    Heartbeat,
    Hello,
    Load,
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
from engine_app.contracts.platform import Clock, Platform
from engine_app.contracts.status import StatusReport
from engine_app.engine import Engine, EngineClosed, EngineRequest

from .protocol import (
    EXIT_CLEAN,
    EXIT_CRASHED,
    EXIT_PROTOCOL,
    EXIT_REFUSED,
    HEARTBEAT_S,
    canceled,
)
from .setup import LoadRefused, prepare

_log = logging.getLogger(__name__)
FLUSH_S = 5.0
PRESSURE_RETRY_S = 5.0
"""A pressure source that stopped is started again after this time."""


class Writer:
    """An unbounded queue in front of the pipe. send() never blocks and never fails."""

    def __init__(self, sink: int, on_broken: Callable[[], None]) -> None:
        self._sink = sink
        self._on_broken = on_broken
        self._queue: queue.SimpleQueue[ToGateway | None] = queue.SimpleQueue()
        self._thread = threading.Thread(target=self._run, name="writer", daemon=True)
        self._thread.start()

    def send(self, message: ToGateway) -> None:
        self._queue.put(message)

    def flush_and_stop(self) -> None:
        self._queue.put(None)
        self._thread.join(FLUSH_S)

    def _run(self) -> None:
        while (message := self._queue.get()) is not None:
            try:
                data = memoryview(encode(message))
            except Exception as error:
                _log.error("a %s message was dropped: %s", message.type, type(error).__name__)
                continue
            try:
                while data:
                    data = data[os.write(self._sink, data) :]
            except OSError:
                self._on_broken()
                return


class Host:
    def __init__(
        self,
        *,
        source: int,
        sink: int,
        platform: Platform,
        clock: Clock,
        plugins: Mapping[str, BackendPlugin],
        leave: Callable[[int], Never],
    ) -> None:
        """`source` and `sink` are open file descriptors. `leave` ends the process at once."""
        self._source = source
        self._platform = platform
        self._clock = clock
        self._plugins = plugins
        self._leave = leave
        # Without a gateway there is nobody to serve, and the system frees the device.
        self._writer = Writer(sink, lambda: leave(EXIT_CLEAN))
        self._commands: queue.SimpleQueue[Load] = queue.SimpleQueue()
        self._jobs: queue.SimpleQueue[Submit] = queue.SimpleQueue()
        self._greeted = threading.Event()

        self._lock = threading.Lock()
        """Guards the fields below. A cancel must never fall between tokenizing and submit."""
        self._pending: dict[str, Submit] = {}
        """Requests the engine does not know yet."""
        self._engine: Engine | None = None
        """Set while requests are accepted."""
        self._state = WorkerState.STARTING
        self._load_seen = self._draining = False
        self._first_generation = 1

    # Engine thread

    def run(self) -> int:
        """Serve until drained or failed, and return the exit code."""
        self._start("reader", self._read)
        command = self._commands.get()
        try:
            engine, backend = prepare(
                command,
                plugins=self._plugins,
                platform=self._platform,
                clock=self._clock,
                emit=lambda message: self._emit(message, engine),
            )
            # Before loading, because a new source may need some seconds for its first signal.
            self._start("pressure", lambda: asyncio.run(self._forward_pressure(engine)))
            self._start("tokenizer", lambda: self._tokenize(backend))
            engine.load(
                command.model,
                first_generation=command.first_generation,
                first_group_id=command.first_group_id,
                victim_order=command.victim_order,
            )
            engine.run()
            code = EXIT_CLEAN if engine.state is WorkerState.DRAINING else EXIT_CRASHED
        except Exception as error:
            code = self._explain(error, command)
        self._close(code)
        return code

    def _emit(self, message: ToGateway, engine: Engine) -> None:
        if isinstance(message, Ready):
            with self._lock:  # Before the gateway hears of it and sends a request.
                self._engine = engine
        elif isinstance(message, State):
            self._state = message.state
        self._writer.send(message)

    def _explain(self, error: Exception, command: Load) -> int:
        """Tell the gateway why loading failed, without library text that may hold a path."""
        _log.error("the model was not loaded: %s", type(error).__name__)
        alias, code = command.model.alias, EXIT_REFUSED
        match error:
            case LoadRefused():
                reason = str(error)
            case AllocationFailed():
                reason = f"{alias!r} does not fit the memory budget."
            case BackendError() if not isinstance(error, DeviceLost):
                reason = f"{alias!r} could not be loaded. Its files may be damaged."
            case _:
                reason, code = f"Loading {alias!r} failed.", EXIT_CRASHED
        self._writer.send(State(state=WorkerState.FAILED, reason=reason))
        return code

    def _close(self, code: int) -> None:
        """End what the engine never saw, then empty the queue to the gateway."""
        with self._lock:
            self._engine = None
            self._state = WorkerState.FAILED if code else WorkerState.DRAINING
            for request_id in self._pending:
                self._writer.send(self._refusal(request_id))
            self._pending.clear()
        self._writer.flush_and_stop()

    # Reader thread

    def _read(self) -> None:
        frames = FrameReader()
        try:
            while data := os.read(self._source, 65536):
                for body in frames.feed(data):
                    self._handle(decode_for_worker(body))
        except ProtocolError as error:
            _log.error("protocol error: %s", error)
            self._writer.flush_and_stop()
            self._leave(EXIT_PROTOCOL)
        except OSError:
            pass  # A broken pipe means the same as a closed one.
        except Exception as error:
            _log.error("the reader failed: %s", type(error).__name__)
            self._leave(EXIT_CRASHED)
        # The gateway is gone. The engine may be inside a long step, so do not wait for it.
        self._leave(EXIT_CLEAN)

    def _handle(self, message: ToWorker) -> None:
        if isinstance(message, Hello):
            # Answer first, so that the gateway can name both versions too.
            self._writer.send(Hello())
            self._writer.send(State(state=self._state))
        check_version(message)
        match message:
            case Hello():
                if not self._greeted.is_set():
                    self._greeted.set()
                    self._start("heartbeat", self._beat)
            case Load():
                if self._load_seen:
                    raise ProtocolError("a model was already given")
                self._load_seen = True
                self._first_generation = message.first_generation
                self._commands.put(message)
            case Submit():
                self._accept(message)
            case Cancel():
                self._cancel(message)
            case Drain():
                self._drain(message.grace_s)
            case GetStatus():
                self._report(message.call_id)
            case _:
                self._control(message)

    def _accept(self, submit: Submit) -> None:
        with self._lock:
            if self._engine is None or self._draining:
                self._writer.send(self._refusal(submit.request_id))
            elif submit.request_id in self._pending:
                self._writer.send(_duplicate(submit.request_id))
            else:
                self._pending[submit.request_id] = submit
                self._jobs.put(submit)

    def _cancel(self, message: Cancel) -> None:
        with self._lock:
            if self._pending.pop(message.request_id, None) is not None:
                self._writer.send(canceled(message.request_id, message.reason))
            elif self._engine is not None:
                self._engine.cancel(message.request_id, message.reason)

    def _drain(self, grace_s: float) -> None:
        with self._lock:
            self._draining = True
            for request_id in self._pending:
                self._writer.send(canceled(request_id, ReasonCode.CANCELED_SHUTDOWN))
            self._pending.clear()
            if self._engine is not None:
                self._engine.drain(grace_s)
                return
        # Loading cannot be interrupted, and there is no work to finish.
        self._writer.send(State(state=WorkerState.DRAINING))
        self._writer.flush_and_stop()
        self._leave(EXIT_CLEAN)

    def _control(self, command: Control) -> None:
        with self._lock:
            engine = self._engine
        if engine is not None:
            engine.control(command, self._writer.send)
            return
        self._writer.send(
            Reply(
                call_id=command.call_id,
                error=ErrorCode.INVALID_STATE,
                message="The model is not running.",
            )
        )

    def _report(self, call_id: str) -> None:
        with self._lock:
            engine = self._engine
        if engine is not None:
            engine.request_status(
                lambda report: self._writer.send(Status(call_id=call_id, report=report))
            )
            return
        report = StatusReport(
            state=self._state,
            state_reason="",
            model=None,
            generation=self._first_generation,
            pressure=PressureLevel.UNKNOWN,
            pressure_source=self._platform.pressure_source,
        )
        self._writer.send(Status(call_id=call_id, report=report))

    def _refusal(self, request_id: str, closed: bool = False) -> Failed:
        """Why a request cannot be taken now. Call with the lock held."""
        if self._draining or self._state is WorkerState.DRAINING:
            return canceled(request_id, ReasonCode.CANCELED_SHUTDOWN)
        if closed or self._state is WorkerState.FAILED:
            return Failed(
                request_id=request_id,
                code=ErrorCode.DEVICE_UNAVAILABLE,
                message="The model stopped working. The request was interrupted.",
                reason=ReasonCode.FAILED_WORKER,
            )
        return Failed(
            request_id=request_id,
            code=ErrorCode.LOADING,
            message="The model is still loading.",
        )

    # Tokenizer thread

    def _tokenize(self, backend: ModelBackend) -> None:
        while True:
            submit = self._jobs.get()
            request_id = submit.request_id
            if not self._is_pending(submit):
                continue
            prompt: tuple[int, ...] = ()
            failure: Failed | None = None
            try:
                prompt = tuple(backend.tokenizer().render(submit.messages))
            except PromptRejected:
                failure = Failed(
                    request_id=request_id,
                    code=ErrorCode.INVALID_REQUEST,
                    message="The model does not accept this order of messages.",
                    param="messages",
                )
            except Exception as error:
                _log.error("tokenizing failed: %s", type(error).__name__)
                failure = Failed(
                    request_id=request_id,
                    code=ErrorCode.ENGINE_ERROR,
                    message="The prompt could not be prepared.",
                    reason=ReasonCode.FAILED_WORKER,
                )
            with self._lock:
                engine = self._engine
                if self._pending.get(request_id) is not submit or engine is None:
                    continue  # Canceled meanwhile, and already answered.
                del self._pending[request_id]
                if failure is None:
                    # An answer nobody asked for. It lets the gateway send the next prompt now,
                    # instead of after the current model step.
                    self._writer.send(Reply(call_id=request_id))
                    failure = self._hand_over(engine, EngineRequest.from_submit(submit, prompt))
                if failure is not None:
                    self._writer.send(failure)

    def _is_pending(self, submit: Submit) -> bool:
        with self._lock:
            return self._pending.get(submit.request_id) is submit

    def _hand_over(self, engine: Engine, request: EngineRequest) -> Failed | None:
        try:
            engine.submit(request)
        except EngineClosed:
            return self._refusal(request.request_id, closed=True)
        except ValueError:
            return _duplicate(request.request_id)
        return None

    # Pressure and heartbeat threads

    async def _forward_pressure(self, engine: Engine) -> None:
        """Without events the engine reports the signal as missing and slows down."""
        while self._platform.pressure_source == "native":
            try:
                async for event in self._platform.pressure_events():
                    engine.pressure(event)
            except Exception as error:
                _log.error("the pressure source failed: %s", type(error).__name__)
            _log.warning("the pressure signal stopped, trying again")
            await asyncio.sleep(PRESSURE_RETRY_S)

    def _beat(self) -> None:
        pause = threading.Event()
        while not pause.wait(HEARTBEAT_S):
            self._writer.send(Heartbeat())

    @staticmethod
    def _start(name: str, work: Callable[[], None]) -> None:
        threading.Thread(target=work, name=name, daemon=True).start()


def _duplicate(request_id: str) -> Failed:
    return Failed(
        request_id=request_id,
        code=ErrorCode.DUPLICATE_REQUEST_ID,
        message="This request ID is already in use.",
    )
