"""Startup and shutdown of the whole service, from ready-made parts."""

import asyncio
import logging
import signal
import socket
import sys
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from types import FrameType

import uvicorn

from engine_app.contracts.enums import ReasonCode
from engine_app.contracts.gateway import Authenticator, GatewayContext, RequestRegistry
from engine_app.contracts.memory import MIB
from engine_app.contracts.platform import Clock, Platform
from engine_app.contracts.requests import ModelProfile, ModelRef, Settings
from engine_app.gateway.factory import create_app

from .link import WorkerLink
from .supervisor import SupervisedWorker, Supervision, WorkerFailed, worker_command

_log = logging.getLogger(__name__)
HOST = "127.0.0.1"
KEY_CHECK_S = 1.0
CLOSE_S = 5
"""For open connections to end after the worker has stopped."""


class StartFailed(Exception):
    """The service could not start. The message is safe to show."""


class Service:
    """Create it, then await run(). It listens on 127.0.0.1 only."""

    def __init__(
        self,
        *,
        settings: Settings,
        model: ModelRef,
        authenticator: Authenticator,
        registry: RequestRegistry,
        platform: Platform,
        clock: Clock,
        profiles: Mapping[str, ModelProfile] | None = None,
        command: Sequence[str] | None = None,
        supervision: Supervision | None = None,
    ) -> None:
        """Takes the port at once, so that a second service fails before it loads a model.

        `command` starts the worker. See worker_command.
        """
        self._socket = _listen(settings.port)
        self.port: int = self._socket.getsockname()[1]
        self._settings = settings
        self._clock = clock
        self._authenticator = authenticator
        budget = settings.budget_mib
        self.worker = SupervisedWorker(
            model=model,
            limits=settings.limits,
            budget=lambda: None if budget is None else {k: v * MIB for k, v in budget.items()},
            link=WorkerLink(
                model.alias, clock, platform.pressure_source, settings.intake.tokenization_jobs
            ),
            clock=clock,
            command=command or worker_command(),
            timing=supervision,
        )
        self.context = GatewayContext(
            authenticator=authenticator,
            worker=self.worker,
            registry=registry,
            clock=clock,
            port=self.port,
            profiles=profiles or {},
            intake=settings.intake,
        )
        self.app = create_app(self.context)
        self._server = _Server(
            uvicorn.Config(
                self.app,
                access_log=False,
                log_config=None,
                lifespan="off",
                server_header=False,
                timeout_graceful_shutdown=CLOSE_S,
            )
        )
        self._stop = asyncio.Event()

    async def run(self) -> None:
        """Serve until stop(), Ctrl+C or a stop signal.

        HTTP answers while the model loads. Raise StartFailed if the first load fails. If the
        model is lost for good later, the service stays up and reports it.
        """
        failure: list[str] = []

        async def first_load() -> None:
            try:
                await self.worker.wait_started()
            except WorkerFailed as error:
                failure.append(str(error))
                self._stop.set()

        with _quiet_errors(), self._signals():
            await self.worker.start()
            server = asyncio.create_task(self._server.serve(sockets=[self._socket]))
            helpers = [
                asyncio.create_task(first_load()),
                asyncio.create_task(self._end_revoked_clients()),
                stopped := asyncio.create_task(self._stop.wait()),
            ]
            try:
                await asyncio.wait({server, stopped}, return_when=asyncio.FIRST_COMPLETED)
                failed = bool(failure)
                # HTTP stays up meanwhile, so that running replies can end.
                await self.worker.stop(0 if failed else self._settings.shutdown_grace_s)
            finally:
                for helper in helpers:
                    helper.cancel()
                try:
                    await self.worker.stop(0)  # Only matters if this task was canceled.
                finally:
                    self._server.should_exit = True
                    await server
        if failed:
            raise StartFailed(failure[0])

    def stop(self) -> None:
        """Begin a clean shutdown. A second call ends running work at once."""
        if self._stop.is_set():
            self.worker.kill()
            self._server.force_exit = True
        self._stop.set()

    async def _end_revoked_clients(self) -> None:
        """SEC-3: a revoked key also ends the work it started."""
        while True:
            await self._clock.sleep(KEY_CHECK_S)
            clients = self.worker.link.clients()
            try:
                # The answer may come from a file.
                gone = await asyncio.to_thread(
                    lambda: {c for c in clients if not self._authenticator.is_active(c)}  # noqa: B023
                )
            except Exception as error:
                _log.error("checking for revoked keys failed: %s", type(error).__name__)
                continue
            self.worker.link.cancel_clients(gone, ReasonCode.CANCELED_OPERATOR)

    @contextmanager
    def _signals(self) -> Generator[None]:
        loop = asyncio.get_running_loop()

        def handle(number: int, frame: FrameType | None) -> None:
            loop.call_soon_threadsafe(self.stop)

        names = [signal.SIGINT, signal.SIGTERM]
        if sys.platform == "win32":
            names.append(signal.SIGBREAK)
        try:
            before = {name: signal.signal(name, handle) for name in names}
        except ValueError:  # Not the main thread. Then somebody else handles signals.
            before = {}
        try:
            yield
        finally:
            for name, handler in before.items():
                signal.signal(name, handler)


class _Server(uvicorn.Server):
    @contextmanager
    def capture_signals(self) -> Generator[None]:
        """Service handles signals, because the worker has to drain first."""
        yield


class _OnlyErrorTypes(logging.Filter):
    """Exception texts may quote a prompt, for example from a failed validation."""

    def filter(self, record: logging.LogRecord) -> bool:
        if record.exc_info:
            kind = record.exc_info[0]
            record.msg = "%s: %s"
            record.args = ("unexpected error", kind.__name__ if kind else "unknown")
            record.exc_info = record.exc_text = None
        return True


@contextmanager
def _quiet_errors() -> Generator[None]:
    only_types = _OnlyErrorTypes()
    loggers = [logging.getLogger(name) for name in ("uvicorn.error", "asyncio")]
    for logger in loggers:
        logger.addFilter(only_types)
    try:
        yield
    finally:
        for logger in loggers:
            logger.removeFilter(only_types)


def _listen(port: int) -> socket.socket:
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        if sys.platform == "win32":
            # Without this, another program could take over the same port.
            server.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        else:
            server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind((HOST, port))
        server.listen(128)
    except OSError as error:
        server.close()
        raise StartFailed(f"Port {port} on {HOST} is not available. Choose another.") from error
    return server
