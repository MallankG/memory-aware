"""The controls in the real status page, in a real browser and against a real engine.

The browser test needs Node.js and Playwright on the machine. The project does not depend on
them, so it is skipped elsewhere. The other tests always run.
"""

import asyncio
import os
import re
import shutil
import socket
import subprocess
import threading
import time
from collections.abc import AsyncGenerator, Callable, Iterator, Sequence
from importlib.resources import files
from pathlib import Path

import pytest
import uvicorn

import engine_app.policy
from engine_app.backends.fake.backend import FAKE_MODEL, FakeBackend
from engine_app.contracts.backend import ModelInfo, StepResult
from engine_app.contracts.enums import ReasonCode, ServiceClass, WorkerState
from engine_app.contracts.gateway import GatewayContext, Principal
from engine_app.contracts.memory import MIB, UNIFIED
from engine_app.contracts.messages import Control, Queued, Reply, RequestEvent, Submit
from engine_app.contracts.requests import Limits
from engine_app.contracts.status import StatusReport
from engine_app.engine import Engine, EngineRequest, LearningModel, Ledger
from engine_app.gateway.factory import create_app
from engine_app.gateway.fake import OPERATOR_KEY, FakeAuthenticator
from engine_app.gateway.operator.registry import Registry
from engine_app.memory import LayoutMemoryModel, ReservationLedger, synthetic_table
from engine_app.platforms.common.system_clock import SystemClock
from engine_app.platforms.fake.platform import FakePlatform

ASSETS = files("engine_app.ui.controls")
ODD_CLIENT = "<img src=x onerror=window.hacked=1>"


def test_the_files_use_no_markup_from_data_and_no_other_host() -> None:
    script = ASSETS.joinpath("controls.js").read_text(encoding="utf-8")
    style = ASSETS.joinpath("controls.css").read_text(encoding="utf-8")
    for risky in ("innerHTML", "outerHTML", "insertAdjacent", "document.write", "eval(", "import("):
        assert risky not in script
    assert re.findall(r"https?://|url\(|@import", script + style) == []


class SlowBackend(FakeBackend):
    """Takes a moment for each step, so that a request is still running when it is clicked."""

    def step(self, group: int, chunk_tokens: int) -> StepResult:
        time.sleep(0.005)
        return super().step(group, chunk_tokens)


class ThreadedEngine:
    """A WorkerClient with an engine on its own thread, as in the worker process."""

    state = WorkerState.READY
    models: Sequence[str] = ("fake",)

    def __init__(self) -> None:
        def memory(info: ModelInfo) -> tuple[LearningModel, Ledger]:
            table = synthetic_table(
                info.geometry, max_rows=8, max_positions=32_768, other_groups_bytes=0
            )
            model = LayoutMemoryModel(info.geometry, table)
            return model, ReservationLedger(model)

        self.engine = Engine(
            backend=SlowBackend(),
            platform=FakePlatform(clock=SystemClock(), pressure_source="estimated"),
            clock=SystemClock(),
            policy=engine_app.policy,
            memory=memory,
            budgets={UNIFIED: 8192 * MIB},
            emit=lambda message: None,
            limits=Limits(max_active=1, max_groups=1),
        )
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self) -> None:
        self.engine.load(FAKE_MODEL)
        self.engine.run()

    def submit(self, request: Submit) -> AsyncGenerator[RequestEvent]:
        raise NotImplementedError

    async def cancel(self, request_id: str, reason: ReasonCode) -> None:
        raise NotImplementedError

    async def status(self) -> StatusReport:
        return await _answer(self.engine.request_status)

    async def control(self, command: Control) -> Reply:
        return await _answer(lambda reply: self.engine.control(command, reply))


async def _answer[T](ask: Callable[[Callable[[T], None]], None]) -> T:
    """Wait for what the engine thread hands to a callback."""
    loop = asyncio.get_running_loop()
    answer: asyncio.Future[T] = loop.create_future()

    def reply(value: T) -> None:
        loop.call_soon_threadsafe(answer.set_result, value)

    ask(reply)
    return await answer


@pytest.fixture
def node_modules() -> str:
    """The Node.js modules folder containing Playwright."""
    npm = shutil.which("npm")
    node = shutil.which("node")
    if npm is None or node is None or shutil.which("playwright") is None:
        pytest.skip("Node.js with Playwright is not installed")
    root = subprocess.run(
        [npm, "root", "-g"], capture_output=True, text=True, check=True
    ).stdout.strip()
    resolved = subprocess.run(
        [
            node,
            "-e",
            """
const path = require("node:path");
let resolved;
try {
  resolved = require.resolve("playwright");
} catch {
  const test = require.resolve("@playwright/test");
  resolved = require.resolve("playwright", { paths: [path.dirname(test)] });
}
process.stdout.write(path.dirname(path.dirname(resolved)));
""",
        ],
        env={**os.environ, "NODE_PATH": root},
        capture_output=True,
        text=True,
    )
    if resolved.returncode != 0:
        pytest.skip("The Playwright Node.js module is not installed")
    return resolved.stdout.strip()


@pytest.fixture
def service() -> Iterator[tuple[str, list[str]]]:
    """The address of the real page and routes, and the IDs of three requests."""
    worker, registry = ThreadedEngine(), Registry(SystemClock())
    ids = []
    for output in (25_000, 5, 5):
        record = registry.open(Principal(ODD_CLIENT, ServiceClass.NORMAL), None, "fake")
        registry.record(record.id, Queued(request_id=record.id, prompt_tokens=500))
        ids.append(record.id)
        worker.engine.submit(
            EngineRequest(record.id, ODD_CLIENT, ServiceClass.NORMAL, (97,) * 500, output)
        )
    sock = socket.create_server(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    # The gateway only answers to the address it listens on.
    app = create_app(
        GatewayContext(FakeAuthenticator(), worker, registry, SystemClock(), port=port)
    )
    server = uvicorn.Server(uvicorn.Config(app, log_level="warning", timeout_graceful_shutdown=1))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{port}", ids
    server.should_exit = True
    thread.join(10)
    sock.close()
    worker.engine.drain(0)
    worker.thread.join(10)


def test_the_controls_work_in_the_real_page(
    node_modules: str, service: tuple[str, list[str]]
) -> None:
    address, ids = service
    result = subprocess.run(
        ["node", str(Path(__file__).with_name("browser.cjs")), address, OPERATOR_KEY, *ids],
        env={**os.environ, "NODE_PATH": node_modules},
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
