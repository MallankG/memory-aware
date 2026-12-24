"""The controls of the status page, in a real browser and against a real engine.

The browser test needs Node.js and Playwright on the machine. The project does not depend on
them, so it is skipped elsewhere. The other tests always run.
"""

import asyncio
import os
import re
import shutil
import subprocess
import threading
import time
from collections.abc import AsyncGenerator, Callable, Iterator, Sequence
from dataclasses import replace
from importlib.resources import files
from pathlib import Path

import pytest
import uvicorn
from fastapi import Response
from pydantic import TypeAdapter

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
from engine_app.gateway.deps import Context, Operator
from engine_app.gateway.factory import create_app
from engine_app.gateway.fake import OPERATOR_KEY, FakeAuthenticator, FakeRegistry
from engine_app.memory import LayoutMemoryModel, ReservationLedger, synthetic_table
from engine_app.platforms.common.system_clock import SystemClock
from engine_app.platforms.fake.platform import FakePlatform

ASSETS = files("engine_app.ui.controls")
ODD_CLIENT = "<img src=x onerror=window.hacked=1>"
# The policy a strict page would send. Nothing here may need inline code or other hosts.
SECURITY_POLICY = "default-src 'self'"
PAGE = """<!doctype html><html lang="en"><meta charset="utf-8"><title>Test</title>
<meta name="viewport" content="width=device-width">
<link rel="stylesheet" href="/ui/controls/controls.css">
<script type="module" src="/test/page.js"></script><main></main></html>"""
SCRIPT = f"""
import {{ mountControls }} from "/ui/controls/controls.js";
const request = (path, options) => fetch(path, {{
  ...options, headers: {{ ...options.headers, Authorization: "Bearer {OPERATOR_KEY}" }},
}});
const status = async () => (await request("/api/status", {{}})).json();
window.controls = mountControls(document.querySelector("main"), {{ request }});
window.changeElsewhere = async (size) => request("/api/settings", {{ method: "PUT",
  body: JSON.stringify({{ mode: "apply", generation: (await status()).generation,
    budget_mib: {{ unified: size }} }}) }});
window.resumeElsewhere = async () => request("/api/groups/1/resume", {{ method: "POST",
  headers: {{ "If-Match": String((await status()).groups[0].version) }} }});
await window.controls.refresh();
"""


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


class KnownRequests(FakeRegistry):
    """Holds the requests that the test gave to the engine directly."""

    def add(self, name: str) -> None:
        record = self.open(Principal("client", ServiceClass.NORMAL), None, "fake")
        self._records[name] = replace(record, id=name)
        self.record(name, Queued(request_id=name, prompt_tokens=5))


@pytest.fixture
def node_modules() -> str:
    """The folder of global Node.js packages."""
    npm = shutil.which("npm")
    if npm is None or shutil.which("playwright") is None:
        pytest.skip("Node.js with Playwright is not installed")
    return subprocess.run(
        [npm, "root", "-g"], capture_output=True, text=True, check=True
    ).stdout.strip()


@pytest.fixture
def address() -> Iterator[str]:
    worker, registry = ThreadedEngine(), KnownRequests(SystemClock())
    names = ["running", "waiting-0", "waiting-1"]
    for name in names:
        output = 25_000 if name == "running" else 5
        registry.add(name)
        worker.engine.submit(
            EngineRequest(name, ODD_CLIENT, ServiceClass.NORMAL, (97,) * 500, output)
        )
    app = create_app(GatewayContext(FakeAuthenticator(), worker, registry, SystemClock(), port=0))

    # Stand-ins for the status route and the page, which other packages own.
    @app.get("/api/status")
    async def status(context: Context, _: Operator) -> Response:
        report = TypeAdapter(StatusReport).dump_json(await context.worker.status())
        return Response(report, media_type="application/json")

    @app.get("/test/page")
    async def page() -> Response:
        headers = {"Content-Security-Policy": SECURITY_POLICY}
        return Response(PAGE, media_type="text/html", headers=headers)

    @app.get("/test/page.js")
    async def script() -> Response:
        return Response(SCRIPT, media_type="text/javascript")

    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        assert time.monotonic() < deadline, "the server did not start"
        time.sleep(0.02)
    port = server.servers[0].sockets[0].getsockname()[1]
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    thread.join(10)
    worker.engine.drain(0)
    worker.thread.join(10)


def test_the_controls_work_in_a_browser(node_modules: str, address: str) -> None:
    result = subprocess.run(
        ["node", str(Path(__file__).with_name("browser.cjs")), address],
        env={**os.environ, "NODE_PATH": node_modules},
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
