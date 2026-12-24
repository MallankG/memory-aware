"""The whole gateway process, with a real worker process and real HTTP."""

import asyncio
import signal
import sys
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager

import httpx
import psutil
import pytest
from worker.peer import CHILD, MODEL, PATIENCE_S, eventually, submit

from engine_app.contracts import messages as m
from engine_app.contracts.enums import ReasonCode, WorkerState
from engine_app.contracts.memory import MIB, UNIFIED
from engine_app.contracts.requests import Settings
from engine_app.gateway.app.service import Service, StartFailed
from engine_app.gateway.app.supervisor import Supervision, worker_command
from engine_app.gateway.fake import FakeAuthenticator, FakeRegistry
from engine_app.platforms.common.system_clock import SystemClock
from engine_app.platforms.fake.platform import FakePlatform


def service(
    command: Sequence[str] | None = None,
    port: int = 0,
    budget_mib: int | None = None,
    authenticator: FakeAuthenticator | None = None,
) -> Service:
    clock = SystemClock()
    return Service(
        settings=Settings(
            model="fake",
            port=port,
            budget_mib=None if budget_mib is None else {UNIFIED: budget_mib},
            shutdown_grace_s=30,
        ),
        model=MODEL,
        authenticator=authenticator or FakeAuthenticator(),
        registry=FakeRegistry(clock),
        platform=FakePlatform(clock=clock),
        clock=clock,
        command=command or worker_command("fake"),
        supervision=Supervision(first_backoff_s=0.05),
    )


@asynccontextmanager
async def running(app: Service) -> AsyncIterator[httpx.AsyncClient]:
    task = asyncio.create_task(app.run())
    try:
        async with httpx.AsyncClient(
            base_url=f"http://127.0.0.1:{app.port}", trust_env=False
        ) as http:
            yield http
    finally:
        app.stop()
        async with asyncio.timeout(PATIENCE_S):
            await task


async def ready(http: httpx.AsyncClient) -> None:
    async with asyncio.timeout(PATIENCE_S):
        while (await http.get("/readyz")).status_code != 200:
            pass


async def test_prs_04_the_service_reports_a_killed_worker_and_becomes_ready_again() -> None:
    app = service()
    async with running(app) as http:
        loading = await http.get("/readyz")  # HTTP answers while the model loads.
        if loading.status_code != 200:
            assert loading.json()["error"]["code"] == "loading"
        await ready(http)
        events = app.worker.submit(submit("r1", tokens=20_000))
        async for event in events:
            if isinstance(event, m.Delta):
                break
        psutil.Process(app.worker.pid).kill()
        last = [event async for event in events][-1]
        assert isinstance(last, m.Failed) and last.reason is ReasonCode.FAILED_WORKER
        assert (await http.get("/healthz")).status_code == 200
        await ready(http)
        reply = [event async for event in app.worker.submit(submit("r2"))]
        assert isinstance(reply[-1], m.Finished)
    assert app.worker.state is WorkerState.DRAINING


async def test_sec_01_only_loopback_is_opened() -> None:
    app = service()
    async with running(app) as http:
        await ready(http)
        listening = {
            c.laddr.ip
            for c in psutil.Process().net_connections("tcp")
            if c.status == psutil.CONN_LISTEN and c.laddr.port == app.port
        }
        assert listening == {"127.0.0.1"}


async def test_sec_03_revoking_a_key_ends_the_work_of_that_client() -> None:
    keys = FakeAuthenticator()
    app = service(authenticator=keys)

    def request(request_id: str, client: str, tokens: int) -> m.Submit:
        return submit(request_id, tokens).model_copy(update={"client_id": client})

    async with running(app) as http:
        await ready(http)
        revoked = app.worker.submit(request("r1", "chat", 25_000))
        assert isinstance(await anext(revoked), m.Queued)
        del keys.keys["chat-key"]
        async with asyncio.timeout(PATIENCE_S):
            final = [event async for event in revoked][-1]
        assert isinstance(final, m.Failed) and final.reason is ReasonCode.CANCELED_OPERATOR
        other = [e async for e in app.worker.submit(request("r2", "editor", 8))]
        assert isinstance(other[-1], m.Finished)


async def test_a_taken_port_is_reported_before_a_worker_starts() -> None:
    first = service()
    async with running(first):
        with pytest.raises(StartFailed, match=f"Port {first.port}"):
            service(port=first.port)


async def test_mem_06_a_bad_budget_ends_startup_with_the_allowed_range() -> None:
    app = service(budget_mib=100)
    async with asyncio.timeout(PATIENCE_S):
        with pytest.raises(StartFailed, match="allowed range is 1,024 to 18,432 MiB"):
            await app.run()


async def test_the_budget_of_the_settings_reaches_the_engine() -> None:
    app = service(budget_mib=5_000)
    async with running(app) as http:
        await ready(http)
        (pool,) = (await app.worker.status()).pools
        assert pool.budget == 5_000 * MIB and pool.baseline == 1_024 * MIB


async def test_a_restart_keeps_the_last_accepted_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    """The link stands in for the engine here. It only confirms."""
    app = service(budget_mib=5_000)
    async with running(app) as http:
        await ready(http)

        async def confirm(command: m.Control) -> m.Reply:
            return m.Reply(call_id=command.call_id)

        monkeypatch.setattr(app.worker.link, "control", confirm)
        change = m.ApplyBudget(call_id="x", budgets={UNIFIED: 6_000 * MIB}, generation=1)
        await app.client.control(change)
        psutil.Process(app.worker.pid).kill()
        await eventually(lambda: app.worker.restarts == 1 and app.worker.link.ready)
        report = await app.client.status()
        assert report.pools[0].budget == 6_000 * MIB and report.workers == ()


async def test_stopping_twice_ends_a_worker_that_does_not_drain() -> None:
    app = service((sys.executable, CHILD, "stuck"))
    async with running(app) as http:
        await ready(http)
        request = app.worker.submit(submit("r1"))
        await anext(request)
        app.stop()
        await eventually(lambda: app.worker.state is WorkerState.DRAINING)
        app.stop()
        async with asyncio.timeout(PATIENCE_S):
            final = [event async for event in request][-1]
        assert isinstance(final, m.Failed) and final.reason is ReasonCode.CANCELED_SHUTDOWN


async def test_a_stop_signal_shuts_down_cleanly_and_restores_the_handler() -> None:
    before = signal.getsignal(signal.SIGINT)
    app = service()
    task = asyncio.create_task(app.run())
    async with asyncio.timeout(PATIENCE_S):
        await app.worker.wait_started()
        signal.raise_signal(signal.SIGINT)
        await task
    assert signal.getsignal(signal.SIGINT) is before
    assert app.worker.pid is None


async def test_canceling_run_leaves_no_worker_behind() -> None:
    app = service()
    task = asyncio.create_task(app.run())
    async with asyncio.timeout(PATIENCE_S):
        await app.worker.wait_started()
        worker = psutil.Process(app.worker.pid)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert not worker.is_running()


async def test_sec_04_an_unexpected_error_is_logged_without_its_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    app = service()

    @app.app.get("/test/broken")
    async def broken() -> None:
        raise ValueError("zebra-marker")

    async with running(app) as http:
        assert (await http.get("/test/broken")).status_code == 500
    assert "ValueError" in caplog.text and "zebra-marker" not in caplog.text
