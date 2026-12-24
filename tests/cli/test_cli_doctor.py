import asyncio
import re
import socket
import threading
from collections.abc import AsyncIterator, Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
from typer.testing import CliRunner

from engine_app import discovery
from engine_app.cli import doctor, wiring
from engine_app.cli.doctor import GIB, Result
from engine_app.cli.main import build_app
from engine_app.contracts.backend import Availability, BackendPlugin
from engine_app.contracts.enums import PressureLevel
from engine_app.contracts.memory import MIB
from engine_app.contracts.platform import PlatformPlugin, PressureEvent
from engine_app.platforms.fake.platform import FakePlatform


def backend(ok: bool, reason: str = "") -> BackendPlugin:
    def create() -> object:
        raise AssertionError("doctor must not start a backend")

    return BackendPlugin("x", lambda: Availability(ok, reason), create)  # type: ignore[arg-type]


def system(ok: bool, reason: str = "") -> PlatformPlugin:
    return PlatformPlugin("x", lambda: Availability(ok, reason), FakePlatform)


@pytest.fixture
def platform(tmp_path: Path) -> FakePlatform:
    return FakePlatform(tmp_path)


def test_system_names_the_reason_and_never_counts_the_fake() -> None:
    assert doctor.check_system({"fake": system(True), "macos": system(True)}).outcome == "ok"
    result = doctor.check_system({"fake": system(True), "macos": system(False, "needs macOS")})
    assert result.outcome == "problem" and "needs macOS" in result.found and result.advice
    assert doctor.check_system({}).outcome == "problem"


def test_backends_without_a_gpu_are_a_warning() -> None:
    assert doctor.check_backends({"fake": backend(True), "mlx": backend(True)}).outcome == "ok"
    slow = doctor.check_backends({"mlx": backend(True, "MLX uses the CPU and is slow")})
    assert slow.outcome == "warning" and "slow" in slow.found
    assert doctor.check_backends({"mlx": backend(False, "not installed")}).outcome == "problem"
    assert doctor.check_backends({"fake": backend(True)}).outcome == "problem"


def test_prs_05_missing_or_low_memory_is_a_warning(platform: FakePlatform) -> None:
    assert doctor.check_memory(platform).outcome == "ok"
    platform.available = platform.total // 10
    assert "Close other programs" in doctor.check_memory(platform).advice
    platform.available = None
    missing = doctor.check_memory(platform)
    assert missing.outcome == "warning" and "missing" in missing.found
    platform.available, platform.process_bytes = 12 * 1024 * MIB, None
    assert doctor.check_memory(platform).outcome == "warning"


def test_prs_05_pressure_without_a_source_or_signal_is_a_warning(tmp_path: Path) -> None:
    assert doctor.check_pressure(FakePlatform(tmp_path)).outcome == "ok"
    estimated = doctor.check_pressure(FakePlatform(tmp_path, pressure_source="estimated"))
    assert estimated.outcome == "warning" and "build.sh" in estimated.advice

    class Stopped(FakePlatform):
        async def pressure_events(self) -> AsyncIterator[PressureEvent]:
            no_events: tuple[PressureEvent, ...] = ()
            for event in no_events:
                yield event

    assert "no signal" in doctor.check_pressure(Stopped(tmp_path)).found

    class Busy(FakePlatform):
        async def pressure_events(self) -> AsyncIterator[PressureEvent]:
            yield PressureEvent(0.0, PressureLevel.CRITICAL)

    assert "critical" in doctor.check_pressure(Busy(tmp_path)).found


def test_a_silent_pressure_source_is_given_up_and_closed(tmp_path: Path) -> None:
    closed: list[bool] = []

    class Silent(FakePlatform):
        async def pressure_events(self) -> AsyncIterator[PressureEvent]:
            try:
                await asyncio.Event().wait()
                yield PressureEvent(0.0, PressureLevel.NORMAL)
            finally:
                closed.append(True)

    result = doctor.check_pressure(Silent(tmp_path), timeout_s=0.01)
    assert result.outcome == "warning" and closed


def test_private_files_leave_nothing_behind(platform: FakePlatform) -> None:
    assert doctor.check_private_files(platform).outcome == "ok"
    assert not [p for p in platform.root.rglob("*") if p.is_file()]


def test_private_files_that_are_not_private_are_a_problem(tmp_path: Path) -> None:
    class Open(FakePlatform):
        def is_private(self, path: Path) -> bool:
            return False

    class Refusing(FakePlatform):
        def write_private(self, path: Path, data: bytes) -> None:
            raise PermissionError(f"secret place {path}")

    assert doctor.check_private_files(Open(tmp_path)).outcome == "problem"
    refused = doctor.check_private_files(Refusing(tmp_path))
    assert refused.outcome == "problem" and str(tmp_path) not in refused.found


@pytest.mark.parametrize(("free", "outcome"), [(1, "problem"), (5, "warning"), (50, "ok")])
def test_disk_space_works_before_the_folder_exists(tmp_path: Path, free: int, outcome: str) -> None:
    asked: list[Path] = []

    def free_bytes(path: Path) -> int:
        asked.append(path)
        return free * GIB

    assert doctor.check_disk(tmp_path / "a" / "models", free_bytes).outcome == outcome
    assert asked == [tmp_path]
    assert doctor.check_disk(tmp_path).found


@pytest.fixture
def answer() -> Iterator[tuple[int, list[bytes]]]:
    """A server on a free port, and the body it returns."""
    body = [b""]

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            self.end_headers()
            self.wfile.write(body[0])

        def log_message(self, format: str, *args: object) -> None:
            pass

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        yield server.server_port, body
        server.shutdown()
        thread.join()


def test_a_used_port_says_who_uses_it(answer: tuple[int, list[bytes]]) -> None:
    port, body = answer
    body[0] = b'{"status":"ok"}'
    assert "running" in doctor.check_port(port).found
    body[0] = b"<html>"
    other = doctor.check_port(port)
    assert other.outcome == "problem" and str(port) in other.found


def test_a_free_port_is_ok() -> None:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
        assert doctor.check_port(port).outcome == "problem", "bound but not listening"
    assert doctor.check_port(port).outcome == "ok"


def test_a_broken_check_hides_its_message() -> None:
    def broken() -> Result:
        raise RuntimeError("/Users/me/secret")

    result = doctor.run_check(broken)
    assert result.outcome == "problem" and "secret" not in result.found
    assert doctor.without_home("cannot open /home/me/x", Path("/home/me")) == "cannot open ~/x"


def test_the_command_prints_every_check(
    monkeypatch: pytest.MonkeyPatch, platform: FakePlatform
) -> None:
    monkeypatch.setattr(wiring, "platform", lambda: platform)
    monkeypatch.setattr(
        wiring, "doctor_checks", lambda: [("Keys", lambda: Result("warning", "none", "Make one."))]
    )
    result = CliRunner().invoke(build_app(), ["doctor"])
    for name in ("System", "Model library", "Port", "Memory", "Private files", "Disk", "Keys"):
        assert re.search(rf"^(ok|warning|problem) +{name}", result.stdout, re.MULTILINE), name
    assert "Make one." in result.stdout and str(platform.root) not in result.stdout
    assert result.exit_code == int("problem" in result.stdout.split("\n\n")[0])


def test_the_command_works_without_an_adapter(monkeypatch: pytest.MonkeyPatch) -> None:
    def none() -> FakePlatform:
        raise wiring.SetupProblem("none")

    monkeypatch.setattr(wiring, "platform", none)
    monkeypatch.setattr(discovery, "platforms", lambda: {})
    result = CliRunner().invoke(build_app(), ["doctor"])
    assert result.exit_code == 1 and "System" in result.stdout
