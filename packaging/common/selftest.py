"""Checks an installed program with its own Python. Needs no network.

    python selftest.py                 no model needed
    python selftest.py --serve ALIAS   also starts the service with an installed, measured model
    python selftest.py --offline ...   fails if this computer can reach the internet

Without --serve, the replies come from the simulated model. They prove that the parts start,
not that a real model works.
"""

import argparse
import asyncio
import http.client
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
from contextlib import suppress
from pathlib import Path

from engine_app import discovery
from engine_app.backends.fake.backend import FAKE_MODEL
from engine_app.catalog import default_backend
from engine_app.catalog.entries import builtin_models
from engine_app.cli.wiring import platform
from engine_app.contracts.memory import MIB, UNIFIED
from engine_app.contracts.requests import Limits, Settings
from engine_app.gateway.app.service import Service
from engine_app.gateway.app.supervisor import worker_command
from engine_app.gateway.auth.authenticator import KeyAuthenticator
from engine_app.gateway.auth.store import KeyStore
from engine_app.gateway.operator.registry import Registry
from engine_app.platforms.common.system_clock import SystemClock
from engine_app.platforms.fake.platform import FakePlatform
from engine_app.worker.measuring import MeasureJob, measure_in_child

ROOT = Path(__file__).resolve().parent
START_S = 60.0
MODEL_START_S = 600.0
if sys.platform == "win32":
    # Not engine.cmd: cmd.exe would answer the stop signal with a question.
    ENGINE = [sys.executable, "-I", "-B", "-c", "from engine_app.cli.main import main; main()"]
    GROUP, STOP = subprocess.CREATE_NEW_PROCESS_GROUP, signal.CTRL_BREAK_EVENT
else:
    ENGINE = [str(ROOT / "bin" / "engine")]
    GROUP, STOP = 0, signal.SIGTERM
PAGE = ("/", "/ui/app.js", "/ui/style.css", "/ui/icon.svg")


def check_program_folder() -> str:
    import engine_app

    for where in (engine_app.__file__, sys.executable):
        assert Path(where).resolve().is_relative_to(ROOT), f"{where} is outside {ROOT}"
    return f"everything runs from {ROOT}"


def check_discovery() -> str:
    here = platform()  # Fails with a readable reason on an unsupported system.
    name = default_backend()
    found = discovery.backends()[name].probe()
    assert found.ok, found.reason
    detail = f" ({found.reason})" if found.reason else ""
    return f"{type(here).__name__}, {name}{detail}, pressure signal {here.pressure_source}"


def check_catalog() -> str:
    return f"{len(builtin_models())} models in the list"


def check_measuring_process() -> str:
    job = MeasureJob(FAKE_MODEL, {UNIFIED: 3072 * MIB}, Limits(max_active=2))
    assert measure_in_child(job).complete
    return "a child process measured the simulated model"


def check_service() -> str:
    with tempfile.TemporaryDirectory() as folder:
        # The simulated worker keeps its files in the current folder.
        before = Path.cwd()
        os.chdir(folder)
        try:
            return asyncio.run(_simulated_service(Path(folder)))
        finally:
            os.chdir(before)


async def _simulated_service(folder: Path) -> str:
    clock = SystemClock()
    here = FakePlatform(folder, clock)
    service = Service(
        settings=Settings(model="fake", port=0),
        model=FAKE_MODEL,
        authenticator=KeyAuthenticator(KeyStore(here)),
        registry=Registry(clock),
        platform=here,
        clock=clock,
        command=worker_command("fake"),
    )
    running = asyncio.create_task(service.run())
    try:
        await asyncio.to_thread(_wait_ready, service.port, START_S)
        for path in PAGE:
            status, body = await asyncio.to_thread(_get, service.port, path)
            assert status == 200 and body, f"{path} gave {status}"
    finally:
        service.stop()
        await running
    return "the service, its worker process and the status page work"


def _get(port: int, path: str) -> tuple[int, bytes]:
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        connection.request("GET", path)
        reply = connection.getresponse()
        return reply.status, reply.read()
    finally:
        connection.close()


def _wait_ready(port: int, seconds: float, child: subprocess.Popen[bytes] | None = None) -> None:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        assert child is None or child.poll() is None, "engine serve ended by itself"
        try:
            if _get(port, "/readyz")[0] == 200:
                return
        except OSError:
            pass
        time.sleep(0.2)
    raise AssertionError(f"not ready after {seconds:.0f} seconds")


def check_real_model(alias: str) -> str:
    """Creates a key, starts the installed command, asks one question and stops the service."""
    name = f"selftest-{os.getpid()}"
    made = subprocess.run(
        [*ENGINE, "key", "create", name, "--class", "interactive"],
        capture_output=True, text=True, check=True,
    )  # fmt: skip
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    child = subprocess.Popen([*ENGINE, "serve", alias, "--port", str(port)], creationflags=GROUP)
    try:
        _wait_ready(port, MODEL_START_S, child)
        text = _ask(port, made.stdout.strip(), alias)
        assert text.strip(), "the reply is empty"
    finally:
        child.send_signal(STOP)
        try:
            child.wait(60)
        except subprocess.TimeoutExpired:
            child.kill()
        subprocess.run([*ENGINE, "key", "revoke", name], capture_output=True, check=True)
    return f"{alias} answered {len(text)} characters"


def _ask(port: int, key: str, alias: str) -> str:
    question = {"role": "user", "content": "Write a short greeting."}
    body = json.dumps({"model": alias, "messages": [question], "max_tokens": 32})
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=300)
    try:
        headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
        connection.request("POST", "/v1/chat/completions", body, headers)
        reply = connection.getresponse()
        assert reply.status == 200, f"the question gave status {reply.status}"
        return str(json.loads(reply.read())["choices"][0]["message"]["content"])
    finally:
        connection.close()


def _start_loopback() -> None:
    """A separate network of Linux, as check.sh makes, begins with 127.0.0.1 switched off."""
    if sys.platform == "linux":
        import fcntl
        import struct

        set_flags, up = 0x8914, 0x1
        with socket.socket() as any_socket, suppress(PermissionError):
            fcntl.ioctl(any_socket, set_flags, struct.pack("16sh14x", b"lo", up))


def check_offline() -> str:
    _start_loopback()
    for address in ("1.1.1.1", "8.8.8.8"):
        try:
            socket.create_connection((address, 443), timeout=3).close()
        except OSError:
            continue
        raise AssertionError("this computer is still connected to the internet")
    return "no connection to the internet"


def main() -> int:
    parser = argparse.ArgumentParser(prog="selftest")
    parser.add_argument("--serve", metavar="ALIAS")
    parser.add_argument("--offline", action="store_true")
    options = parser.parse_args()
    checks = [check_offline] if options.offline else []
    checks += [
        check_program_folder,
        check_discovery,
        check_catalog,
        check_measuring_process,
        check_service,
    ]
    if options.serve:
        checks.append(lambda: check_real_model(options.serve))
    failed = 0
    for check in checks:
        try:
            print(f"ok      {check()}", flush=True)
        except Exception as error:
            failed += 1
            print(f"FAILED  {type(error).__name__}: {error}", flush=True)
    if not options.serve:
        print("skipped a real model. Use --serve ALIAS")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
