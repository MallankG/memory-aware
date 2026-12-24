"""The whole service as a user runs it: the `engine` command and the public HTTP API.

The fake backend is the default. To use a real model that is installed on this machine:

    ENGINE_E2E_MODEL=coder-7b uv run pytest tests/e2e -v -s

Then the real platform, the real folders of this user and saved measurements are used. Keys are
created for the run and revoked after it.
"""

import json
import os
import shutil
import socket
import sys
import time
import uuid
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Literal

import httpx
import psutil
import pytest
from e2e.clients import Json, Stream
from e2e.processes import Child

# ---------------------------------------------------------------------------------------------
# WIRING. Everything here depends on WP-09 to WP-14. See docs/handoff/WP-15.md.

SERVICE_EXISTS = False
"""The one switch. Set it to True when `engine serve` works, then remove it and `needs_service`."""

FAKE_ROOT = "ENGINE_FAKE_ROOT"
"""Folder of the fake platform, shared by all commands and processes. Selects that platform.

The fake platform must then use the real clock and read the pressure level from PRESSURE_FILE.
"""
FAKE_STEP = "ENGINE_FAKE_STEP_S"
"""Seconds that one step of the fake backend takes, so that work overlaps as in real life."""
PRESSURE_FILE = "pressure"
"""Holds one word: normal, warning, critical, or stop to end the signal."""
WORKER_MODULE = "engine_app.worker"
"""Appears in the command line of the worker process and not in that of the gateway."""
STATUS_PAGE = "/"


def key_from(output: str) -> str:
    """The key that `engine key create` or `engine key show-admin` prints: the last word."""
    return output.split()[-1]


def settings_text(settings: Mapping[str, Any]) -> str:
    """TOML in the format of PRD section 10."""
    simple = [f"{k} = {json.dumps(v)}" for k, v in settings.items() if not isinstance(v, dict)]
    for name, table in settings.items():
        if isinstance(table, dict):
            simple += [f"\n[{name}]", *(f"{k} = {json.dumps(v)}" for k, v in table.items())]
    return "\n".join(simple) + "\n"


# ---------------------------------------------------------------------------------------------

REAL_MODEL = os.environ.get("ENGINE_E2E_MODEL")
MODEL = REAL_MODEL or "fake"
SLOWER = 20 if REAL_MODEL else 1
"""Real models need more time for the same work."""
START_S = 60.0 * (5 if REAL_MODEL else 1)
STEP_S = 0.005
SOON_S = 15.0
"""For things that take moments, on a slow CI machine."""
REPLY_S = 60.0 * SLOWER
STOP_S = 45.0
"""More than the grace period of 15 seconds."""
CALIBRATE_S = 3600.0 if REAL_MODEL else 120.0

type ServiceClassName = Literal["interactive", "normal", "background"]
type Level = Literal["normal", "warning", "critical", "stop"]

needs_service = pytest.mark.skipif(
    not SERVICE_EXISTS,
    reason="waits for WP-09 to WP-14: set SERVICE_EXISTS in tests/e2e/service.py",
)
fake_only = pytest.mark.skipif(REAL_MODEL is not None, reason="needs the fake backend")


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port: int = probe.getsockname()[1]
        return port


def words(tokens: int, seed: int = 0) -> str:
    """A prompt of about this many tokens. The fake counts bytes, real models count words."""
    vocabulary = ["red", "blue", "green", "gold", "black", "white", "brown", "pink"]
    count = tokens if REAL_MODEL else tokens // 6
    return " ".join(vocabulary[(i * (seed + 3) + i // 7) % 8] for i in range(max(1, count)))


LONG_TASK = "Count from 1 to 3000 in digits, with a space between the numbers. Do not stop early."
"""The fake always writes up to the limit. A real model needs a reason to write for long."""


class Installation:
    """What stays between runs of the service: folders, keys, models and measurements."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.root = folder / "root"
        self.root.mkdir(parents=True)
        self._names: list[str] = []
        self._commands = 0
        self.keys: dict[str, str] = {}
        """Every key that was created, by client name."""
        self.set_pressure("normal")

    def environment(self, extra: Mapping[str, str] | None = None) -> dict[str, str]:
        """No proxy answers, so any attempt to download something fails."""
        env = {k: v for k, v in os.environ.items() if not k.startswith("ENGINE_")}
        dead = "http://127.0.0.1:9"
        for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
            env[name] = env[name.lower()] = dead
        if REAL_MODEL is None:
            env[FAKE_ROOT] = str(self.root)
        elif sys.platform == "darwin":
            env["ENGINE_PRESSURE_HELPER"] = str(self._helper())
        return {**env, **(extra or {})}

    def _helper(self) -> Path:
        """Stands in for the macOS helper, so that pressure can be simulated without sudo."""
        file = self.folder / "pressure-helper"
        if not file.exists():
            file.write_text(
                f"#!{sys.executable}\n"
                "import pathlib, select, sys\n"
                "while not select.select([sys.stdin], [], [], 0.2)[0]:\n"
                f"    level = pathlib.Path({str(self.root / PRESSURE_FILE)!r}).read_text()\n"
                "    if level == 'stop':\n"
                "        break\n"
                "    print(level, flush=True)\n"
            )
            file.chmod(0o700)
        return file

    def set_pressure(self, level: Level) -> None:
        file = self.root / PRESSURE_FILE
        part = file.with_suffix(".part")
        part.write_text(level)
        part.replace(file)

    def spawn(self, *arguments: str, extra: Mapping[str, str] | None = None) -> Child:
        """Start the installed `engine` command, as a user would."""
        program = shutil.which("engine", path=str(Path(sys.executable).parent))
        assert program is not None, "the engine command is not installed. Run: uv sync"
        self._commands += 1
        log = self.folder / f"{self._commands:02}-{arguments[0]}.log"
        return Child([program, *arguments], log, self.environment(extra))

    def run(self, *arguments: str, timeout_s: float = 60.0) -> str:
        """Run a command that must succeed and return what it printed."""
        code, output = self.attempt(*arguments, timeout_s=timeout_s)
        assert code == 0, f"engine {arguments[0]} ended with {code}:\n{output}"
        return output

    def attempt(self, *arguments: str, timeout_s: float = 60.0) -> tuple[int, str]:
        child = self.spawn(*arguments)
        try:
            code = child.wait(timeout_s)
            child.wait_gone(SOON_S)
            return code, child.output()
        finally:
            child.kill()

    def create_key(self, service_class: ServiceClassName, name: str | None = None) -> str:
        name = name or f"e2e-{service_class}-{uuid.uuid4().hex[:8]}"
        self._names.append(name)
        self.keys[name] = key_from(self.run("key", "create", name, "--class", service_class))
        return self.keys[name]

    def revoke_key(self, name: str) -> None:
        self.run("key", "revoke", name)
        self._names.remove(name)

    def operator_key(self) -> str:
        return key_from(self.run("key", "show-admin"))

    def calibrate(self) -> None:
        self.run("calibrate", MODEL, *self.backend_options(), timeout_s=CALIBRATE_S)

    @staticmethod
    def backend_options() -> tuple[str, ...]:
        return () if REAL_MODEL else ("--backend", "fake")

    def close(self) -> None:
        for name in list(self._names):
            self.revoke_key(name)


class Service:
    """One run of `engine serve`."""

    def __init__(
        self,
        installation: Installation,
        settings: Mapping[str, Any] | None = None,
        *options: str,
        step_s: float = STEP_S,
    ) -> None:
        self.installation = installation
        self.port = free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        file = installation.folder / f"settings-{self.port}.toml"
        file.write_text(settings_text(settings or {}), encoding="utf-8")
        self.child = installation.spawn(
            "serve",
            MODEL,
            *("--port", str(self.port), "--config", str(file)),
            *(*installation.backend_options(), *options),
            extra=None if REAL_MODEL else {FAKE_STEP: str(step_s)},
        )
        self.http = httpx.Client(base_url=self.url, trust_env=False, timeout=30)

    def wait_ready(self) -> None:
        self.child.wait_until(self.is_ready, START_S, "ready")

    def is_ready(self) -> bool:
        try:
            return self.http.get("/readyz").status_code == 200
        except httpx.TransportError:
            return False

    def worker(self) -> psutil.Process:
        """The process that owns the model. On Windows, launchers have the same command line."""
        found = [p for p in self.child.members() if WORKER_MODULE in " ".join(p.cmdline())]
        assert found, "no worker process is running"
        return max(found, key=lambda p: p.memory_info().rss)

    def stop(self, timeout_s: float = STOP_S) -> int:
        """Ask politely and return the exit code. Nothing may be left."""
        self.child.terminate()
        code = self.child.wait(timeout_s)
        self.child.wait_gone(SOON_S)
        return code

    def close(self) -> None:
        self.http.close()
        self.child.kill()

    # Requests

    def stream(
        self,
        key: str,
        prompt: str,
        max_tokens: int = 64,
        *,
        id: str | None = None,
        queue_events: bool = True,
        **body: Any,
    ) -> Stream:
        headers = {"X-Queue-Events": "1"} if queue_events else {}
        if id is not None:
            headers["X-Request-ID"] = id
        return Stream(self.url, key, self.body(prompt, max_tokens, **body), headers)

    def post(
        self, key: str, body: Json, headers: Mapping[str, str] | None = None
    ) -> httpx.Response:
        return self.http.post(
            "/v1/chat/completions",
            json=body,
            headers={"Authorization": f"Bearer {key}", **(headers or {})},
            timeout=REPLY_S,
        )

    @staticmethod
    def body(prompt: str, max_tokens: int = 64, **more: Any) -> Json:
        return {
            "model": MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0,
            **more,
        }

    def get(self, key: str, path: str) -> httpx.Response:
        return self.http.get(path, headers={"Authorization": f"Bearer {key}"})

    def request(self, key: str, id: str) -> Json:
        response = self.get(key, f"/api/requests/{id}")
        assert response.status_code == 200, response.text
        result: Json = response.json()
        return result

    def wait_request(self, key: str, id: str, *states: str, timeout_s: float = SOON_S) -> Json:
        """Wait until a request is in one of these states."""
        return self._wait_for(
            lambda: self.get(key, f"/api/requests/{id}"),
            lambda found: found.get("state") in states,
            f"{id} to be {' or '.join(states)}",
            timeout_s,
        )

    def status(self, operator: str) -> Json:
        response = self.get(operator, "/api/status")
        assert response.status_code == 200, response.text
        result: Json = response.json()
        return result

    def wait_status(
        self, operator: str, condition: Callable[[Json], bool], what: str, timeout_s: float = SOON_S
    ) -> Json:
        return self._wait_for(lambda: self.get(operator, "/api/status"), condition, what, timeout_s)

    def _wait_for(
        self,
        ask: Callable[[], httpx.Response],
        condition: Callable[[Json], bool],
        what: str,
        timeout_s: float,
    ) -> Json:
        deadline = time.monotonic() + timeout_s
        while True:
            response = ask()
            if response.status_code == 200 and condition(found := response.json()):
                result: Json = found
                return result
            if time.monotonic() > deadline:
                raise self.child.error(f"no {what} in {timeout_s:g} s. Last: {response.text}")
            time.sleep(0.02)


type StartService = Callable[..., Service]
