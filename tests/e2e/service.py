"""The whole service as a user runs it: the `engine` command and the public HTTP API.

The simulated machine of fake_engine.py is the default:

    uv run pytest tests/e2e

With a model that `engine pull` has installed, on macOS:

    ENGINE_E2E_MODEL=coder-7b uv run pytest tests/e2e -v -s

The real run measures memory first and keeps the table in bench-results/e2e-home, so a second
run is quicker. That folder stands for the user's folders, so real keys and settings stay as
they are. Only the installed models are shared, through a link.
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
from e2e import fake_engine
from e2e.clients import Json, Stream
from e2e.processes import Child

from engine_app.platforms.common.directories import standard_paths

WORKER_NAMES = ("engine_app.worker", "fake_engine.py worker", "real_engine.py worker")
"""One of these is in the command line of the worker process, and not in that of the gateway."""


def settings_text(settings: Mapping[str, Any]) -> str:
    """TOML in the format of PRD section 10. A list holds tables."""
    tables = {name: value for name, value in settings.items() if isinstance(value, dict | list)}
    simple = [f"{k} = {json.dumps(v)}" for k, v in settings.items() if k not in tables]
    for name, value in tables.items():
        head = f"[[{name}]]" if isinstance(value, list) else f"[{name}]"
        for table in value if isinstance(value, list) else [value]:
            simple += [
                f"\n{head}",
                *(f"{json.dumps(k)} = {json.dumps(v)}" for k, v in table.items()),
            ]
    return "\n".join(simple) + "\n"


REAL_MODEL = os.environ.get("ENGINE_E2E_MODEL")
MODEL = REAL_MODEL or "fake"
SLOWER = 20 if REAL_MODEL else 1
"""Real models need more time for the same work."""
START_S = 60.0 * (5 if REAL_MODEL else 1)
REAL_HOME = Path(__file__).parents[2] / "bench-results" / "e2e-home"
STEP_S = 0.005
SOON_S = 15.0
"""For things that take moments, on a slow CI machine."""
REPLY_S = 60.0 * SLOWER
STOP_S = 45.0
"""More than the grace period of 15 seconds."""
CALIBRATE_S = 3600.0 if REAL_MODEL else 120.0

type ServiceClassName = Literal["interactive", "normal", "background"]
type Level = Literal["normal", "warning", "critical", "stop"]

fake_only = pytest.mark.skipif(REAL_MODEL is not None, reason="needs the fake backend")


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port: int = probe.getsockname()[1]
        return port


def words(tokens: int, seed: int = 0) -> str:
    """A prompt of about this many tokens. The fake counts bytes, real models count words."""
    vocabulary = ["red", "blue", "green", "gold", "black", "white", "brown", "pink"]
    count = tokens if REAL_MODEL else tokens * 2 // 11
    return " ".join(vocabulary[(i * (seed + 3) + i // 7) % 8] for i in range(max(1, count)))


LONG_TASK = "Count from 1 to 3000 in digits, with a space between the numbers. Do not stop early."
"""The fake always writes up to the limit. A real model needs a reason to write for long."""


class Installation:
    """What stays between runs of the service: folders, keys and measurements."""

    script: Path | None = None if REAL_MODEL else Path(fake_engine.__file__)
    """Stands in for the `engine` command. None for the installed one."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        """Logs and settings files of this test run."""
        self.home = REAL_HOME if REAL_MODEL else folder / "home"
        """Stands for the folders of the user."""
        self.home.mkdir(parents=True, exist_ok=True)
        if REAL_MODEL:
            self.share_models(standard_paths().models)
        self._commands = 0
        self._names: list[str] = []
        self.keys: list[str] = []
        """Every key that was created."""
        self.extra: dict[str, str] = {}
        """Variables for every command."""
        self.set_pressure("normal")

    def share_models(self, models: Path) -> None:
        assert sys.platform != "win32", "on Windows, real models run in tests/e2e/platforms"
        link = self.home / models.relative_to(Path.home())
        link.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        if not link.is_symlink():
            link.symlink_to(models, target_is_directory=True)

    def environment(self, extra: Mapping[str, str] | None = None) -> dict[str, str]:
        """No proxy answers, so a download through one fails."""
        dropped = ("ENGINE_", "XDG_")
        env = {k: v for k, v in os.environ.items() if not k.startswith(dropped)}
        dead = "http://127.0.0.1:9"
        for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
            env[name] = env[name.lower()] = dead
        env["HOME"] = str(self.home)
        if REAL_MODEL is None:
            env[fake_engine.ROOT] = str(self.home)
        elif sys.platform == "darwin":
            env["ENGINE_PRESSURE_HELPER"] = str(self.helper())
        return {**env, **self.extra, **(extra or {})}

    def helper(self) -> Path:
        """Stands in for the macOS helper, so that pressure can be simulated without sudo."""
        file = self.folder / "pressure-helper"
        if not file.exists():
            file.write_text(
                f"#!{sys.executable}\n"
                "import pathlib, select, sys\n"
                "while not select.select([sys.stdin], [], [], 0.2)[0]:\n"
                f"    level = pathlib.Path({str(self._pressure)!r}).read_text()\n"
                "    if level == 'stop':\n"
                "        break\n"
                "    print(level, flush=True)\n"
            )
            file.chmod(0o700)
        return file

    @property
    def _pressure(self) -> Path:
        return self.home / fake_engine.PRESSURE_FILE

    def set_pressure(self, level: Level) -> None:
        file = self._pressure
        part = file.with_suffix(".part")
        part.write_text(level)
        part.replace(file)

    def spawn(self, *arguments: str, extra: Mapping[str, str] | None = None) -> Child:
        """Start the installed `engine` command, as a user would."""
        program: list[str | Path]
        if self.script is not None:
            program = [sys.executable, self.script.resolve()]
        else:
            command = shutil.which("engine", path=str(Path(sys.executable).parent))
            assert command is not None, "the engine command is not installed. Run: uv sync"
            program = [command]
        self._commands += 1
        log = self.folder / f"{self._commands:02}-{arguments[0]}.log"
        return Child([*program, *arguments], log, self.environment(extra))

    def attempt(self, *arguments: str, timeout_s: float = 60.0) -> tuple[int, Child]:
        """Run a command to its end, whatever the result."""
        child = self.spawn(*arguments)
        try:
            code = child.wait(timeout_s)
            child.wait_gone(SOON_S)
            return code, child
        finally:
            child.kill()

    def run(self, *arguments: str, timeout_s: float = 60.0) -> str:
        """Run a command that must succeed and return its standard output."""
        code, child = self.attempt(*arguments, timeout_s=timeout_s)
        if code != 0:
            raise child.error(f"engine {arguments[0]} ended with {code}")
        return child.printed()

    def create_key(self, service_class: ServiceClassName, name: str | None = None) -> str:
        name = name or f"e2e-{service_class}-{uuid.uuid4().hex[:8]}"
        self.keys.append(self.run("key", "create", name, "--class", service_class).strip())
        self._names.append(name)
        return self.keys[-1]

    def revoke_key(self, name: str) -> None:
        self.run("key", "revoke", name)
        self._names.remove(name)

    def operator_key(self) -> str:
        """The key is shown once. A home folder that is used again needs a new one."""
        code, child = self.attempt("key", "show-admin")
        self.keys.append((child.printed() if code == 0 else self.run("key", "reset-admin")).strip())
        return self.keys[-1]

    def calibrate(self, *options: str) -> str:
        return self.run("calibrate", MODEL, *options, timeout_s=CALIBRATE_S)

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
        alias: str | None = MODEL,
    ) -> None:
        """Without an alias, the settings must name the models."""
        self.installation = installation
        self.port = free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        file = installation.folder / f"settings-{self.port}.toml"
        file.write_text(settings_text(settings or {}), encoding="utf-8")
        self.child = installation.spawn(
            "serve",
            *([] if alias is None else [alias]),
            *("--port", str(self.port), "--config", str(file)),
            *options,
            extra=None if REAL_MODEL else {fake_engine.STEP: str(step_s)},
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
        found = self._worker_processes()
        assert found, "no worker process is running"
        return max(found, key=lambda p: p.memory_info().rss)

    def workers(self) -> list[psutil.Process]:
        """One process for each model. A launcher has its worker as a child."""
        found = self._worker_processes()
        parents = {p.ppid() for p in found}
        return [p for p in found if p.pid not in parents]

    def _worker_processes(self) -> list[psutil.Process]:
        return [
            p
            for p in self.child.members()
            if any(name in " ".join(p.cmdline()) for name in WORKER_NAMES)
        ]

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
