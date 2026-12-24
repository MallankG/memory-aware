"""SEC-4: a marker in prompts, replies and keys appears in no log and no file."""

import os
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest
from config.private_platform import PrivatePlatform

from engine_app.contracts.enums import ServiceClass
from engine_app.gateway.auth.store import KeyStore

MARKER = "MARKER-7f3a"
TESTS = Path(__file__).parents[2]


class Gateway:
    def __init__(self, root: Path, logs: str) -> None:
        self.output = root / "output.txt"
        self.store = KeyStore(PrivatePlatform(root))
        with self.output.open("wb") as errors:
            self.process = subprocess.Popen(
                [sys.executable, "-m", "gateway.auth.marker_gateway", str(root), logs],
                env={**os.environ, "PYTHONPATH": str(TESTS), "PYTHONUNBUFFERED": "1"},
                stdout=subprocess.PIPE,
                stderr=errors,
            )
        assert self.process.stdout is not None
        port = int(self.process.stdout.readline())
        self.http = httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=30)

    def stop(self) -> None:
        self.http.post("/test/stop")
        self.http.close()
        assert self.process.wait(30) == 0

    def close(self) -> None:
        self.http.close()
        if self.process.poll() is None:
            self.process.kill()
        self.process.communicate()


@pytest.fixture(params=["safe", "uvicorn"])
def gateway(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[Gateway]:
    """`safe` uses our log settings, `uvicorn` its own. Both at debug level."""
    root = tmp_path / "root"
    root.mkdir()
    running = Gateway(root, request.param)
    yield running
    running.close()


def test_sec_04_the_marker_is_nowhere(gateway: Gateway, tmp_path: Path) -> None:
    http, store = gateway.http, gateway.store
    key, admin = store.create("editor", ServiceClass.NORMAL), store.create_admin()
    headers = {"Authorization": f"Bearer {key}"}

    def chat(fail: str = "", **more: str) -> httpx.Response:
        body = {"text": f"{MARKER} text", "fail": fail}
        return http.post("/test/chat", json=body, headers={**headers, **more})

    assert chat().text == f"{MARKER} text"
    assert MARKER not in chat("before").text
    with pytest.raises(httpx.RemoteProtocolError):
        chat("during")
    # Text that a route or asyncio logs itself is hidden by our settings only.
    safe = gateway.process.args[-1] == "safe"  # type: ignore[index]
    if safe:
        assert chat("logged").status_code == 200
        assert chat("task").status_code == 200
        assert http.get(f"/{MARKER}?q={MARKER}", headers=headers).status_code == 404
    assert chat(Origin=f"http://{MARKER}").status_code == 400
    assert chat(Host=MARKER).status_code == 400
    assert chat(Authorization=f"Bearer {MARKER}").status_code == 401
    broken = http.post("/test/chat", content=f"{{{MARKER}", headers=headers)
    assert broken.status_code == 500 and MARKER not in broken.text

    # `engine key revoke` in this process, while the gateway runs in another.
    store.revoke("editor")
    assert chat().status_code == 401
    gateway.stop()

    files = [p for p in tmp_path.rglob("*") if p.is_file()]
    assert gateway.output in files and store.path in files
    every = "\n".join(p.read_text(errors="replace") for p in files)
    log = gateway.output.read_text(errors="replace")
    assert "A route failed: ValueError" in log
    if safe:
        assert "handled" in log
        assert "a request of" in log, "debug messages were on"
        assert "Task exception was never retrieved" in log
        assert str(tmp_path) not in log and "site-packages" not in log
    assert admin is not None
    for secret in (MARKER, key, key[4:], admin, admin[4:]):
        assert secret not in every
