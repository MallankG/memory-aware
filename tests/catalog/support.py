"""A small file server that stands in for the Hub, and generated models."""

import hashlib
import random
import sys
import threading
import urllib.request
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from engine_app.catalog import Artifact, CatalogFile, ModelCatalog, ModelEntry
from engine_app.catalog.download import HttpsRedirects, OpenUrl, Response
from engine_app.contracts.requests import ModelProfile

MIB = 1024 * 1024
HUB = "https://huggingface.co"
REVISION = "a" * 40
CONTENT = {
    "config.json": b'{"model_type": "test"}',
    "model.safetensors": random.Random(1).randbytes(3 * MIB + 17),
    "tokenizer.json": random.Random(2).randbytes(5000),
}
GGUF = {"tiny-q4.gguf": random.Random(3).randbytes(2000)}


def artifact(content: Mapping[str, bytes], backend: str, revision: str = REVISION) -> Artifact:
    return Artifact(
        repository=f"owner/tiny-{backend}",
        revision=revision,
        format="test",
        license="Apache-2.0",
        license_url="https://example.org/license",
        files=tuple(
            CatalogFile(name, len(data), hashlib.sha256(data).hexdigest())
            for name, data in content.items()
        ),
        entry=next((name for name in content if name.endswith(".gguf")), None),
    )


def model(revision: str = REVISION, content: Mapping[str, bytes] = CONTENT) -> ModelEntry:
    return ModelEntry(
        alias="tiny",
        title="Tiny",
        profile=ModelProfile(max_output_tokens=7),
        artifacts={
            "mlx": artifact(content, "mlx", revision),
            "llamacpp": artifact(GGUF, "llamacpp"),
        },
        other_names=("small",),
    )


class Hub(ThreadingHTTPServer):
    """Serves CONTENT. A test changes the fields to make it misbehave."""

    daemon_threads = True

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _Handler)
        self.content: dict[str, bytes] = {**CONTENT, **GGUF}
        self.requests: list[tuple[str, str | None]] = []
        """File name and Range header."""
        self.cut_after: dict[str, int] = {}
        """Close the connection once after this many body bytes."""
        self.hold_after: dict[str, int] = {}
        """Send this many body bytes, then wait for `release`."""
        self.release = threading.Event()
        self.ranges = True
        self.send_length = True
        self.redirect_to: str | None = None
        self.status: int | None = None

    def asked_for(self, name: str) -> list[str | None]:
        return [span for file, span in self.requests if file == name]


class _Handler(BaseHTTPRequestHandler):
    server: Hub

    def log_message(self, format: str, *args: object) -> None: ...

    def do_GET(self) -> None:
        hub, name = self.server, self.path.rsplit("/", 1)[1]
        span = self.headers.get("Range")
        hub.requests.append((name, span))
        if hub.status is not None:
            self.send_error(hub.status)
            return
        if hub.redirect_to is not None:
            self.send_response(302)
            self.send_header("Location", hub.redirect_to)
            self.end_headers()
            return
        data = hub.content[name]
        start = int(span.removeprefix("bytes=").rstrip("-")) if span and hub.ranges else 0
        body = data[start:]
        self.send_response(206 if start else 200)
        if start:
            self.send_header("Content-Range", f"bytes {start}-{len(data) - 1}/{len(data)}")
        if hub.send_length:
            self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if (cut := hub.cut_after.pop(name, None)) is not None:
            body = body[:cut]
        hold = hub.hold_after.get(name, 0)
        try:
            self.wfile.write(body[:hold])
            if hold:
                hub.release.wait(30)
            self.wfile.write(body[hold:])
        except OSError:
            pass  # The client left.


@contextmanager
def running_hub() -> Iterator[Hub]:
    hub = Hub()
    thread = threading.Thread(target=hub.serve_forever, kwargs={"poll_interval": 0.01})
    thread.start()
    try:
        yield hub
    finally:
        hub.release.set()
        hub.shutdown()
        thread.join()
        hub.server_close()


def local(port: int) -> OpenUrl:
    """Sends requests for the Hub to the local server. Redirects follow the real rules."""

    def open_url(url: str, headers: Mapping[str, str]) -> Response:
        assert url.startswith(f"{HUB}/owner/")
        request = urllib.request.Request(
            f"http://127.0.0.1:{port}{url.removeprefix(HUB)}", headers=dict(headers)
        )
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), HttpsRedirects)
        response: Response = opener.open(request, timeout=30)
        return response

    return open_url


def main(models: str, port: str) -> None:
    """A second process that pulls and says how far it is."""
    said = set()

    def say(word: str) -> None:
        if word not in said:
            said.add(word)
            print(word, flush=True)

    catalog = ModelCatalog(Path(models), [model()], local(int(port)))
    catalog.pull(
        "tiny",
        "mlx",
        progress=lambda done, total: say("progress") if done > MIB else None,
        waiting=lambda: say("waiting"),
    )
    say("done")


if __name__ == "__main__":
    main(*sys.argv[1:])
