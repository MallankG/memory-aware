"""Clients that use nothing but the public HTTP API."""

import json
import shutil
import socket
import subprocess
import threading
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

import httpx
from openai import DefaultHttpxClient, OpenAI

type Json = dict[str, Any]


@dataclass(slots=True)
class Transcript:
    """What one streamed reply consisted of. Times are monotonic seconds."""

    status: int = 0
    headers: Mapping[str, str] = field(default_factory=dict)
    text: str = ""
    comments: list[str] = field(default_factory=list)
    error: Json | None = None
    """The `error` object of the envelope, from the body or from an error event."""
    finish: str | None = None
    usage: Json | None = None
    done: bool = False
    """The stream ended with [DONE]."""
    text_at: list[float] = field(default_factory=list)
    ended_at: float = 0.0

    @property
    def code(self) -> str | None:
        return None if self.error is None else self.error["code"]

    @property
    def complete(self) -> bool:
        return self.status == 200 and self.error is None and self.done

    def line(self, line: str) -> None:
        """Take one line of a server-sent event stream."""
        if line.startswith(":"):
            self.comments.append(line[1:].strip())
        if not line.startswith("data:"):
            return
        assert not self.done, "data after [DONE]"
        assert self.error is None, "data after an error"
        data = line[5:].strip()
        if data == "[DONE]":
            self.done = True
            return
        event = json.loads(data)
        if "error" in event:
            self.error = event["error"]
            return
        self.usage = event.get("usage") or self.usage
        for choice in event["choices"]:
            if piece := choice["delta"].get("content"):
                self.text += piece
                self.text_at.append(time.monotonic())
            self.finish = choice.get("finish_reason") or self.finish


class Stream(threading.Thread):
    """Reads one streamed reply in the background."""

    def __init__(self, url: str, key: str, body: Json, headers: Mapping[str, str]) -> None:
        super().__init__(daemon=True)
        self.result = Transcript()
        self._request = {
            "url": f"{url}/v1/chat/completions",
            "json": {**body, "stream": True},
            "headers": {"Authorization": f"Bearer {key}", **headers},
        }
        self._changed = threading.Condition()
        self._failure: Exception | None = None
        self._client = httpx.Client(trust_env=False, timeout=httpx.Timeout(10, read=None))
        self.start()

    def run(self) -> None:
        try:
            with self._client.stream("POST", **self._request) as response:  # type: ignore[arg-type]
                self._note(status=response.status_code, headers=dict(response.headers))
                if response.status_code != 200:
                    self.result.error = json.loads(response.read())["error"]
                for line in response.iter_lines():
                    with self._changed:
                        self.result.line(line)
                        self._changed.notify_all()
        except (httpx.HTTPError, AssertionError, ValueError, KeyError) as error:
            self._failure = error
        finally:
            self.result.ended_at = time.monotonic()
            self._client.close()
            with self._changed:
                self._changed.notify_all()

    def _note(self, **values: object) -> None:
        with self._changed:
            for name, value in values.items():
                setattr(self.result, name, value)
            self._changed.notify_all()

    def wait_text(self, timeout_s: float) -> Transcript:
        """Return at the first text."""
        return self._wait(lambda: bool(self.result.text), "text", timeout_s)

    def wait_comment(self, part: str, timeout_s: float) -> Transcript:
        """Return once a comment of the stream contains `part`."""
        return self._wait(lambda: any(part in c for c in self.result.comments), part, timeout_s)

    def wait_end(self, timeout_s: float) -> Transcript:
        self.join(timeout_s)
        assert not self.is_alive(), f"no end after {timeout_s:g} s, got {self.result}"
        if self._failure is not None:
            raise AssertionError(f"the stream broke, got {self.result}") from self._failure
        return self.result

    def _wait(self, condition: Any, what: str, timeout_s: float) -> Transcript:
        with self._changed:
            self._changed.wait_for(lambda: condition() or self.result.ended_at, timeout_s)
            assert condition(), f"no {what} within {timeout_s:g} s, got {self.result}"
        return self.result


def raw_request(port: int, key: str, body: Json, id: str) -> socket.socket:
    """Send a request and read nothing. Closing the socket is a client that hangs up."""
    data = json.dumps({**body, "stream": True}).encode()
    head = (
        "POST /v1/chat/completions HTTP/1.1\r\n"
        f"Host: 127.0.0.1:{port}\r\nAuthorization: Bearer {key}\r\nX-Request-ID: {id}\r\n"
        f"Content-Type: application/json\r\nContent-Length: {len(data)}\r\n\r\n"
    )
    client = socket.socket()
    # Small, so that a server notices soon that nobody reads.
    client.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 2048)
    client.settimeout(30)
    client.connect(("127.0.0.1", port))
    client.sendall(head.encode() + data)
    return client


def openai_client(url: str, key: str) -> OpenAI:
    """The official Python client. Only address and key are set, plus no retries or proxies."""
    return OpenAI(
        base_url=f"{url}/v1",
        api_key=key,
        max_retries=0,
        http_client=DefaultHttpxClient(trust_env=False, timeout=120),
    )


def curl(url: str, key: str, path: str, body: Json | None = None, timeout_s: int = 120) -> str:
    """The second client: the curl that comes with macOS, Windows and most Linux systems."""
    program = shutil.which("curl")
    assert program is not None, "curl is missing on this machine"
    command = [program, "--silent", "--show-error", "--no-buffer", "--noproxy", "*"]
    command += ["--max-time", str(timeout_s), "--header", f"Authorization: Bearer {key}"]
    if body is not None:
        command += ["--header", "Content-Type: application/json", "--data-binary", "@-"]
    result = subprocess.run(
        [*command, f"{url}{path}"],
        input=None if body is None else json.dumps(body).encode(),
        capture_output=True,
        timeout=timeout_s + 10,
        check=False,
    )
    assert result.returncode == 0, result.stderr.decode(errors="replace")
    return result.stdout.decode("utf-8")


def transcript(lines: Iterable[str]) -> Transcript:
    result = Transcript(status=200)
    for line in lines:
        result.line(line)
    return result
