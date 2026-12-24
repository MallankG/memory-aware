"""Frames for server-sent events, and the bounded buffer between worker and client."""

import asyncio
import json
from collections import deque

from engine_app.contracts.enums import ReasonCode


def data_frame(payload: object) -> bytes:
    """The JSON is plain ASCII, so no reader can split a character."""
    return b"data: " + json.dumps(payload, separators=(",", ":")).encode("ascii") + b"\n\n"


DONE_FRAME = b"data: [DONE]\n\n"


def queue_frame(reason: ReasonCode | None) -> bytes:
    return f": queued{f' reason={reason.value}' if reason else ''}\n\n".encode("ascii")


class TextJoiner:
    """Makes every piece valid Unicode, even if a surrogate pair arrives in two pieces."""

    def __init__(self) -> None:
        self._held = ""

    def feed(self, text: str) -> str:
        text = self._held + text
        self._held = ""
        if text and "\ud800" <= text[-1] <= "\udbff":
            text, self._held = text[:-1], text[-1]
        return self._repair(text)

    def finish(self) -> str:
        """U+FFFD if half a pair is left over, else nothing."""
        held, self._held = self._held, ""
        return self._repair(held)

    @staticmethod
    def _repair(text: str) -> str:
        try:
            text.encode("utf-8")
            return text
        except UnicodeEncodeError:
            return text.encode("utf-16-le", "surrogatepass").decode("utf-16-le", "replace")


class SlowConsumer(Exception):
    """The client did not read fast enough."""


class StreamBuffer:
    """Frames the client has not taken yet, including those now being sent."""

    def __init__(self, max_events: int, max_bytes: int) -> None:
        self._max_events, self._max_bytes = max_events, max_bytes
        self._frames: deque[bytes] = deque()
        self._events = self._bytes = 0
        self._sending = (0, 0)
        self._closed = False
        self._changed = asyncio.Event()
        self.sent = 0
        """Batches handed over completely. Shows whether the client still reads."""

    @property
    def is_empty(self) -> bool:
        return self._events == 0

    @property
    def is_closed(self) -> bool:
        return self._closed

    def push(self, frame: bytes) -> None:
        # One frame above the byte limit is fine when it is alone.
        if self._events and (
            self._events >= self._max_events or self._bytes + len(frame) > self._max_bytes
        ):
            raise SlowConsumer
        self._append(frame)

    def close(self, *last: bytes) -> None:
        """Add the last frames. They may exceed the limits, because nothing follows them."""
        for frame in last:
            self._append(frame)
        self._closed = True
        self._changed.set()

    def _append(self, frame: bytes) -> None:
        self._frames.append(frame)
        self._events += 1
        self._bytes += len(frame)
        self._changed.set()

    async def wait(self) -> bool:
        """Wait for a frame. False if the buffer closed without one."""
        while not self._frames and not self._closed:
            self._changed.clear()
            await self._changed.wait()
        return bool(self._frames)

    async def take(self) -> bytes | None:
        """Everything held, as one piece. None at the end. Frees the previous piece."""
        events, size = self._sending
        self._events -= events
        self._bytes -= size
        self.sent += events > 0
        self._sending = (0, 0)
        if not await self.wait():
            return None
        batch = b"".join(self._frames)
        self._sending = (len(self._frames), len(batch))
        self._frames.clear()
        return batch
