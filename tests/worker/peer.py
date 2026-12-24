"""TEST ONLY. Plays the gateway at the other end of a worker's pipes."""

import asyncio
import os
import queue
import threading
from collections.abc import Callable
from pathlib import Path

from engine_app.contracts import messages as m
from engine_app.contracts.enums import ServiceClass
from engine_app.contracts.requests import ChatMessage, ModelRef

CHILD = str(Path(__file__).with_name("child.py"))
MODEL = ModelRef("fake", "fake", Path("x"), "0")
PATIENCE_S = 30.0


def submit(request_id: str, tokens: int = 8, text: str = "hi there") -> m.Submit:
    return m.Submit(
        request_id=request_id,
        client_id="c",
        service_class=ServiceClass.NORMAL,
        messages=(ChatMessage("user", text),),
        max_output_tokens=tokens,
    )


async def eventually(done: Callable[[], bool]) -> None:
    """Wait for something that another process causes."""
    for _ in range(int(PATIENCE_S / 0.01)):
        if done():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("it did not happen in time")


class Peer:
    def __init__(self, to_worker: int, from_worker: int) -> None:
        self._to_worker = to_worker
        self._from_worker = from_worker
        self._incoming: queue.Queue[m.ToGateway | None] = queue.Queue()
        self.seen: list[m.ToGateway] = []
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()

    def _read(self) -> None:
        reader = m.FrameReader()
        while data := os.read(self._from_worker, 65536):
            for body in reader.feed(data):
                self._incoming.put(m.decode_for_gateway(body))
        self._incoming.put(None)

    def finish(self) -> None:
        """Call once the worker has ended and before its pipes are closed."""
        self._reader.join(PATIENCE_S)

    def send(self, *messages: m.ToWorker) -> None:
        for message in messages:
            os.write(self._to_worker, m.encode(message))

    def next(self) -> m.ToGateway | None:
        """None when the worker closed its end."""
        message = self._incoming.get(timeout=PATIENCE_S)
        if message is not None:
            self.seen.append(message)
        return message

    def until(self, wanted: Callable[[m.ToGateway], bool]) -> m.ToGateway:
        while (message := self.next()) is not None:
            if wanted(message):
                return message
        raise AssertionError(f"the worker ended after {[x.type for x in self.seen]}")

    def until_final(self, request_id: str) -> m.Finished | m.Failed:
        found = self.until(
            lambda x: isinstance(x, m.Finished | m.Failed) and x.request_id == request_id
        )
        assert isinstance(found, m.Finished | m.Failed)
        return found

    def until_end(self) -> None:
        while self.next() is not None:
            pass

    def finals(self, request_id: str) -> list[m.Finished | m.Failed]:
        return [
            x
            for x in self.seen
            if isinstance(x, m.Finished | m.Failed) and x.request_id == request_id
        ]

    def load(self, model: ModelRef = MODEL) -> None:
        self.send(m.Hello(), m.Load(model=model))
        self.until(lambda x: isinstance(x, m.Ready))
