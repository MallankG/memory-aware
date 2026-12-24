"""TEST ONLY. The fake worker as a program that sends its reply piece by piece.

The plain fake writes a whole reply at once, so two of them could never overlap. This one
pauses after every message. The number of pieces is the reply limit of the request.
"""

import sys
import time

from engine_app.contracts.messages import Submit
from engine_app.worker.fake import FakeWorker, Script, serve

PAUSE_S = 0.005


class PacedOutput:
    """The part of a binary file that `serve` uses."""

    def write(self, data: bytes) -> int:
        sys.stdout.buffer.write(data)
        sys.stdout.buffer.flush()
        time.sleep(PAUSE_S)
        return len(data)

    def flush(self) -> None:
        pass


def _script(request: Submit) -> Script:
    return Script(pieces=[f"{request.request_id}-{i} " for i in range(request.max_output_tokens)])


if __name__ == "__main__":
    serve(sys.stdin.buffer, PacedOutput(), FakeWorker(_script))  # type: ignore[arg-type]
