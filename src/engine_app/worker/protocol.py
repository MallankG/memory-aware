"""What both ends of the pipe agree on beyond the messages. The gateway imports this file, so
it must never import the engine."""

from typing import Final

from engine_app.contracts.enums import ReasonCode
from engine_app.contracts.errors import ErrorCode
from engine_app.contracts.messages import Failed
from engine_app.contracts.requests import RequestId

HEARTBEAT_S = 1.0

EXIT_CLEAN: Final = 0
EXIT_CRASHED: Final = 1
"""The device or the engine failed. A new process may work."""
EXIT_PROTOCOL: Final = 2
"""Both ends do not fit together."""
EXIT_REFUSED: Final = 3
"""The model cannot be loaded, and would fail the same way again."""


def canceled(request_id: RequestId, reason: ReasonCode) -> Failed:
    """The final event of a request that was canceled before the engine knew it."""
    stopping = reason is ReasonCode.CANCELED_SHUTDOWN
    return Failed(
        request_id=request_id,
        code=ErrorCode.DRAINING if stopping else ErrorCode.REQUEST_CANCELED,
        message="The service is stopping." if stopping else "The request was canceled.",
        reason=reason,
    )
