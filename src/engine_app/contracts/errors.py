"""Public error codes and internal exceptions."""

from enum import StrEnum


class ErrorCode(StrEnum):
    INVALID_REQUEST = "invalid_request"
    UNSUPPORTED_FIELD = "unsupported_field"
    INVALID_KEY = "invalid_key"
    INSUFFICIENT_SCOPE = "insufficient_scope"
    MODEL_NOT_FOUND = "model_not_found"
    REQUEST_NOT_FOUND = "request_not_found"
    DUPLICATE_REQUEST_ID = "duplicate_request_id"
    REQUEST_CANCELED = "request_canceled"
    STALE_VERSION = "stale_version"
    UNSAFE_BUDGET = "unsafe_budget"
    INVALID_STATE = "invalid_state"
    BODY_TOO_LARGE = "body_too_large"
    CONTEXT_EXCEEDED = "context_exceeded"
    BUDGET_EXCEEDED = "budget_exceeded"
    QUEUE_FULL = "queue_full"
    QUEUE_EXPIRED = "queue_expired"
    INTAKE_FULL = "intake_full"
    ENGINE_ERROR = "engine_error"
    LOADING = "loading"
    CRITICAL_PRESSURE = "critical_pressure"
    DRAINING = "draining"
    DEVICE_UNAVAILABLE = "device_unavailable"


HTTP_STATUS: dict[ErrorCode, int] = {
    ErrorCode.INVALID_REQUEST: 400,
    ErrorCode.UNSUPPORTED_FIELD: 400,
    ErrorCode.INVALID_KEY: 401,
    ErrorCode.INSUFFICIENT_SCOPE: 403,
    ErrorCode.MODEL_NOT_FOUND: 404,
    ErrorCode.REQUEST_NOT_FOUND: 404,
    ErrorCode.DUPLICATE_REQUEST_ID: 409,
    ErrorCode.REQUEST_CANCELED: 409,
    ErrorCode.STALE_VERSION: 409,
    ErrorCode.UNSAFE_BUDGET: 409,
    ErrorCode.INVALID_STATE: 409,
    ErrorCode.BODY_TOO_LARGE: 413,
    ErrorCode.CONTEXT_EXCEEDED: 422,
    ErrorCode.BUDGET_EXCEEDED: 422,
    ErrorCode.QUEUE_FULL: 429,
    ErrorCode.QUEUE_EXPIRED: 429,
    ErrorCode.INTAKE_FULL: 429,
    ErrorCode.ENGINE_ERROR: 500,
    ErrorCode.LOADING: 503,
    ErrorCode.CRITICAL_PRESSURE: 503,
    ErrorCode.DRAINING: 503,
    ErrorCode.DEVICE_UNAVAILABLE: 503,
}


class ApiError(Exception):
    """An error safe to show a client. Never put prompt text, paths or keys in it."""

    def __init__(
        self,
        code: ErrorCode,
        message: str,
        *,
        param: str | None = None,
        retry_after_s: int | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.param = param
        self.retry_after_s = retry_after_s

    @property
    def status(self) -> int:
        return HTTP_STATUS[self.code]

    @property
    def retryable(self) -> bool:
        return self.status in (429, 503)

    @property
    def kind(self) -> str:
        """Value of the OpenAI-style `type` field."""
        if self.status in (401, 403):
            return "authentication_error"
        if self.status == 429:
            return "rate_limit_error"
        return "invalid_request_error" if self.status < 500 else "server_error"

    def envelope(self, request_id: str | None) -> dict[str, object]:
        return {
            "error": {
                "type": self.kind,
                "code": self.code.value,
                "message": self.message,
                "param": self.param,
            },
            "request_id": request_id,
            "retryable": self.retryable,
        }


class BackendError(Exception):
    """Base class for failures raised by a model backend."""


class AllocationFailed(BackendError):
    """The device refused memory. The affected group is lost, other groups are not."""


class DeviceLost(BackendError):
    """The device context is unusable. The worker must restart."""


class CapacityExceeded(BackendError):
    """The caller broke a limit in Capabilities. Nothing changed."""


class PromptRejected(BackendError):
    """The chat template refuses these messages. The client sees invalid_request."""


class UnknownGroup(BackendError, KeyError):
    """No such group."""


class UnknownRow(BackendError, KeyError):
    """No such row."""


class ProtocolError(Exception):
    """A malformed or unknown gateway/worker message."""
