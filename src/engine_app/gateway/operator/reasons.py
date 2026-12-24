"""What each reason code means, in plain words."""

from engine_app.contracts.enums import ReasonCode

_R = ReasonCode
EXPLANATIONS: dict[ReasonCode, str] = {
    _R.ADMITTED_JOIN: "Started. It shares a group with other requests of the same class.",
    _R.ADMITTED_NEW_GROUP: "Started in a group of its own.",
    _R.WAIT_MEMORY: (
        "Waiting for memory. It starts when running requests finish and free enough. "
        "A shorter prompt or a lower reply limit needs less."
    ),
    _R.WAIT_INTERACTIVE_RESERVE: (
        "Waiting because the remaining room is kept free for interactive requests. "
        "It starts when other work finishes."
    ),
    _R.WAIT_GROUP_SLOT: (
        "Waiting because the highest number of groups is running and it cannot join one of them. "
        "It starts when a group finishes."
    ),
    _R.WAIT_ROW_SLOT: (
        "Waiting because the highest number of requests is running. It starts when one finishes."
    ),
    _R.WAIT_PADDING: (
        "Waiting because its length differs too much from the running requests, "
        "so sharing a group would waste memory. It starts when there is room for its own group."
    ),
    _R.WAIT_PRESSURE: (
        "Waiting because the computer is low on memory or its memory cannot be read. "
        "Closing other programs can help."
    ),
    _R.WAIT_PROTECTED_REQUEST: (
        "Waiting because an older request was passed over too often and now goes first. "
        "It can start after that one."
    ),
    _R.WAIT_EXCLUSIVE: (
        "Waiting until nothing else runs, because it needs the memory kept for interactive "
        "requests. It may expire first. A shorter prompt or a lower reply limit can avoid this."
    ),
    _R.REJECT_CONTEXT: (
        "Refused because the prompt and the reply limit together are longer than the model allows. "
        "Shorten the prompt or lower the reply limit."
    ),
    _R.REJECT_BUDGET: (
        "Refused because it does not fit the memory budget, even when nothing else runs. "
        "Shorten the prompt, lower the reply limit, or ask the operator for a larger budget."
    ),
    _R.REJECT_QUEUE_FULL: "Refused because too many requests are waiting. Try again later.",
    _R.EXPIRED: (
        "Ended because it waited too long to start. Try again when the service is less busy."
    ),
    _R.CANCELED_CLIENT: "Canceled by the client that sent it, or because that client disconnected.",
    _R.CANCELED_OPERATOR: "Canceled by the operator of this service.",
    _R.CANCELED_PRESSURE: (
        "Stopped because the computer ran very low on memory. "
        "Close other programs or wait a moment, then try again."
    ),
    _R.CANCELED_SLOW_CONSUMER: (
        "Stopped because the client read the reply too slowly. "
        "Read the stream without long pauses, then try again."
    ),
    _R.CANCELED_SHUTDOWN: "Stopped because the service is shutting down. Try again after it starts.",
    _R.FAILED_DEVICE: (
        "Failed because the GPU or its memory reported an error. "
        "Try again. If it keeps failing, lower the memory budget or restart the service."
    ),
    _R.FAILED_WORKER: (
        "Failed because the model process stopped. It restarts by itself. "
        "Try again when the service is ready."
    ),
}
