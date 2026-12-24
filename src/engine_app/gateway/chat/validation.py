"""Turns a parsed body into a checked request. Messages never quote values from the body."""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import NoReturn, cast

from engine_app.contracts.enums import ServiceClass
from engine_app.contracts.errors import ApiError, ErrorCode
from engine_app.contracts.requests import ChatMessage, ModelProfile, Sampling

REQUEST_ID = re.compile(r"[A-Za-z0-9._-]{1,64}")
MAX_MESSAGES = 128
MAX_STOPS = 4
_FIELD_NAME = re.compile(r"[A-Za-z0-9_.-]{1,64}")
_FIELDS = {
    "model",
    "messages",
    "max_tokens",
    "max_completion_tokens",
    "temperature",
    "top_p",
    "stop",
    "stream",
    "stream_options",
    "user",
}


@dataclass(frozen=True, slots=True)
class ChatRequest:
    model: str
    messages: tuple[ChatMessage, ...] = field(repr=False)
    max_output_tokens: int
    sampling: Sampling
    stop: tuple[str, ...] = field(repr=False)
    stream: bool
    include_usage: bool


def _invalid(message: str, param: str | None) -> NoReturn:
    raise ApiError(ErrorCode.INVALID_REQUEST, message, param=param)


def _unsupported(message: str, param: str | None) -> NoReturn:
    raise ApiError(ErrorCode.UNSUPPORTED_FIELD, message, param=param)


def _known_fields(found: Mapping[str, object], known: set[str], prefix: str = "") -> None:
    for name in found:
        if name in known:
            continue
        if _FIELD_NAME.fullmatch(name):
            _unsupported(f"The field {prefix}{name} is not supported.", f"{prefix}{name}")
        # Any text can be a field name, also a misplaced prompt.
        _unsupported("The body has a field with an unknown name.", prefix.rstrip(".") or None)


def _is_zero(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and value == 0


def _is_one(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and value == 1


_NEUTRAL = {
    "n": (_is_one, "1"),
    "presence_penalty": (_is_zero, "0"),
    "frequency_penalty": (_is_zero, "0"),
    "logprobs": (lambda v: v is False, "false"),
    "tools": (lambda v: v == [], "an empty list"),
    "response_format": (lambda v: v == {"type": "text"}, 'type "text"'),
}
"""Fields some clients always send. Null counts as absent, as for every optional field."""


def _text(value: object, param: str) -> str:
    if not isinstance(value, str):
        _invalid(f"{param} must be text.", param)
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        _invalid(f"{param} has an incomplete Unicode character.", param)
    return value


def _content(value: object, param: str) -> str:
    if not isinstance(value, list):
        return _text(value, param)
    if not value:
        _invalid(f"{param} must have at least one part.", param)
    texts = []
    for index, part in enumerate(value):
        where = f"{param}[{index}]"
        if not isinstance(part, dict):
            _invalid(f"{where} must be an object.", where)
        if part.get("type") != "text":
            _unsupported(f"{where}.type must be text.", f"{where}.type")
        _known_fields(part, {"type", "text"}, f"{where}.")
        texts.append(_text(part.get("text"), f"{where}.text"))
    return "".join(texts)


def _messages(value: object) -> tuple[ChatMessage, ...]:
    if not isinstance(value, list) or not 1 <= len(value) <= MAX_MESSAGES:
        _invalid(f"messages must be a list of 1 to {MAX_MESSAGES} messages.", "messages")
    messages = []
    for index, item in enumerate(value):
        where = f"messages[{index}]"
        if not isinstance(item, dict):
            _invalid(f"{where} must be an object.", where)
        _known_fields(item, {"role", "content"}, f"{where}.")
        role = item.get("role")
        if role not in ("system", "user", "assistant"):
            _invalid(f"{where}.role must be system, user or assistant.", f"{where}.role")
        if role == "system" and index > 0:
            _invalid("Only the first message may have the role system.", f"{where}.role")
        messages.append(ChatMessage(role, _content(item.get("content"), f"{where}.content")))
    if messages[-1].role != "user":
        _invalid("The last message must have the role user.", f"messages[{len(value) - 1}].role")
    return tuple(messages)


def _output_limit(body: Mapping[str, object], profile: ModelProfile) -> int:
    given = [n for n in ("max_tokens", "max_completion_tokens") if body.get(n) is not None]
    if not given:
        return profile.default_output_tokens
    if len(given) == 2:
        _invalid("Send max_tokens or max_completion_tokens, not both.", "max_completion_tokens")
    name, value = given[0], body[given[0]]
    top = profile.max_output_tokens
    if not isinstance(value, int) or isinstance(value, bool) or not 1 <= value <= top:
        _invalid(f"{name} must be a whole number from 1 to {top}.", name)
    return value


def _number(value: object, name: str, low: float, high: float, *, above: bool = False) -> float:
    if (
        not isinstance(value, int | float)
        or isinstance(value, bool)
        or not low <= value <= high
        or (above and value == low)
    ):
        bounds = f"above {low:g} and at most {high:g}" if above else f"from {low:g} to {high:g}"
        _invalid(f"{name} must be a number {bounds}.", name)
    return float(value)


def _sampling(body: Mapping[str, object], default: Sampling) -> Sampling:
    temperature, top_p = body.get("temperature"), body.get("top_p")
    return Sampling(
        default.temperature if temperature is None else _number(temperature, "temperature", 0, 2),
        default.top_p if top_p is None else _number(top_p, "top_p", 0, 1, above=True),
    )


def _stop(value: object) -> tuple[str, ...]:
    if value is None:
        return ()
    items = [value] if isinstance(value, str) else value
    if not isinstance(items, list) or len(items) > MAX_STOPS:
        _invalid(f"stop must be text or a list of up to {MAX_STOPS} texts.", "stop")
    stops = tuple(_text(item, "stop") for item in items)
    if "" in stops:
        _invalid("stop may not have an empty text.", "stop")
    return stops


def _flag(value: object, name: str) -> bool:
    if value is not None and not isinstance(value, bool):
        _invalid(f"{name} must be true or false.", name)
    return bool(value)


def _include_usage(value: object) -> bool:
    if value is None:
        return False
    if not isinstance(value, dict):
        _invalid("stream_options must be an object.", "stream_options")
    _known_fields(value, {"include_usage"}, "stream_options.")
    return _flag(value.get("include_usage"), "stream_options.include_usage")


def validate(
    parsed: object, models: Sequence[str], profiles: Mapping[str, ModelProfile]
) -> ChatRequest:
    if not isinstance(parsed, dict):
        _invalid("The body must be a JSON object.", None)
    body = cast(dict[str, object], parsed)
    _known_fields(body, _FIELDS | _NEUTRAL.keys())
    for name, (is_neutral, wanted) in _NEUTRAL.items():
        value = body.get(name)
        if value is not None and not is_neutral(value):
            _unsupported(f"{name} is supported only as {wanted}.", name)
    model = _text(body.get("model"), "model")
    if model not in models:
        raise ApiError(
            ErrorCode.MODEL_NOT_FOUND,
            "This model is not loaded. GET /v1/models lists the loaded ones.",
            param="model",
        )
    profile = profiles.get(model) or ModelProfile()
    return ChatRequest(
        model=model,
        messages=_messages(body.get("messages")),
        max_output_tokens=_output_limit(body, profile),
        sampling=_sampling(body, profile.sampling),
        stop=_stop(body.get("stop")),
        stream=_flag(body.get("stream"), "stream"),
        include_usage=_include_usage(body.get("stream_options")),
    )


def requested_id(values: Sequence[str]) -> str | None:
    if not values:
        return None
    if len(values) > 1 or not REQUEST_ID.fullmatch(values[0]):
        _invalid(
            "X-Request-ID must be 1 to 64 letters, digits, dots, dashes or underscores.",
            "X-Request-ID",
        )
    return values[0]


def effective_class(own: ServiceClass, requested: str | None) -> ServiceClass:
    """The class of the key, or the requested one if that is lower."""
    if requested is None:
        return own
    if requested not in list(ServiceClass):
        _invalid(
            f"X-Request-Priority must be one of {', '.join(ServiceClass)}.", "X-Request-Priority"
        )
    return min(own, ServiceClass(requested), key=lambda c: c.rank)
