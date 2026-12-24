"""What the chat route accepts and refuses before the worker sees anything."""

import json
from dataclasses import replace
from typing import Any

import pytest
from fastapi import FastAPI
from gateway.chat.chat_harness import MARKER, Call, SteeredWorker, body, steered

from engine_app.contracts.enums import ServiceClass
from engine_app.contracts.gateway import GatewayContext
from engine_app.contracts.requests import ModelProfile, Sampling
from engine_app.gateway.factory import create_app
from engine_app.gateway.fake import DEFAULT_KEYS, OPERATOR_KEY


@pytest.fixture
def parts() -> tuple[SteeredWorker, GatewayContext, FastAPI]:
    worker, context = steered()
    return worker, context, create_app(context)


type Parts = tuple[SteeredWorker, GatewayContext, FastAPI]


async def accepted(parts: Parts, payload: object, **options: Any) -> Any:
    """The Submit that a valid request causes."""
    worker, _, app = parts
    count = len(worker.submitted) + 1
    call = Call(app, payload, **options)
    submit = await worker.next_submit(count)
    worker.finished(submit.request_id)
    assert (await call.done()).status == 200
    return submit


async def refused(parts: Parts, payload: object = None, **options: Any) -> Call:
    worker, context, app = parts
    call = await Call(app, payload, **options).done()
    assert call.status is not None and 400 <= call.status < 500
    assert MARKER.encode() not in call.body
    assert not worker.submitted and not context.registry.list(DEFAULT_KEYS[OPERATOR_KEY])
    assert call.json()["request_id"] == call.headers["x-request-id"]
    return call


async def test_api_01_defaults_come_from_the_profile(parts: Parts) -> None:
    submit = await accepted(parts, body())
    assert (submit.max_output_tokens, submit.sampling) == (1024, Sampling(0.0, 1.0))
    assert submit.stop == () and submit.client_id == "editor"
    worker, context, _ = parts
    profile = ModelProfile(200, 50, Sampling(0.7, 0.8))
    tuned = replace(context, profiles={"coder": profile})
    parts = worker, tuned, create_app(tuned)
    submit = await accepted(parts, body())
    assert (submit.max_output_tokens, submit.sampling) == (50, Sampling(0.7, 0.8))
    submit = await accepted(parts, body(max_tokens=200, temperature=0, top_p=1))
    assert (submit.max_output_tokens, submit.sampling) == (200, Sampling(0.0, 1.0))
    call = await Call(parts[2], body(max_tokens=201)).done()
    assert call.status == 400 and call.error["param"] == "max_tokens"


async def test_api_01_reads_every_accepted_field(parts: Parts) -> None:
    messages = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]},
        {"role": "assistant", "content": "c"},
        {"role": "user", "content": "d"},
    ]
    submit = await accepted(
        parts,
        body(
            messages=messages,
            max_completion_tokens=7,
            temperature=2,
            top_p=0.5,
            stop=["x", "y"],
            user="anyone",
        ),
    )
    assert [(m.role, m.content) for m in submit.messages] == [
        ("system", "s"),
        ("user", "ab"),
        ("assistant", "c"),
        ("user", "d"),
    ]
    assert submit.max_output_tokens == 7 and submit.sampling == Sampling(2.0, 0.5)
    assert submit.stop == ("x", "y")
    assert (await accepted(parts, body(stop="z"))).stop == ("z",)


async def test_api_01_accepts_neutral_values_and_null(parts: Parts) -> None:
    neutral = {
        "n": 1,
        "presence_penalty": 0,
        "frequency_penalty": 0.0,
        "logprobs": False,
        "tools": [],
        "response_format": {"type": "text"},
    }
    await accepted(parts, body(**neutral))
    nulls = [*neutral, "max_tokens", "temperature", "top_p", "stop", "stream", "stream_options"]
    submit = await accepted(parts, body(**dict.fromkeys(nulls)))
    assert submit.max_output_tokens == 1024


@pytest.mark.parametrize(
    ("extra", "param"),
    [
        ({"n": 2}, "n"),
        ({"n": True}, "n"),
        ({"presence_penalty": 0.1}, "presence_penalty"),
        ({"frequency_penalty": False}, "frequency_penalty"),
        ({"logprobs": True}, "logprobs"),
        ({"tools": [{"type": "function"}]}, "tools"),
        ({"response_format": {"type": "json_object"}}, "response_format"),
        ({"seed": 1}, "seed"),
        ({"seed": None}, "seed"),
        ({"stream_options": {"other": 1}}, "stream_options.other"),
        ({"messages": [{"role": "user", "content": "a", "name": "b"}]}, "messages[0].name"),
        (
            {"messages": [{"role": "user", "content": [{"type": "image_url"}]}]},
            "messages[0].content[0].type",
        ),
    ],
)
async def test_api_03_unsupported_field_names_the_field(
    parts: Parts, extra: dict[str, object], param: str
) -> None:
    call = await refused(parts, body(**extra))
    assert call.status == 400 and call.error["code"] == "unsupported_field"
    assert call.error["param"] == param and param in call.error["message"]


async def test_api_03_a_prompt_used_as_a_field_name_is_not_echoed(parts: Parts) -> None:
    call = await refused(parts, body(**{f"{MARKER} is my prompt": 1}))
    assert call.error["code"] == "unsupported_field" and call.error["param"] is None


USER = {"role": "user", "content": "a"}


@pytest.mark.parametrize(
    ("extra", "param"),
    [
        ({"model": None}, "model"),
        ({"model": 5}, "model"),
        ({"messages": None}, "messages"),
        ({"messages": []}, "messages"),
        ({"messages": [USER] * 129}, "messages"),
        ({"messages": [MARKER]}, "messages[0]"),
        ({"messages": [{"role": "tool", "content": "a"}]}, "messages[0].role"),
        ({"messages": [{"role": [], "content": "a"}]}, "messages[0].role"),
        ({"messages": [USER, {"role": "system", "content": "a"}, USER]}, "messages[1].role"),
        ({"messages": [USER, {"role": "assistant", "content": "a"}]}, "messages[1].role"),
        ({"messages": [{"role": "user"}]}, "messages[0].content"),
        ({"messages": [{"role": "user", "content": []}]}, "messages[0].content"),
        ({"messages": [{"role": "user", "content": [MARKER]}]}, "messages[0].content[0]"),
        ({"messages": [{"role": "user", "content": f"{MARKER}\ud800"}]}, "messages[0].content"),
        ({"max_tokens": 0}, "max_tokens"),
        ({"max_tokens": 4097}, "max_tokens"),
        ({"max_tokens": 1.5}, "max_tokens"),
        ({"max_tokens": True}, "max_tokens"),
        ({"max_tokens": 10**4000}, "max_tokens"),
        ({"max_tokens": 1, "max_completion_tokens": 1}, "max_completion_tokens"),
        ({"temperature": 2.01}, "temperature"),
        ({"temperature": -1}, "temperature"),
        ({"temperature": 10**4000}, "temperature"),
        ({"temperature": MARKER}, "temperature"),
        ({"top_p": 0}, "top_p"),
        ({"top_p": 1.01}, "top_p"),
        ({"stop": ["a"] * 5}, "stop"),
        ({"stop": [""]}, "stop"),
        ({"stop": [1]}, "stop"),
        ({"stop": "\udc00"}, "stop"),
        ({"stream": 1}, "stream"),
        ({"stream_options": []}, "stream_options"),
        ({"stream_options": {"include_usage": 1}}, "stream_options.include_usage"),
    ],
)
async def test_api_01_invalid_values_name_the_field(
    parts: Parts, extra: dict[str, object], param: str
) -> None:
    call = await refused(parts, body(**extra))
    assert call.status == 400 and call.error["code"] == "invalid_request"
    assert call.error["param"] == param


GOOD = json.dumps(body()).encode()


@pytest.mark.parametrize(
    "raw",
    [
        b"",
        b"{",
        b"[]",
        b"null",
        b'"zebra-marker"',
        GOOD + b"x",
        GOOD[:-1] + b', "model": "coder"}',
        GOOD.replace(b'"role"', b'"role": "user", "role"'),
        GOOD[:-1] + b', "temperature": NaN}',
        GOOD[:-1] + b', "temperature": -Infinity}',
        GOOD[:-1] + b', "temperature": 1e999}',
        GOOD[:-1] + b', "max_tokens": ' + b"9" * 100_000 + b"}",
        GOOD[:-1] + b', "user": ' + b"[" * 200_000 + b"]" * 200_000 + b"}",
        b'{"a":' * 100_000,
        GOOD.replace(b"zebra", b"zebra\xff"),
        GOOD.replace(b"zebra", b"zebra\\ud83d"),
        GOOD.replace(b"zebra", b"zebra\n"),
        json.dumps(body()).encode("utf-16"),
    ],
    ids=lambda raw: f"{len(raw)}-bytes",
)
async def test_api_05_hostile_json_is_a_clean_400(parts: Parts, raw: bytes) -> None:
    call = await refused(parts, chunks=[raw])
    assert call.status == 400 and call.error["code"] == "invalid_request"


async def test_api_01_the_body_may_arrive_split_at_any_byte(parts: Parts) -> None:
    raw = json.dumps(body(stop="é😀"), ensure_ascii=False).encode()
    expected = None
    for cut in range(1, len(raw)):
        submit = await accepted(parts, None, chunks=[raw[:cut], raw[cut:]])
        found = (submit.messages, submit.stop)
        expected = expected or found
        assert found == expected
    submit = await accepted(parts, None, chunks=[raw[i : i + 1] for i in range(len(raw))])
    assert (submit.messages, submit.stop) == expected


async def test_api_02_request_id_is_checked_returned_and_created(parts: Parts) -> None:
    _, context, app = parts
    for bad in ("", "a" * 65, "a b", "a/b", "\xe9", "a,b"):
        call = await refused(parts, body(), headers={"X-Request-ID": bad})
        assert call.status == 400 and call.error["param"] == "X-Request-ID"
        assert call.headers["x-request-id"] != bad
    good = "A-b_c.9" + "z" * 57
    submit = await accepted(parts, body(), headers={"X-Request-ID": good})
    assert context.registry.find(DEFAULT_KEYS["editor-key"], good).id == submit.request_id
    again = await Call(app, body(), headers={"X-Request-ID": good}).done()
    assert again.status == 409 and again.error["code"] == "duplicate_request_id"
    assert again.headers["x-request-id"] == good
    await accepted(parts, body(), headers={"X-Request-ID": good}, key="chat-key")


async def test_api_02_a_refused_key_still_gets_the_id_and_its_body_is_not_read(
    parts: Parts,
) -> None:
    for path, method in (("/v1/chat/completions", "POST"), ("/v1/models", "GET")):
        call = await refused(
            parts, body(), key="wrong", path=path, method=method, headers={"X-Request-ID": "me"}
        )
        assert call.status == 401 and call.error["code"] == "invalid_key"
        assert call.headers["x-request-id"] == "me" and call.body_reads == 0


@pytest.mark.parametrize(
    ("key", "asked", "expected"),
    [
        ("editor-key", None, "interactive"),
        ("editor-key", "background", "background"),
        ("editor-key", "normal", "normal"),
        ("chat-key", "interactive", "normal"),
        ("review-key", "interactive", "background"),
    ],
)
async def test_api_02_priority_is_only_lowered_and_recorded_the_same_everywhere(
    parts: Parts, key: str, asked: str | None, expected: str
) -> None:
    headers = {} if asked is None else {"X-Request-Priority": asked}
    submit = await accepted(parts, body(), key=key, headers=headers)
    (record,) = parts[1].registry.list(DEFAULT_KEYS[key])
    assert submit.service_class == record.service_class == ServiceClass(expected)


async def test_api_02_unknown_priority_is_refused(parts: Parts) -> None:
    call = await refused(parts, body(), headers={"X-Request-Priority": "urgent"})
    assert call.status == 400 and call.error["param"] == "X-Request-Priority"
