"""Gate G2: the public API of a running service, with two clients that know nothing about it."""

import json
import socket

import pytest
from e2e.clients import curl, openai_client, raw_request, transcript
from e2e.service import (
    LONG_TASK,
    MODEL,
    REPLY_S,
    SOON_S,
    Installation,
    Service,
    words,
)
from openai import BadRequestError, NotFoundError
from openai.types.chat import ChatCompletionMessageParam

QUESTION: list[ChatCompletionMessageParam] = [{"role": "user", "content": "Say hello."}]


def test_api_01_the_openai_client_gets_the_same_reply_in_both_modes(
    service: Service, chat: str
) -> None:
    client = openai_client(service.url, chat)
    assert MODEL in [model.id for model in client.models.list()]
    whole = client.chat.completions.create(
        model=MODEL, messages=QUESTION, max_tokens=32, temperature=0
    )
    parts = list(
        client.chat.completions.create(
            model=MODEL,
            messages=QUESTION,
            max_tokens=32,
            temperature=0,
            stream=True,
            stream_options={"include_usage": True},
        )
    )
    text = "".join(p.choices[0].delta.content or "" for p in parts if p.choices)
    assert text and text == whole.choices[0].message.content
    assert whole.usage is not None and parts[-1].usage is not None
    assert parts[-1].usage.model_dump() == whole.usage.model_dump()


def test_api_03_the_openai_client_understands_errors(service: Service, chat: str) -> None:
    client = openai_client(service.url, chat)
    with pytest.raises(NotFoundError) as unknown:
        client.chat.completions.create(model="unknown", messages=QUESTION)
    assert unknown.value.code == "model_not_found"
    with pytest.raises(BadRequestError) as refused:
        client.chat.completions.create(model=MODEL, messages=QUESTION, seed=1)
    assert refused.value.code == "unsupported_field" and refused.value.param == "seed"


def test_api_01_curl_gets_the_same_reply_in_both_modes(service: Service, chat: str) -> None:
    path, body = "/v1/chat/completions", service.body("Say hello.", 32)
    whole = json.loads(curl(service.url, chat, path, body))
    streamed = {**body, "stream": True, "stream_options": {"include_usage": True}}
    result = transcript(curl(service.url, chat, path, streamed).splitlines())
    assert result.complete and result.text == whole["choices"][0]["message"]["content"]
    assert result.usage == whole["usage"]


def test_api_02_sec_02_requests_belong_to_their_client(
    service: Service, chat: str, editor: str, operator: str
) -> None:
    assert service.stream(chat, "hello", 8, id="mine").wait_end(REPLY_S).complete
    assert service.request(chat, "mine")["state"] == "completed"
    assert service.get(editor, "/api/requests/mine").status_code == 404
    assert service.get(chat, "/api/status").status_code == 403
    assert "mine" not in service.get(editor, "/api/requests").text
    assert "mine" in service.get(operator, "/api/requests").text
    again = service.stream(chat, "hello", 8, id="mine").wait_end(SOON_S)
    assert again.status == 409 and again.code == "duplicate_request_id"


def test_api_03_errors_name_the_field_and_never_the_prompt(service: Service, chat: str) -> None:
    marker = "marker-7f3a"
    body = service.body(marker)
    for wrong, field in (
        ({"temperature": 9}, "temperature"),
        ({"max_tokens": 0}, "max_tokens"),
        ({"best_of": 2}, "best_of"),
        ({"messages": [{"role": "robot", "content": marker}]}, "messages[0].role"),
    ):
        response = service.post(chat, {**body, **wrong})
        assert response.status_code == 400 and response.json()["error"]["param"] == field
        assert marker not in response.text


def test_api_03_every_response_has_the_envelope_and_an_id(service: Service, chat: str) -> None:
    for method, path, status in (
        ("GET", "/nothing/here", 404),
        ("PUT", "/v1/models", 405),
        ("GET", "/api/requests/none", 404),
        ("GET", "/healthz", 200),
        ("GET", "/", 200),
    ):
        response = service.http.request(
            method, path, headers={"Authorization": f"Bearer {chat}", "X-Request-ID": "abc"}
        )
        assert response.status_code == status and response.headers["X-Request-ID"] == "abc"
        if status >= 400:
            assert response.json()["error"]["code"] and response.json()["request_id"] == "abc"
    assert service.http.get("/v1/models").headers["X-Request-ID"].startswith("req_")


def test_api_05_a_body_that_is_too_large_is_refused(service: Service, chat: str) -> None:
    response = service.post(chat, service.body("x" * (4 * 1024 * 1024)))
    assert response.status_code == 413 and response.json()["error"]["code"] == "body_too_large"


def test_api_06_hanging_up_cancels_during_prefill_and_reply(service: Service, chat: str) -> None:
    for id, prompt, state in (
        ("leaves-early", words(24_000), "prefill"),
        ("leaves-late", LONG_TASK, "decode"),
    ):
        client = raw_request(service.port, chat, service.body(prompt, 4000), id)
        service.wait_request(chat, id, state, timeout_s=REPLY_S)
        client.close()
        found = service.wait_request(chat, id, "canceled", "completed", timeout_s=SOON_S)
        assert found["state"] == "canceled" and found["reason"] == "canceled_client"


def test_mem_05_a_request_that_can_never_run_is_refused(service: Service, chat: str) -> None:
    response = service.post(chat, service.body(words(40_000)))
    assert response.status_code == 422
    assert response.json()["error"]["code"] in ("context_exceeded", "budget_exceeded")


def test_sec_01_only_local_callers(service: Service, chat: str) -> None:
    key = {"Authorization": f"Bearer {chat}"}
    for host in ("127.0.0.1", "localhost"):
        own = f"{host}:{service.port}"
        response = service.http.get(
            "/v1/models", headers={**key, "Host": own, "Origin": f"http://{own}"}
        )
        assert response.status_code == 200
    for wrong in ({"Host": "evil.example"}, {"Origin": "http://evil.example"}):
        response = service.http.get("/v1/models", headers={**key, **wrong})
        assert response.status_code == 400
        assert response.json()["error"]["param"] in wrong


def test_sec_01_only_the_loopback_address_listens(service: Service) -> None:
    addresses = {
        c.laddr.ip
        for p in service.child.members()
        for c in p.net_connections("tcp")
        if c.status == "LISTEN"
    }
    assert addresses == {"127.0.0.1"}


def test_sec_03_revoking_a_key_ends_its_work(service: Service, installation: Installation) -> None:
    key = installation.create_key("normal", "short-lived")
    stream = service.stream(key, LONG_TASK, 4000)
    stream.wait_text(REPLY_S)
    installation.revoke_key("short-lived")
    result = stream.wait_end(SOON_S)
    assert result.code == "request_canceled" and not result.done
    assert service.get(key, "/v1/models").status_code == 401


def test_ui_01_the_page_needs_no_key_and_has_one_policy(service: Service) -> None:
    for path in ("/", "/ui/app.js"):
        response = service.http.get(path)
        assert response.status_code == 200
        assert len(response.headers.get_list("content-security-policy")) == 1


def test_ui_01_obs_01_status_and_times(service: Service, chat: str, operator: str) -> None:
    assert service.stream(chat, "hello", 8, id="timed").wait_end(REPLY_S).complete
    times = service.request(chat, "timed")["timings"]
    assert 0 <= times["queue_wait_s"] <= times["time_to_first_text_s"] <= times["total_s"]
    status = service.status(operator)
    assert status["model"] == MODEL and status["pools"] and status["missing_sensors"] == []


def test_a_port_in_use_is_a_clear_failure(service: Service, installation: Installation) -> None:
    code, child = installation.attempt("serve", MODEL, "--port", str(service.port))
    assert code == 2 and f"Port {service.port} on 127.0.0.1 is not available" in child.output()
    with socket.create_connection(("127.0.0.1", service.port), 5):
        pass
