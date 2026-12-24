import base64
import hashlib
import json
import platform
import socket
from collections.abc import Iterator
from dataclasses import fields
from pathlib import Path
from typing import Any, cast

import pytest
from gateway.metrics.scenario import OPERATOR, Service, reports, value
from hypothesis import given, settings

from engine_app.contracts.enums import (
    PressureLevel,
    ReasonCode,
    RequestState,
    ServiceClass,
    WorkerState,
)
from engine_app.contracts.errors import ApiError, ErrorCode
from engine_app.contracts.gateway import Principal
from engine_app.contracts.messages import Submit
from engine_app.contracts.requests import IntakeLimits, Limits, ModelProfile, ModelRef, Settings
from engine_app.contracts.status import GroupStatus, PoolStatus, RequestStatus, StatusReport
from engine_app.gateway.diagnostics import machine as machine_module
from engine_app.gateway.diagnostics.export import (
    INTAKE,
    LIMITS,
    MAX_ROWS,
    build,
    provide_settings,
)
from engine_app.gateway.fake import FakeAuthenticator
from engine_app.gateway.metrics.recorder import RECENT_ERRORS, observe
from engine_app.gateway.metrics.status import Reading
from engine_app.worker.fake import Script

NORMAL = Principal("chat", ServiceClass.NORMAL)
PART = 7
"""A cut-off secret counts as leaked when this many characters in a row appear."""


class Secrets:
    """Makes a different secret for every place, so a leak names its source."""

    def __init__(self) -> None:
        self.made: dict[str, str] = {}

    def __call__(self, place: str) -> str:
        digest = hashlib.sha256(place.encode()).digest()
        # Letters and digits only, so the same text is valid in a path, a header and a name.
        text = base64.b32encode(digest).decode().strip("=").lower()[:40]
        self.made[place] = text
        return text

    def leaks(self, output: str) -> list[str]:
        return [place for place, text in self.made.items() if any(_forms(text, output))]


def _forms(secret: str, output: str) -> Iterator[bool]:
    low = output.lower()
    yield any(secret[i : i + PART] in low for i in range(len(secret) - PART + 1))
    yield secret[::-1][:PART] in low
    raw = secret.encode()
    yield raw.hex()[:16] in low
    for name in ("md5", "sha1", "sha256", "sha512"):
        digest = hashlib.new(name, raw)
        yield digest.hexdigest()[:12] in low
        yield base64.b64encode(digest.digest()).decode()[:12] in output
    for offset in range(3):  # Base64 looks different at each alignment.
        coded = base64.b64encode(b"\0" * offset + raw).decode()
        yield coded[4:20] in output


def test_the_search_finds_hidden_forms() -> None:
    secrets = Secrets()
    text = secrets("somewhere")
    hidden = [
        text[10:20],
        text.upper(),
        text[::-1],
        text.encode().hex(),
        base64.b64encode(b"key:" + text.encode()).decode(),
        hashlib.sha256(text.encode()).hexdigest(),
    ]
    for form in hidden:
        assert secrets.leaks(f'{{"x": "{form}"}}') == ["somewhere"]
    assert secrets.leaks("nothing here") == []


async def test_only_the_operator_may_export() -> None:
    service = Service.create()
    async with service.http() as http:
        assert (await http.get("/api/diagnostics")).status_code == 401
        client = {"Authorization": "Bearer chat-key"}
        assert (await http.get("/api/diagnostics", headers=client)).status_code == 403
        response = await http.get("/api/diagnostics", headers=OPERATOR)
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/json"
    assert response.headers["cache-control"] == "no-store"
    assert "engine-diagnostics.json" in response.headers["content-disposition"]


async def test_ops_03_seeded_secrets_never_appear(monkeypatch: pytest.MonkeyPatch) -> None:
    secret = Secrets()
    for name in ("HOME", "USER", "USERPROFILE", "USERNAME", "HOSTNAME", "COMPUTERNAME"):
        monkeypatch.setenv(name, secret(f"environment {name}"))
    for name in ("HF_TOKEN", "PROCESSOR_IDENTIFIER", "PROCESSOR_ARCHITECTURE"):
        monkeypatch.setenv(name, secret(f"environment {name}"))
    node, host = secret("platform node"), secret("host name")
    monkeypatch.setattr(platform, "node", lambda: node)
    monkeypatch.setattr(socket, "gethostname", lambda: host)
    release, processor, cpu = secret("kernel release"), secret("cpu"), secret("cpu file")
    monkeypatch.setattr(platform, "release", lambda: f"6.1.0-{release}")
    monkeypatch.setattr(platform, "version", lambda: f"10.0.1 {release}")
    monkeypatch.setattr(platform, "processor", lambda: processor)
    monkeypatch.setattr(platform, "machine", lambda: processor)
    monkeypatch.setattr(machine_module, "_processor", lambda: f"Virtual {cpu}")

    def script(submit: Submit) -> Script:
        start = submit.messages[0].content.split()[0]
        return Script(
            pieces=(secret("reply 1"), secret("reply 2")),
            reject=ErrorCode.BUDGET_EXCEEDED if start == "refuse" else None,
            fail_after=1 if start == "fail" else None,
        )

    folder = Path(f"/home/{secret('user folder')}/models")
    model = ModelRef(secret("alias"), secret("backend"), folder, secret("revision"))
    service = Service.create(script, model)
    context = service.app.state.context
    cast(dict[str, ModelProfile], context.profiles)[secret("profile")] = ModelProfile()
    authenticator = cast(FakeAuthenticator, context.authenticator)
    clients = [Principal(secret(f"client {i}"), ServiceClass.NORMAL) for i in range(3)]
    authenticator.keys[secret("client key")] = clients[0]
    authenticator.keys[secret("operator key")] = Principal(
        secret("operator name"), ServiceClass.INTERACTIVE, is_operator=True
    )
    provide_settings(
        service.app, Settings(model=secret("settings model"), budget_mib={secret("budget pool"): 1})
    )

    for index, start in enumerate(("fail", "refuse", "go")):
        prompt = f"{start} {secret(f'prompt {index}')}"
        stop = [secret(f"stop {index}")]
        await service.chat(clients[index], prompt, secret(f"public ID {index}"), stop)
    observe(service.app).recorder.api_error(
        ApiError(ErrorCode.INVALID_REQUEST, secret("error message"), param=secret("parameter"))
    )
    odd = cast(Any, secret("closed vocabulary"))
    service.worker.shown_report = StatusReport(
        state=odd,
        state_reason=secret("state reason"),
        model=secret("status model"),
        generation=1,
        pressure=odd,
        pressure_source=odd,
        missing_sensors=(secret("sensor"),),
        pools=(PoolStatus(secret("pool"), odd, 1, 1, 1, 1, 1, 1),),
        groups=(GroupStatus(1, odd, 1, False, (secret("member"),), {secret("group pool"): 1}, 1),),
        requests=(
            RequestStatus(
                id=secret("request ID"),
                client_id=secret("status client"),
                service_class=odd,
                state=RequestState.QUEUED,
                reason=odd,
                group_id=odd,
                prompt_tokens=odd,
                generated_tokens=1,
                max_output_tokens=1,
                projected={secret("projected pool"): 1},
            ),
        ),
    )
    bodies, heads = {}, {}
    async with service.http() as http:
        for key in (secret("wrong key"), secret.made["client key"]):
            headers = {"Authorization": f"Bearer {key}", "X-Request-ID": secret("header")}
            await http.get("/metrics", headers=headers)
        operator = {"Authorization": f"Bearer {secret.made['operator key']}"}
        for path in ("/metrics", "/api/diagnostics"):
            response = await http.get(f"{path}?q={secret('address')}", headers=operator)
            assert response.status_code == 200
            bodies[path], heads[path] = response.text, str(response.headers)

    assert len(secret.made) >= 45
    # The configured alias is a label. Every client can read it in GET /v1/models.
    allowed = {"/metrics": ["alias"], "/api/diagnostics": []}
    for path, body in bodies.items():
        assert secret.leaks(body + heads[path]) == allowed[path], path
    # The seeded traffic really is behind these outputs.
    assert 'outcome="rejected"' in bodies["/metrics"]
    export = json.loads(bodies["/api/diagnostics"])
    assert export["errors"]["recent_requests"][0]["code"] == "engine_error"
    assert export["machine"]["processor"] == "other"
    assert export["settings"]["service"]["budget_mib"] == [{"pool": "other", "mib": 1}]


async def test_the_export_does_not_name_this_machine() -> None:
    text = (await Service.create().get("/api/diagnostics")).text
    assert str(Path.home()) not in text and Path.cwd().name not in text
    if len(socket.gethostname()) >= PART:
        assert socket.gethostname() not in text


async def test_the_export_says_what_an_operator_needs() -> None:
    service = Service.create(lambda _: Script(fail_after=1))
    await service.chat(NORMAL)
    await service.clock.advance(3)
    provide_settings(service.app, Settings(model="coder", budget_mib={"unified": 4096}))
    export = await service.export()
    assert export["left_out"] and export["format"] == 1
    assert export["not_available"] == ["graphics processor name"]
    assert export["versions"]["protocol"] == 1
    assert export["versions"]["packages"]["fastapi"].count(".") == 2
    assert export["machine"]["system"] in ("Linux", "Darwin", "Windows")
    assert export["machine"]["memory_bytes"] > 0
    shown = export["settings"]["service"]
    assert shown["budget_mib"] == [{"pool": "unified", "mib": 4096}]
    assert shown["limits"]["max_active"] == 8
    assert shown["queue_timeout_s"]["normal"] == 120
    assert export["settings"]["port"] == 9000
    assert export["worker"] == {"state": "ready", "restarts": 0, "models": 1}
    (pool,) = export["status"]["pools"]
    assert pool["pool"] == "unified" and pool["budget"] == 8192 * 1024**2
    recent = export["decisions"]["recent"]
    assert [(item["what"], item["reason"], item["age_s"]) for item in recent] == [
        ("admitted", "admitted_new_group", 3.0),
        ("failed", "failed_device", 3.0),
    ]
    (error,) = export["errors"]["recent_requests"]
    assert error["code"] == "engine_error"
    assert export["decisions"]["started"] == [
        {"class": "normal", "reason": "admitted_new_group", "count": 1}
    ]


async def test_missing_parts_are_named() -> None:
    service = Service.create()
    service.worker.shown_state = WorkerState.LOADING
    export = await service.export()
    assert export["status"] is None and export["settings"]["service"] is None
    assert {"worker status", "service settings"} <= set(export["not_available"])


async def test_errors_and_lists_are_bounded() -> None:
    service = Service.create(lambda _: Script(reject=ErrorCode.QUEUE_FULL))
    for index in range(RECENT_ERRORS * 3):
        await service.chat(Principal(f"client-{index}", ServiceClass.NORMAL))
        observe(service.app).recorder.api_error(ApiError(ErrorCode.INVALID_KEY, ""))
    many = tuple(
        GroupStatus(i, ServiceClass.NORMAL, 1, False, (), {}, 0) for i in range(MAX_ROWS * 3)
    )
    service.worker.shown_report = StatusReport(
        WorkerState.READY, "", None, 1, PressureLevel.NORMAL, "native", groups=many
    )
    export = await service.export()
    assert len(export["errors"]["recent_requests"]) == RECENT_ERRORS
    assert len(export["errors"]["recent_answered"]) == RECENT_ERRORS
    assert export["status"]["groups_total"] == MAX_ROWS * 3
    assert len(export["status"]["groups"]) == MAX_ROWS


async def test_both_routes_count_from_the_same_events() -> None:
    service = Service.create()
    await service.chat(NORMAL)
    export, metrics = await service.export(), await service.scrape()
    (entry,) = export["decisions"]["ended"]
    labels = {"class_": "normal", "outcome": "completed", "reason": "none"}
    assert entry["count"] == value(metrics, "engine_requests_ended_total", **labels) == 1


def test_every_setting_is_a_decision() -> None:
    """A new setting is not exported by itself. Add it to the list, or to the exception."""
    assert {f.name for f in fields(Limits)} == {*LIMITS, "queue_timeout_s"}
    assert {f.name for f in fields(IntakeLimits)} == set(INTAKE)


@pytest.mark.parametrize(
    ("text", "shown"),
    [
        ("6.1.0-alice-laptop", "6.1.0"),
        ("1.2.3+build.host", "1.2.3"),
        ("15.1", "15.1"),
        ("alice", "unknown"),
        ("", "unknown"),
    ],
)
def test_versions_keep_only_their_numbers(text: str, shown: str) -> None:
    assert machine_module.numeric_version(text) == shown


@pytest.mark.parametrize(
    ("text", "shown"),
    [
        ("Apple M3 Pro\n", "Apple M3 Pro"),
        ("Intel(R) Xeon(R) CPU @ 2.60GHz", "Intel(R) Xeon(R) CPU @ 2.60GHz"),
        ("AMD Ryzen 9 7950X 16-Core Processor", "AMD Ryzen 9 7950X 16-Core Processor"),
        ("13th Gen Intel(R) Core(TM) i7-13700K", "13th Gen Intel(R) Core(TM) i7-13700K"),
        ("alice's machine", "other"),
        ("Intel \\\\server\\share", "other"),
        ("AMD " + "x" * 200, "other"),
        ("", "unknown"),
    ],
)
def test_only_a_processor_name_is_shown(text: str, shown: str) -> None:
    assert machine_module.known_processor(text) == shown


@settings(max_examples=150, deadline=None)
@given(reports)
def test_any_report_gives_valid_json(found: StatusReport) -> None:
    service = Service.create()
    recorder = observe(service.app).recorder
    now = service.clock.monotonic()
    context = service.app.state.context
    export = build(context, recorder, Reading(now, found), None, {}, {})
    text = json.dumps(export, allow_nan=False)
    assert json.loads(text) == export
    # Words in the export come from the code, so they are all plain.
    assert text.isascii() and "\\" not in text


def test_the_fixed_words_are_not_real_codes() -> None:
    assert not {"other", "none"} & {*ReasonCode, *ErrorCode, *RequestState, *ServiceClass}
