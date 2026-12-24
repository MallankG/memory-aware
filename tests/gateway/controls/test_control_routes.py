"""The control routes, against scripted answers and against a real engine on the fake backend."""

import json
from collections.abc import AsyncGenerator, Callable, Sequence
from dataclasses import replace

import httpx
import pytest
from engine.real import RealHarness

from engine_app.backends.fake.backend import FAKE_MODEL, default_reply
from engine_app.contracts.backend import RowSpec
from engine_app.contracts.enums import ReasonCode, RequestState, ServiceClass, WorkerState
from engine_app.contracts.errors import ErrorCode
from engine_app.contracts.gateway import Principal
from engine_app.contracts.memory import MIB, UNIFIED
from engine_app.contracts.messages import (
    ApplyBudget,
    Control,
    PauseGroup,
    PreviewBudget,
    Queued,
    Reply,
    RequestEvent,
    ResumeGroup,
    SetClass,
    Submit,
)
from engine_app.contracts.status import StatusReport
from engine_app.engine import EngineRequest
from engine_app.gateway.factory import create_app
from engine_app.gateway.fake import DEFAULT_KEYS, OPERATOR_KEY, FakeRegistry, fake_context
from engine_app.platforms.fake.clock import FakeClock

REVIEW = Principal("review", ServiceClass.BACKGROUND)


class ScriptedWorker:
    """Notes every control and answers it as told."""

    def __init__(self, answer: Callable[[Control], Reply] | None = None) -> None:
        self.state = WorkerState.READY
        self.models: Sequence[str] = ["fake"]
        self.sent: list[Control] = []
        self.answer = answer or (lambda command: Reply(call_id=command.call_id))

    def submit(self, request: Submit) -> AsyncGenerator[RequestEvent]:
        raise NotImplementedError

    async def cancel(self, request_id: str, reason: ReasonCode) -> None:
        raise NotImplementedError

    async def status(self) -> StatusReport:
        raise NotImplementedError

    async def control(self, command: Control) -> Reply:
        self.sent.append(command)
        return self.answer(command)


class EngineWorker(ScriptedWorker):
    """Sends controls to a real engine and lets it take one step."""

    def __init__(self, harness: RealHarness) -> None:
        super().__init__()
        self.harness = harness

    async def control(self, command: Control) -> Reply:
        replies: list[Reply] = []
        self.harness.engine.control(command, replies.append)
        await self.harness.ticks(1)
        (reply,) = replies
        return reply


class Service:
    def __init__(self, worker: ScriptedWorker) -> None:
        self.worker = worker
        self.registry = FakeRegistry(FakeClock())
        context = replace(
            fake_context(FakeClock(), FAKE_MODEL), worker=worker, registry=self.registry
        )
        self.app = create_app(context)

    async def call(
        self, method: str, path: str, body: object = None, key: str = OPERATOR_KEY, **headers: str
    ) -> httpx.Response:
        content = body if isinstance(body, bytes) or body is None else json.dumps(body).encode()
        transport = httpx.ASGITransport(app=self.app)
        named = {name.replace("_", "-"): value for name, value in headers.items()}
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:9000") as http:
            return await http.request(
                method, path, content=content, headers={"Authorization": f"Bearer {key}", **named}
            )

    def queued(self) -> str:
        record = self.registry.open(REVIEW, "mine", "fake")
        self.registry.record(record.id, Queued(request_id=record.id, prompt_tokens=5))
        return record.id


def code(response: httpx.Response) -> str:
    found = response.json()["error"]["code"]
    assert isinstance(found, str)
    return found


BUDGET = {"mode": "preview", "generation": 1, "budget_mib": {UNIFIED: 4096}}
CALLS: list[tuple[str, str, object]] = [
    ("PATCH", "/api/requests/req_1", {"service_class": "normal"}),
    ("POST", "/api/groups/1/pause", None),
    ("POST", "/api/groups/1/resume", None),
    ("PUT", "/api/settings", BUDGET),
]


@pytest.mark.parametrize(("method", "path", "body"), CALLS)
async def test_only_the_operator_may_use_controls(method: str, path: str, body: object) -> None:
    service = Service(ScriptedWorker())
    service.queued()
    denied = await service.call(method, path, body, key="review-key", If_Match='"1"')
    assert denied.status_code == 403 and code(denied) == "insufficient_scope"
    unknown = await service.call(method, path, body, key="wrong", If_Match='"1"')
    assert unknown.status_code == 401
    assert service.worker.sent == []


async def test_messages_carry_what_the_operator_sent() -> None:
    service = Service(ScriptedWorker())
    name = service.queued()
    calls = [
        await service.call("PATCH", f"/api/requests/{name}", {"service_class": "interactive"}),
        await service.call("POST", "/api/groups/3/pause", If_Match='"7"'),
        await service.call("POST", "/api/groups/3/resume", If_Match="8"),
        await service.call("PUT", "/api/settings", BUDGET),
        await service.call("PUT", "/api/settings", {**BUDGET, "mode": "apply"}),
    ]
    assert [r.status_code for r in calls] == [200] * 5
    assert calls[0].json() == {"id": name, "service_class": "interactive"}
    assert calls[1].json() == {"id": 3, "paused": True}
    assert calls[2].json() == {"id": 3, "paused": False}
    change, pause, resume, preview, apply = service.worker.sent
    assert isinstance(change, SetClass) and change.service_class is ServiceClass.INTERACTIVE
    assert isinstance(pause, PauseGroup) and (pause.group_id, pause.version) == (3, 7)
    assert isinstance(resume, ResumeGroup) and (resume.group_id, resume.version) == (3, 8)
    assert isinstance(preview, PreviewBudget) and isinstance(apply, ApplyBudget)
    assert preview.budgets == apply.budgets == {UNIFIED: 4096 * MIB}
    assert len({command.call_id for command in service.worker.sent}) == 5


@pytest.mark.parametrize("header", ["", "*", "abc", '"1", "2"', 'W/"1"', "-1", '"1'])
async def test_a_group_needs_one_plain_version(header: str) -> None:
    service = Service(ScriptedWorker())
    response = await service.call("POST", "/api/groups/1/pause", If_Match=header)
    assert response.status_code == 400 and response.json()["error"]["param"] == "If-Match"
    assert service.worker.sent == []


@pytest.mark.parametrize(
    ("body", "expected", "param"),
    [
        ({**BUDGET, "extra": 1}, "unsupported_field", "extra"),
        ({"generation": 1, "budget_mib": {}}, "invalid_request", "mode"),
        ({**BUDGET, "mode": "maybe"}, "invalid_request", "mode"),
        ({**BUDGET, "generation": "1"}, "invalid_request", "generation"),
        ({**BUDGET, "budget_mib": {UNIFIED: 1.5}}, "invalid_request", "budget_mib.unified"),
        ({**BUDGET, "budget_mib": {UNIFIED: True}}, "invalid_request", "budget_mib.unified"),
        (b"[" * 10_000, "invalid_request", None),
        (b"", "invalid_request", None),
        (b"\xff", "invalid_request", None),
    ],
)
async def test_a_wrong_body_is_explained(body: object, expected: str, param: str | None) -> None:
    service = Service(ScriptedWorker())
    response = await service.call("PUT", "/api/settings", body)
    assert response.status_code == 400 and code(response) == expected
    assert response.json()["error"]["param"] == param
    assert service.worker.sent == []


async def test_a_large_body_is_refused() -> None:
    response = await Service(ScriptedWorker()).call("PUT", "/api/settings", b" " * 17_000)
    assert response.status_code == 413 and code(response) == "body_too_large"


async def test_unknown_and_finished_requests() -> None:
    service = Service(
        ScriptedWorker(
            lambda c: Reply(call_id=c.call_id, error=ErrorCode.REQUEST_NOT_FOUND, message="Gone.")
        )
    )
    body = {"service_class": "normal"}
    unknown = await service.call("PATCH", "/api/requests/ghost", body)
    assert unknown.status_code == 404 and code(unknown) == "request_not_found"
    # The operator uses the internal ID, not the one the client chose.
    assert (await service.call("PATCH", "/api/requests/mine", body)).status_code == 404
    known = await service.call("PATCH", f"/api/requests/{service.queued()}", body)
    assert known.status_code == 409 and code(known) == "invalid_state"
    group = await service.call("POST", "/api/groups/1/pause", If_Match="1")
    assert group.status_code == 404
    assert (await service.call("POST", "/api/groups/x/pause", If_Match="1")).status_code == 404


@pytest.mark.parametrize(
    ("state", "expected"),
    [(WorkerState.LOADING, "loading"), (WorkerState.FAILED, "device_unavailable")],
)
async def test_without_a_running_model(state: WorkerState, expected: str) -> None:
    service = Service(ScriptedWorker())
    service.worker.state = state
    response = await service.call("PUT", "/api/settings", BUDGET)
    assert response.status_code == 503 and code(response) == expected
    assert service.worker.sent == []


# With an engine


async def test_ops_01_budget_over_http() -> None:
    h = RealHarness()
    service = Service(EngineWorker(h))
    h.submit("a", prompt=7000, output=40)
    await h.ticks(3)
    before = h.engine.report()

    async def put(mode: str, generation: int, size: int) -> httpx.Response:
        body = {"mode": mode, "generation": generation, "budget_mib": {UNIFIED: size}}
        return await service.call("PUT", "/api/settings", body)

    for mode in ("preview", "apply"):
        unsafe = await put(mode, 1, 1600)
        assert unsafe.status_code == 409 and code(unsafe) == "unsafe_budget"
        details = unsafe.json()["details"]
        assert details["blockers"] == ["a"] and details["projected_mib"][UNIFIED] > 1600
    after = h.engine.report()
    assert after.generation == 1 and after.groups == before.groups
    assert [p.budget for p in after.pools] == [p.budget for p in before.pools]

    preview = await put("preview", 1, 4096)
    assert preview.status_code == 200 and preview.json()["applied"] is False
    applied = await put("apply", 1, 4096)
    assert applied.json()["applied"] is True and applied.json()["generation"] == 2
    stale = await put("apply", 1, 5000)
    assert stale.status_code == 409 and code(stale) == "stale_version"
    assert stale.json()["details"]["generation"] == 2
    for size, message in ((1023, "at least 1,024 MiB"), (18_433, "at most 18,432 MiB")):
        wrong = await put("apply", 2, size)
        assert wrong.status_code == 400 and message in wrong.json()["error"]["message"]
    await h.until_idle()
    assert h.text("a") == bytes(default_reply(RowSpec("a", (97,) * 7000, 40))).decode()


async def test_ops_02_pause_and_class_over_http() -> None:
    h = RealHarness(limits=replace(RealHarness().limits, max_active=1, max_groups=1))
    service = Service(EngineWorker(h))
    h.submit("a", output=40)
    await h.ticks(2)
    version = h.engine.report().groups[0].version
    path = "/api/groups/1"
    assert (await service.call("POST", f"{path}/pause", If_Match=f'"{version}"')).is_success
    assert h.states() == {"a": "paused"}
    stale = await service.call("POST", f"{path}/resume", If_Match=f'"{version}"')
    assert stale.status_code == 409 and code(stale) == "stale_version"

    name = service.queued()
    h.engine.submit(EngineRequest(name, "review", ServiceClass.BACKGROUND, (97,), 2))
    await h.ticks(1)
    change = {"service_class": "interactive"}
    assert (await service.call("PATCH", f"/api/requests/{name}", change)).is_success
    (waiting,) = (r for r in h.engine.report().requests if r.state is RequestState.QUEUED)
    assert waiting.service_class is ServiceClass.INTERACTIVE

    assert (await service.call("POST", f"{path}/resume", If_Match=f'"{version + 1}"')).is_success
    await h.until_idle()
    late = await service.call("PATCH", f"/api/requests/{name}", change)
    assert late.status_code == 409 and code(late) == "invalid_state"


async def test_the_page_part_needs_no_key_and_is_served() -> None:
    service = Service(ScriptedWorker())
    script = await service.call("GET", "/ui/controls/controls.js", key="")
    style = await service.call("GET", "/ui/controls/controls.css", key="")
    assert script.headers["content-type"].startswith("text/javascript")
    assert style.headers["content-type"].startswith("text/css")
    assert "export function mountControls" in script.text and script.text.isascii()


async def test_the_registry_learns_a_class_only_after_the_worker_accepted_it() -> None:
    service = Service(ScriptedWorker())
    name = service.queued()

    def shown() -> ServiceClass:
        (record,) = service.registry.list(DEFAULT_KEYS[OPERATOR_KEY])
        return record.service_class

    def refuse(command: Control) -> Reply:
        assert shown() is ServiceClass.BACKGROUND, "noted before the worker answered"
        return Reply(call_id=command.call_id, error=ErrorCode.INVALID_STATE, message="No.")

    service.worker.answer = refuse
    change = {"service_class": "interactive"}
    assert (await service.call("PATCH", f"/api/requests/{name}", change)).status_code == 409
    assert shown() is ServiceClass.BACKGROUND
    service.worker.answer = lambda command: Reply(call_id=command.call_id)
    assert (await service.call("PATCH", f"/api/requests/{name}", change)).status_code == 200
    assert shown() is ServiceClass.INTERACTIVE
