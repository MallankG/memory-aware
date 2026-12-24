"""Live controls through the public API and the real worker process."""

from typing import Any

import httpx
from e2e.service import LONG_TASK, REPLY_S, StartService, fake_only


@fake_only  # The budgets below are sizes of the simulated machine.
def test_ops_01_ops_02_live_controls_reach_the_worker(
    start: StartService, chat: str, operator: str
) -> None:
    service = start({"limits": {"max_active": 1, "max_groups": 1}})

    def send(method: str, path: str, body: Any = None, **headers: str) -> httpx.Response:
        named = {name.replace("_", "-"): value for name, value in headers.items()}
        allowed = {"Authorization": f"Bearer {operator}", **named}
        return service.http.request(method, path, json=body, headers=allowed)

    service.stream(chat, LONG_TASK, 3000, id="running").wait_text(REPLY_S)
    service.stream(chat, LONG_TASK, 5, id="waiting")
    waiting = service.wait_request(chat, "waiting", "queued")
    assert waiting["service_class"] == "normal"
    found = service.get(operator, "/api/requests").json()["requests"]
    (internal,) = (r["id"] for r in found if r["public_id"] == "waiting")
    changed = send("PATCH", f"/api/requests/{internal}", {"service_class": "background"})
    assert changed.status_code == 200, changed.text
    assert service.request(chat, "waiting")["service_class"] == "background"

    status = service.status(operator)
    (group,), (pool,) = status["groups"], status["pools"]
    assert pool["projected_peak"] > pool["reserved"] > 0
    address, version = f"/api/groups/{group['id']}", str(group["version"])
    assert send("POST", f"{address}/pause", If_Match=version).status_code == 200
    stale = send("POST", f"{address}/pause", If_Match=version)
    assert (stale.status_code, stale.json()["error"]["code"]) == (409, "stale_version")
    (paused,) = service.status(operator)["groups"]
    assert paused["paused"]

    lower = pool["budget"] // 2**20 - 64
    change = {"generation": status["generation"], "budget_mib": {pool["id"]: lower}}
    preview = send("PUT", "/api/settings", {"mode": "preview", **change})
    assert preview.status_code == 200, preview.text
    assert send("PUT", "/api/settings", {"mode": "apply", **change}).json()["applied"]
    again = send("PUT", "/api/settings", {"mode": "apply", **change})
    assert (again.status_code, again.json()["error"]["code"]) == (409, "stale_version")
    assert service.status(operator)["pools"][0]["budget"] == lower * 2**20
    resumed = send("POST", f"{address}/resume", If_Match=str(paused["version"]))
    assert resumed.status_code == 200
