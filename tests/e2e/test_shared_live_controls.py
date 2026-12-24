"""Live budgets and paused groups with two real engines. The models are simulated."""

from typing import Any

import httpx
from e2e.fake_engine import ALIAS, OTHER_ALIAS
from e2e.service import LONG_TASK, REPLY_S, START_S, StartService, fake_only
from e2e.test_several_models import BUDGET_MIB, Watch, all_ready, serve_two

from engine_app.contracts.memory import MIB

pytestmark = fake_only


def test_obs_05_a_shared_budget_changes_live_and_survives_a_restart(
    start: StartService, chat: str, operator: str
) -> None:
    service = serve_two(start, operator)
    key = {"Authorization": f"Bearer {operator}"}

    def budget(mode: str, generation: int, mib: int) -> httpx.Response:
        body = {"mode": mode, "generation": generation, "budget_mib": {"unified": mib}}
        return service.http.put("/api/settings", json=body, headers=key)

    def total(report: dict[str, Any]) -> int:
        return sum(worker["share"].get("unified", 0) for worker in report["workers"])

    watch = Watch(service, operator)
    for alias in (ALIAS, OTHER_ALIAS):
        service.stream(chat, LONG_TASK, 3_000, model=alias).wait_text(REPLY_S)
    assert service.status(operator)["pools"][0]["projected_peak"]

    assert budget("preview", 1, 6_000).status_code == 200
    assert service.status(operator)["pools"][0]["budget"] == BUDGET_MIB * MIB
    assert budget("apply", 1, 6_000).json()["applied"]
    report = service.status(operator)
    assert report["generation"] == 2 and total(report) <= report["pools"][0]["budget"]
    assert report["pools"][0]["budget"] == 6_000 * MIB

    assert budget("apply", 1, 7_000).status_code == 409, "made for older settings"
    assert budget("apply", 2, 1_100).status_code >= 400, "less than both models need"
    assert service.status(operator)["pools"][0]["budget"] == 6_000 * MIB
    assert budget("apply", 2, 7_000).json()["applied"]

    groups = service.status(operator)["groups"]
    assert len({group["id"] for group in groups}) == 2, "one in each model"
    for group in groups:
        match = {**key, "If-Match": str(group["version"])}
        paused = service.http.post(f"/api/groups/{group['id']}/pause", headers=match)
        assert paused.status_code == 200

    for process in service.workers():
        process.kill()
    service.wait_status(operator, lambda r: not all_ready(r), "the loss", START_S)
    report = service.wait_status(operator, all_ready, "both models again", START_S)
    assert report["pools"][0]["budget"] == 7_000 * MIB, "not that of the settings file"
    old = {**key, "If-Match": str(groups[0]["version"])}
    late = service.http.post(f"/api/groups/{groups[0]['id']}/resume", headers=old)
    assert late.status_code >= 400, "this group ended with its process"
    assert budget("apply", report["generation"], 5_000).json()["applied"]
    for seen in watch.stop():
        assert total(seen) <= BUDGET_MIB * MIB
