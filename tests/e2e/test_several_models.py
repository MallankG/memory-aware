"""SCL-1: `engine serve` with two models. Simulated machine, real processes and real HTTP."""

import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from e2e.clients import Json
from e2e.fake_engine import ALIAS, GPU, LOADS, OTHER_ALIAS
from e2e.service import (
    LONG_TASK,
    REPLY_S,
    SOON_S,
    START_S,
    Installation,
    Service,
    StartService,
    fake_only,
)

from engine_app.contracts.memory import MIB

pytestmark = fake_only

MODELS = [{"alias": ALIAS, "weight": 3}, {"alias": OTHER_ALIAS, "weight": 1}]
BUDGET_MIB = 8_000


class Watch(threading.Thread):
    """Reads the status all the time and keeps every report."""

    def __init__(self, service: Service, operator: str) -> None:
        super().__init__(daemon=True)
        self.reports: list[Json] = []
        self._service = service
        self._operator = operator
        self._end = threading.Event()
        self.start()

    def run(self) -> None:
        while not self._end.wait(0.05):
            self.reports.append(self._service.status(self._operator))

    def stop(self) -> list[Json]:
        self._end.set()
        self.join(SOON_S)
        assert self.reports, "no status was read"
        return self.reports


def all_ready(report: Json) -> bool:
    return [w["state"] for w in report["workers"]] == ["ready", "ready"]


def serve_two(start: StartService, operator: str, **settings: Any) -> Service:
    more = {"budget": BUDGET_MIB, "shutdown_grace_s": 1, **settings}
    service: Service = start({**more, "models": MODELS}, alias=None)
    service.wait_status(operator, all_ready, "two ready models", START_S)
    return service


def test_scl_01_one_worker_is_killed_and_the_other_keeps_answering(
    start: StartService, chat: str, operator: str
) -> None:
    service = serve_two(start, operator)
    models = service.get(chat, "/v1/models").json()["data"]
    assert [model["id"] for model in models] == [ALIAS, OTHER_ALIAS]
    before = service.workers()
    assert len(before) == 2

    watch = Watch(service, operator)
    streams = {
        alias: service.stream(chat, LONG_TASK, 600, model=alias) for alias in (ALIAS, OTHER_ALIAS)
    }
    for stream in streams.values():
        stream.wait_text(REPLY_S)
    before[0].kill()
    killed_at = time.monotonic()

    ends = {alias: stream.wait_end(REPLY_S) for alias, stream in streams.items()}
    (lost,) = [alias for alias, end in ends.items() if end.code == "device_unavailable"]
    (other,) = [alias for alias, end in ends.items() if end.complete]
    assert any(at > killed_at for at in ends[other].text_at), "it went on after the kill"
    assert service.is_ready(), "one model can still answer"
    assert service.stream(chat, "hello", 8, model=other).wait_end(REPLY_S).complete

    service.wait_status(operator, all_ready, "the lost model again", START_S)
    assert service.stream(chat, "hello", 8, model=lost).wait_end(REPLY_S).complete
    assert before[1].pid in {p.pid for p in service.workers()}, "the other was never replaced"

    seen = set()
    for report in watch.stop():
        shares = [worker["share"].get("unified", 0) for worker in report["workers"]]
        assert sum(shares) <= BUDGET_MIB * MIB
        seen |= {worker["state"] for worker in report["workers"]}
        for pool in report["pools"]:
            assert pool["budget"] == BUDGET_MIB * MIB
            assert pool["in_use"] is None or pool["in_use"] <= pool["budget"]
    assert seen - {"ready"}, "the loss was visible"
    assert service.stop() == 0


def test_scl_01_the_status_names_each_model_and_its_share(
    start: StartService, operator: str
) -> None:
    service = serve_two(start, operator)
    report = service.status(operator)
    first, second = report["workers"]
    assert (first["model"], second["model"]) == (ALIAS, OTHER_ALIAS)
    assert first["share"]["unified"] > second["share"]["unified"] > 1_024 * MIB
    assert "projected_peak" in report["pools"][0]


def test_sec_03_a_revoked_key_loses_its_work_in_both_models(
    start: StartService, installation: Installation, operator: str
) -> None:
    service = serve_two(start, operator)
    key = installation.create_key("normal", "leaving")
    streams = [service.stream(key, LONG_TASK, 4_000, model=alias) for alias in (ALIAS, OTHER_ALIAS)]
    for stream in streams:
        stream.wait_text(REPLY_S)
    installation.revoke_key("leaving")
    for stream in streams:
        end = stream.wait_end(SOON_S)
        assert end.error is not None and not end.done


def test_models_that_do_not_fit_together_are_refused(
    installation: Installation, tmp_path: Path
) -> None:
    file = tmp_path / "settings.toml"
    file.write_text(
        f'budget = 2000\nmodels = [{{alias = "{ALIAS}"}}, {{alias = "{OTHER_ALIAS}"}}]\n'
    )
    code, child = installation.attempt("serve", "--config", str(file), timeout_s=START_S)
    assert code == 2 and "Traceback" not in child.output()
    assert "These models need at least" in child.output()
    assert "The budget is 2,000 MiB" in child.output()


def test_an_automatic_budget_is_divided_and_not_taken_twice(
    start: StartService, operator: str
) -> None:
    service: Service = start({"models": MODELS}, alias=None)
    report = service.wait_status(operator, all_ready, "two ready models", START_S)
    half = 12 * 1024 * MIB
    assert report["pools"][0]["budget"] == half
    assert sum(worker["share"]["unified"] for worker in report["workers"]) <= half


@pytest.mark.parametrize("alias", [ALIAS, OTHER_ALIAS])
def test_an_alias_on_the_command_line_serves_only_that_model(
    start: StartService, operator: str, alias: str
) -> None:
    service: Service = start({"models": MODELS}, alias=alias)
    report = service.status(operator)
    assert report["workers"] == [] and report["model"] == alias


# A machine with a separate GPU


@pytest.fixture(scope="module")
def gpu_machine(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Installation]:
    installation = Installation(tmp_path_factory.mktemp("gpu"))
    installation.extra = {GPU: "1"}
    try:
        installation.calibrate("--budget", "8000")
        yield installation
    finally:
        installation.close()


def test_mem_06_one_number_is_the_budget_of_the_gpu(gpu_machine: Installation) -> None:
    operator, key = gpu_machine.operator_key(), gpu_machine.create_key("normal")
    service = Service(gpu_machine, None, "--budget", "6000")
    try:
        service.wait_ready()
        assert service.stream(key, "hello", 8).wait_end(REPLY_S).complete
        budgets = {pool["id"]: pool["budget"] for pool in service.status(operator)["pools"]}
        assert budgets["gpu:0"] == 6_000 * MIB, "not the budget of system memory"
        assert "unified" not in budgets
    finally:
        service.close()
    code, child = gpu_machine.attempt("serve", ALIAS, "--budget", "24000", timeout_s=START_S)
    assert code == 2 and "for pool 'gpu:0'" in child.output()


def test_scl_01_two_models_divide_a_gpu_and_never_load_at_once(
    gpu_machine: Installation,
) -> None:
    operator, key = gpu_machine.operator_key(), gpu_machine.create_key("normal")
    loads = gpu_machine.home / LOADS
    loads.unlink(missing_ok=True)
    settings = {"budget": {"gpu:0": 8_000, "host": 3_000}, "models": MODELS, "shutdown_grace_s": 1}
    service = Service(gpu_machine, settings, alias=None, step_s=0.02)
    try:
        service.wait_ready()
        service.wait_status(operator, all_ready, "two ready models", START_S)
        watch = Watch(service, operator)
        for process in service.workers():
            process.kill()
        service.wait_status(operator, lambda r: not all_ready(r), "the loss", START_S)
        service.wait_status(operator, all_ready, "both models again", START_S)
        for alias in (ALIAS, OTHER_ALIAS):
            assert service.stream(key, "hello", 8, model=alias).wait_end(REPLY_S).complete
        for report in watch.stop():
            for pool, budget in (("gpu:0", 8_000), ("host", 3_000)):
                shares = [worker["share"].get(pool, 0) for worker in report["workers"]]
                assert sum(shares) <= budget * MIB
    finally:
        service.close()
    lines = loads.read_text().splitlines()
    assert len(lines) == 8, "two models, loaded twice"
    for start_line, end_line in zip(lines[::2], lines[1::2], strict=True):
        assert start_line.replace("start", "end") == end_line, "one load ends before the next"
