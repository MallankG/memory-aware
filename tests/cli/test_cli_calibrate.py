from pathlib import Path

import pytest
from typer.testing import CliRunner, Result

from engine_app.backends.fake.backend import FAKE_MODEL
from engine_app.cli import calibrate, wiring
from engine_app.cli.main import build_app
from engine_app.contracts.memory import MIB, UNIFIED
from engine_app.contracts.platform import Platform
from engine_app.contracts.requests import Limits, ModelProfile, Settings
from engine_app.memory import CalibrationTable
from engine_app.platforms.fake.platform import FakePlatform
from engine_app.worker.calibration import CalibrationStore
from engine_app.worker.measuring import MeasureJob, MeasuringFailed


def setup(budget: int, limits: Limits) -> wiring.ModelSetup:
    settings = Settings("coder", limits=limits)
    return wiring.ModelSetup(FAKE_MODEL, ModelProfile(), settings, {UNIFIED: budget * MIB})


@pytest.fixture
def store(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> CalibrationStore:
    platform = FakePlatform(tmp_path)
    monkeypatch.setattr(wiring, "platform", lambda: platform)
    monkeypatch.setattr(wiring, "model_setup", lambda *_: setup(3072, Limits(max_active=1)))
    return CalibrationStore(platform)


def run(*arguments: str) -> Result:
    return CliRunner().invoke(build_app(), ["calibrate", "coder", *arguments])


def test_measures_saves_and_says_what_can_run(store: CalibrationStore) -> None:
    result = run()
    assert result.exit_code == 0, result.output
    assert "Requests of up to 32,768 tokens" in result.stdout
    assert "Time ran out" not in result.stdout
    first = store.read(FAKE_MODEL)
    assert first is not None
    again = run()
    assert again.exit_code == 0 and store.read(FAKE_MODEL) == first
    assert again.stderr.splitlines() == ["loading the model"], "nothing was measured again"


def test_a_table_from_elsewhere_is_kept_until_the_user_says_fresh(store: CalibrationStore) -> None:
    old = CalibrationTable("measured on another machine")
    store.write(FAKE_MODEL, old)
    refused = run()
    assert refused.exit_code == 2 and "--fresh" in refused.stderr
    assert store.read(FAKE_MODEL) == old
    assert run("--fresh").exit_code == 0
    fresh = store.read(FAKE_MODEL)
    assert fresh is not None and fresh.source != old.source


def test_a_budget_that_is_too_small_is_a_clear_failure(
    store: CalibrationStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(wiring, "model_setup", lambda *_: setup(100, Limits()))
    result = run()
    assert result.exit_code == 2 and "does not fit its memory budget" in result.stderr


def test_a_budget_without_room_for_any_request_is_a_failure(
    store: CalibrationStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(wiring, "model_setup", lambda *_: setup(1500, Limits()))
    result = run()
    assert result.exit_code == 1 and "No size could be measured" in result.stderr


def test_options_reach_the_wiring(
    store: CalibrationStore, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen: list[wiring.ServeOptions] = []

    def refuse(options: wiring.ServeOptions, here: Platform) -> wiring.ModelSetup:
        seen.append(options)
        raise wiring.SetupProblem("no such model")

    monkeypatch.setattr(wiring, "model_setup", refuse)
    file = tmp_path / "engine.toml"
    result = run("--budget", "4096", "--config", str(file), "--backend", "fake")
    assert result.exit_code == 2 and "no such model" in result.stderr
    assert seen == [wiring.ServeOptions("coder", None, "4096", file, "fake")]


@pytest.mark.parametrize("chosen", [None, {UNIFIED: 3072}])
def test_the_child_knows_whether_the_user_chose_the_budget(
    store: CalibrationStore, monkeypatch: pytest.MonkeyPatch, chosen: dict[str, int] | None
) -> None:
    """Only then may the budget of a GPU, which this process cannot see, be automatic."""
    jobs: list[MeasureJob] = []

    def refuse(job: MeasureJob, *_: object, **__: object) -> None:
        jobs.append(job)
        raise MeasuringFailed("enough")

    settings = Settings("coder", budget_mib=chosen)
    ready = wiring.ModelSetup(FAKE_MODEL, ModelProfile(), settings, {UNIFIED: 3072 * MIB})
    monkeypatch.setattr(wiring, "model_setup", lambda *_: ready)
    monkeypatch.setattr(calibrate, "measure_in_child", refuse)
    assert run().exit_code == 2
    assert jobs[0].automatic is (chosen is None)
