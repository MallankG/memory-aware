from pathlib import Path

import pytest
from typer.testing import CliRunner, Result

from engine_app.backends.fake.backend import FAKE_MODEL
from engine_app.cli import wiring
from engine_app.cli.main import build_app
from engine_app.contracts.memory import MIB, UNIFIED
from engine_app.contracts.requests import Limits
from engine_app.memory import CalibrationTable


class Store:
    def __init__(self) -> None:
        self.table: CalibrationTable | None = None
        self.saves = 0

    def load(self) -> CalibrationTable | None:
        return self.table

    def save(self, table: CalibrationTable) -> None:
        self.table = table
        self.saves += 1


@pytest.fixture
def store(monkeypatch: pytest.MonkeyPatch) -> Store:
    store = Store()
    budgets = {UNIFIED: 3072 * MIB}
    setup = wiring.ModelSetup(FAKE_MODEL, budgets, Limits(max_active=1))
    monkeypatch.setattr(wiring, "model_setup", lambda options: setup)
    monkeypatch.setattr(wiring, "table_store", lambda model: store)
    return store


def run(*arguments: str) -> Result:
    return CliRunner().invoke(build_app(), ["calibrate", "coder", *arguments])


def test_measures_saves_and_says_what_can_run(store: Store) -> None:
    result = run()
    assert result.exit_code == 0, result.output
    assert "Requests of up to 32,768 tokens" in result.stdout
    assert "Time ran out" not in result.stdout
    first, saves = store.table, store.saves
    assert first is not None and saves
    assert run().exit_code == 0
    assert store.table == first and store.saves == saves, "nothing was measured again"


def test_a_table_from_elsewhere_is_kept_until_the_user_says_fresh(store: Store) -> None:
    old = CalibrationTable("measured on another machine")
    store.table = old
    refused = run()
    assert refused.exit_code == 2 and "--fresh" in refused.stderr
    assert store.table == old
    assert run("--fresh").exit_code == 0
    assert store.table.source != old.source


def test_a_budget_that_is_too_small_is_a_clear_failure(
    store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    setup = wiring.ModelSetup(FAKE_MODEL, {UNIFIED: 100 * MIB}, Limits())
    monkeypatch.setattr(wiring, "model_setup", lambda options: setup)
    result = run()
    assert result.exit_code == 2 and "does not fit its memory budget" in result.stderr


def test_a_budget_without_room_for_any_request_is_a_failure(
    store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    setup = wiring.ModelSetup(FAKE_MODEL, {UNIFIED: 1500 * MIB}, Limits())
    monkeypatch.setattr(wiring, "model_setup", lambda options: setup)
    result = run()
    assert result.exit_code == 1 and "No size could be measured" in result.stderr


def test_options_reach_the_wiring(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    seen: list[wiring.ServeOptions] = []

    def setup(options: wiring.ServeOptions) -> wiring.ModelSetup:
        seen.append(options)
        raise wiring.SetupProblem("no such model")

    monkeypatch.setattr(wiring, "model_setup", setup)
    file = tmp_path / "engine.toml"
    result = run("--budget", "4096", "--config", str(file), "--backend", "fake")
    assert result.exit_code == 2 and "no such model" in result.stderr
    assert seen == [wiring.ServeOptions("coder", None, "4096", file, "fake")]
