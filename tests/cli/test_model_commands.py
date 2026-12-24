from pathlib import Path

import pytest
from catalog.support import Hub, local, model, running_hub
from typer.testing import CliRunner, Result

from engine_app.catalog import ModelCatalog
from engine_app.cli import catalog as shared
from engine_app.cli.main import build_app
from engine_app.contracts.platform import AppPaths


def run(*words: str) -> Result:
    return CliRunner().invoke(build_app(), list(words))


@pytest.fixture
def models(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    paths = AppPaths(*(tmp_path / name for name in ("config", "data", "models", "logs")))
    monkeypatch.setattr(shared, "standard_paths", lambda: paths)
    return paths.models


def use(hub: Hub, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        shared, "ModelCatalog", lambda path: ModelCatalog(path, [model()], local(hub.server_port))
    )


def test_mod_02_catalog_shows_models_licenses_and_the_format_note(models: Path) -> None:
    result = run("catalog")
    assert result.exit_code == 0
    for text in ("coder-1.5b", "coder-7b", "coder-14b", "Apache-2.0", "GGUF Q4_K_M"):
        assert text in result.stdout
    assert "coder is another name for coder-7b" in result.stdout
    assert "answers can differ" in result.stdout
    assert not models.exists()


def test_mod_01_pull_list_remove(models: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with running_hub() as hub:
        use(hub, monkeypatch)
        assert "No model is installed" in run("list").stdout
        pulled = run("pull", "small", "--backend", "mlx")
        assert (pulled.exit_code, pulled.stdout) == (0, "small is ready for mlx.\n")
        assert "ready" in run("list").stdout
        (models / "tiny.mlx" / "config.json").unlink()
        assert "engine pull" in run("list").stdout
        assert run("remove", "tiny").stdout == "Removed tiny (mlx).\n"
        assert not (models / "tiny.mlx").exists()
        again = run("remove", "tiny")
        assert again.exit_code == 1 and "not installed" in again.stderr


def test_mod_01_failed_pull_is_explained(models: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with running_hub() as hub:
        use(hub, monkeypatch)
        hub.status = 503
        failed = run("pull", "tiny", "--backend", "mlx")
        assert failed.exit_code == 1 and "503" in failed.stderr
        assert str(models) not in failed.output
    unknown = run("pull", "../tiny")
    assert unknown.exit_code == 1 and "not in the catalog" in unknown.stderr
