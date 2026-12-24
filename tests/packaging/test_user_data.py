import importlib
from pathlib import Path
from typing import Any

import pytest

from engine_app.contracts.platform import AppPaths

user_data: Any = importlib.import_module("user_data")


@pytest.fixture
def paths(tmp_path: Path) -> AppPaths:
    root = tmp_path / "memory-aware-engine"
    paths = AppPaths(root / "config", root / "data", root / "data" / "models", root / "logs")
    for folder in (paths.config, paths.models, paths.logs):
        folder.mkdir(parents=True)
        (folder / "file").touch()
    return paths


def test_plt_04_models_are_deleted_only_when_asked(paths: AppPaths) -> None:
    assert user_data.main("show", paths) == 0
    assert (paths.models / "file").exists()
    assert user_data.main("models", paths) == 0
    assert not paths.models.exists() and (paths.config / "file").exists()


def test_all_data_leaves_nothing(paths: AppPaths) -> None:
    assert user_data.main("all", paths) == 0
    assert not paths.config.parent.exists()


def test_an_unknown_word_deletes_nothing(paths: AppPaths) -> None:
    assert user_data.main("model", paths) == 2
    assert (paths.models / "file").exists()


def test_models_behind_a_link_are_kept(
    paths: AppPaths, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    elsewhere = tmp_path / "big-disk"
    paths.models.rename(elsewhere)
    try:
        paths.models.symlink_to(elsewhere, target_is_directory=True)
    except OSError:
        pytest.skip("this account may not create links")
    assert user_data.main("models", paths) == 0
    assert not paths.models.is_symlink() and (elsewhere / "file").exists()
    assert "are kept" in capsys.readouterr().out
