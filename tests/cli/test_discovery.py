import sys
from pathlib import Path

import pytest
from fastapi import FastAPI
from typer.testing import CliRunner

from engine_app import __version__, discovery
from engine_app.cli.main import build_app


def test_sample_command_was_discovered() -> None:
    result = CliRunner().invoke(build_app(), ["version"])
    assert result.exit_code == 0 and result.stdout.strip() == __version__


@pytest.fixture
def package(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An empty package outside the source tree, standing in for a new folder."""
    root = tmp_path / "sample_pkg"
    root.mkdir()
    (root / "__init__.py").touch()
    monkeypatch.syspath_prepend(tmp_path)
    yield_name = "sample_pkg"
    for name in [n for n in sys.modules if n.split(".")[0] == yield_name]:
        monkeypatch.delitem(sys.modules, name)
    return root


def add(root: Path, folder: str, file: str, text: str) -> None:
    (root / folder).mkdir()
    (root / folder / "__init__.py").touch()
    (root / folder / file).write_text(text)


def test_new_route_folder_needs_no_registration(package: Path) -> None:
    add(package, "extra", "routes.py", "def register(app): app.get('/extra')(lambda: 1)\n")
    add(package, "not_a_route", "other.py", "raise RuntimeError\n")
    (register,) = discovery.route_registrars("sample_pkg")
    app = FastAPI()
    register(app)
    assert app.url_path_for("<lambda>") == "/extra"


def test_new_command_file_needs_no_registration(package: Path) -> None:
    (package / "hello.py").write_text("def register(app): app.append('hello')\n")
    (package / "helper.py").write_text("x = 1\n")
    found: list[str] = []
    for register in discovery.command_registrars("sample_pkg"):
        register(found)
    assert found == ["hello"]


def test_broken_module_is_reported(package: Path) -> None:
    add(package, "broken", "plugin.py", "import no_such_library\n")
    with pytest.raises(ModuleNotFoundError):
        discovery.backends("sample_pkg")


def test_plugin_must_have_the_right_type(package: Path) -> None:
    add(package, "wrong", "plugin.py", "PLUGIN = 1\n")
    with pytest.raises(TypeError):
        discovery.platforms("sample_pkg")


def test_fakes_are_plugins() -> None:
    assert discovery.backends()["fake"].probe().ok
    assert discovery.platforms()["fake"].probe().ok
