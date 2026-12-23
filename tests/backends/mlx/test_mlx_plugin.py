"""These run on every system, with or without MLX."""

import importlib.util
import platform
import subprocess
import sys

import pytest

from engine_app.backends.mlx.plugin import PLUGIN, probe
from engine_app.discovery import backends


def test_the_plugin_is_discovered() -> None:
    assert backends()["mlx"] is PLUGIN


def test_importing_the_plugin_does_not_load_mlx() -> None:
    code = (
        "import sys, engine_app.backends.mlx.plugin\n"
        "assert not {'mlx', 'mlx_lm', 'transformers'} & sys.modules.keys()"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.parametrize(
    ("system", "machine", "reason"),
    [("win32", "AMD64", "macOS and Linux"), ("darwin", "x86_64", "Apple silicon")],
)
def test_unsupported_systems_get_a_reason(
    monkeypatch: pytest.MonkeyPatch, system: str, machine: str, reason: str
) -> None:
    monkeypatch.setattr(sys, "platform", system)
    monkeypatch.setattr(platform, "machine", lambda: machine)
    result = probe()
    assert not result.ok and reason in result.reason


def test_a_missing_library_gets_a_reason(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    result = probe()
    assert not result.ok and "uv sync --extra mlx" in result.reason


def test_an_installed_library_is_available() -> None:
    pytest.importorskip("mlx_lm", reason="MLX-LM is not installed")
    assert probe().ok
