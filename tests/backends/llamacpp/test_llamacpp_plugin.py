"""These run on every system, with or without llama.cpp."""

import importlib.util
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import pytest

from engine_app.backends.llamacpp.plugin import PLUGIN, probe
from engine_app.contracts.memory import MIB
from engine_app.discovery import backends


def test_the_plugin_is_discovered() -> None:
    assert backends()["llamacpp"] is PLUGIN


def test_importing_the_plugin_does_not_load_the_library() -> None:
    code = (
        "import sys, engine_app.backends.llamacpp.plugin\n"
        "assert not {'llama_cpp', 'numpy', 'jinja2', 'pynvml'} & sys.modules.keys()"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_a_missing_library_gets_a_reason(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    result = probe()
    assert not result.ok and "uv sync --extra llamacpp" in result.reason


def test_a_library_that_does_not_load_gets_a_reason(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(name: str) -> None:
        raise OSError("libcudart.so.12 is missing")

    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(importlib, "import_module", broken)
    result = probe()
    assert not result.ok and "libcudart.so.12" in result.reason


def test_without_a_gpu_the_backend_is_available_with_a_warning(library: Any) -> None:
    result = probe()
    assert result.ok
    if library.cuda_device() is None:
        assert "CPU" in result.reason


def test_a_gpu_is_named_and_is_not_a_warning(monkeypatch: pytest.MonkeyPatch) -> None:
    """Measured memory counts only for this text, so it may not change with free memory."""
    gpu = SimpleNamespace(model="NVIDIA GeForce RTX 4070", total=12_282 * MIB)
    native = SimpleNamespace(cuda_device=lambda: gpu)
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(importlib, "import_module", lambda name: native)
    result = probe()
    assert result.ok and result.reason == ""
    assert result.device == "NVIDIA GeForce RTX 4070, 12,282 MiB"
