"""A tiny random model, made locally. These tests use the CPU unless a GPU is asked for.

Set ENGINE_TEST_LLAMACPP_DEVICE=gpu on a machine with an NVIDIA GPU and a CUDA build of
llama.cpp. That also enables the tests marked `cuda`.
"""

import importlib.util
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import psutil
import pytest
from backends.llamacpp.tiny_gguf import write_gguf

from engine_app.contracts.requests import ModelRef

MISSING = "llama-cpp-python is not installed (uv sync --extra llamacpp, needs a compiler)"
ON_GPU = os.environ.get("ENGINE_TEST_LLAMACPP_DEVICE") == "gpu"


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    for item in items:
        if item.get_closest_marker("cuda") and not ON_GPU:
            reason = "set ENGINE_TEST_LLAMACPP_DEVICE=gpu on a machine with an NVIDIA GPU"
            item.add_marker(pytest.mark.skip(reason=reason))


@pytest.fixture
def library(monkeypatch: pytest.MonkeyPatch) -> Any:
    """The module with all calls into llama.cpp."""
    if importlib.util.find_spec("llama_cpp") is None:
        pytest.skip(MISSING)
    native: Any = importlib.import_module("engine_app.backends.llamacpp.native")
    # Gives one compute thread. More would make the tests many times slower on a busy machine.
    monkeypatch.setattr(psutil, "cpu_count", lambda logical=True: 1)
    if not ON_GPU:
        monkeypatch.setattr(native, "cuda_device", lambda: None)
    return native


@pytest.fixture(scope="session")
def tiny_file(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return write_gguf(tmp_path_factory.mktemp("gguf") / "tiny.gguf")


@pytest.fixture
def tiny_model(library: Any, tiny_file: Path) -> ModelRef:
    return ModelRef(alias="tiny", backend="llamacpp", path=tiny_file, revision="0")


@pytest.fixture
def make_model(library: Any, tmp_path: Path) -> Callable[..., ModelRef]:
    def make(**changes: Any) -> ModelRef:
        return ModelRef("tiny", "llamacpp", write_gguf(tmp_path / "model.gguf", **changes), "0")

    return make
