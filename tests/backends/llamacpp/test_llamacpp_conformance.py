"""The shared suite on the tiny model, and on a real one if ENGINE_TEST_LLAMACPP_MODEL is set."""

import os
from pathlib import Path
from typing import Any

import pytest
from conformance.backend import BackendConformance, BackendHarness

from engine_app.backends.llamacpp.plugin import PLUGIN
from engine_app.contracts.requests import ModelRef

REAL_MODEL = os.environ.get("ENGINE_TEST_LLAMACPP_MODEL")


class TestTinyModel(BackendConformance):
    @pytest.fixture
    def harness(self, tiny_model: ModelRef) -> BackendHarness:
        return BackendHarness(PLUGIN.create, tiny_model)


@pytest.mark.skipif(not REAL_MODEL, reason="set ENGINE_TEST_LLAMACPP_MODEL to a GGUF file")
class TestRealModel(BackendConformance):
    @pytest.fixture
    def harness(self, library: Any) -> BackendHarness:
        model = ModelRef("real", "llamacpp", Path(REAL_MODEL or ""), "local")
        return BackendHarness(PLUGIN.create, model)
