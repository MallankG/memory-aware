"""The shared suite on the tiny model, and on a real one when ENGINE_TEST_MLX_MODEL is set."""

import os
from pathlib import Path

import pytest
from conformance.backend import BackendConformance, BackendHarness

from engine_app.backends.mlx.plugin import PLUGIN
from engine_app.contracts.requests import ModelRef

REAL_MODEL = os.environ.get("ENGINE_TEST_MLX_MODEL")


class TestTinyModel(BackendConformance):
    @pytest.fixture
    def harness(self, tiny_model: ModelRef) -> BackendHarness:
        return BackendHarness(PLUGIN.create, tiny_model)


@pytest.mark.skipif(not REAL_MODEL, reason="set ENGINE_TEST_MLX_MODEL to a model folder")
class TestRealModel(BackendConformance):
    @pytest.fixture
    def harness(self) -> BackendHarness:
        pytest.importorskip("mlx_lm")
        model = ModelRef("real", "mlx", Path(REAL_MODEL or ""), "local")
        return BackendHarness(PLUGIN.create, model)
