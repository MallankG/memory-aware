"""Run on a Mac: ENGINE_TEST_MLX_DEVICE=gpu uv run pytest tests/backends/mlx"""

from typing import Any

import pytest

from engine_app.contracts.backend import RowSpec
from engine_app.contracts.memory import UNIFIED
from engine_app.contracts.requests import ModelRef

pytestmark = pytest.mark.metal


def test_metal_memory_and_wired_limit(tiny_model: ModelRef) -> None:
    import mlx.core as mx

    from engine_app.backends.mlx.plugin import PLUGIN, probe

    assert probe().ok and probe().reason == ""
    recommended = int(mx.device_info()["max_recommended_working_set_size"])
    original = mx.set_wired_limit(0)
    backend: Any = PLUGIN.create()
    backend.load(tiny_model, {})
    assert backend.device_pools() == ()
    for group in (1, 2):
        backend.create_group(group)
        backend.add_row(group, RowSpec(f"r{group}", tuple(range(200)), 20))
        backend.step(group, 256)
    backend.destroy_group(1)
    assert mx.set_wired_limit(recommended) == recommended
    memory = backend.measure()
    assert 0 < memory.live_cache[UNIFIED] < memory.active[UNIFIED] <= memory.peak[UNIFIED]
    backend.close()
    assert mx.set_wired_limit(original) == 0
