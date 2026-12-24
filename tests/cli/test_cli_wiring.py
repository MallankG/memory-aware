"""How several models are prepared. The whole command is tested in tests/e2e."""

import pytest

from engine_app.cli.wiring import minimum_memory
from engine_app.contracts.memory import MIB, PoolCapacity
from engine_app.memory import safety_margin

UNIFIED = PoolCapacity("unified", "unified", 32_768 * MIB)
HOST = PoolCapacity("host", "host", 32_768 * MIB)
GPU = PoolCapacity("gpu0", "device", 16_384 * MIB)


@pytest.mark.parametrize("weights_mib", [0, 1, 1_000, 4_400, 20_000])
def test_mem_07_the_least_share_holds_weights_margin_and_a_step(weights_mib: int) -> None:
    share = minimum_memory(weights_mib * MIB, [UNIFIED])["unified"]
    assert share >= 1_024 * MIB
    assert share >= weights_mib * MIB + safety_margin(share) + 256 * MIB
    assert share < weights_mib * MIB * 10 // 9 + 1_100 * MIB, "not much more than needed"


def test_weights_count_on_the_gpu_if_there_is_one() -> None:
    share = minimum_memory(8_000 * MIB, [HOST, GPU])
    assert share["host"] == 1_024 * MIB and share["gpu0"] > 8_000 * MIB
