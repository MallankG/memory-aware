import pytest

from engine_app.config.budget import BudgetSetting, allowed_mib, budget_bytes, check_budget
from engine_app.config.errors import SettingsError
from engine_app.contracts.memory import MIB, PoolCapacity, PoolKind

GIB = 1024


def pool(name: str, kind: PoolKind, total_mib: int, used_mib: int = 0) -> PoolCapacity:
    return PoolCapacity(name, kind, total_mib * MIB, used_mib * MIB)


MAC = [pool("unified", "unified", 16 * GIB)]
GPU = [pool("gpu0", "device", 12 * GIB, 1 * GIB), pool("host", "host", 32 * GIB)]


def mib(setting: BudgetSetting, pools: list[PoolCapacity]) -> dict[str, int]:
    found = budget_bytes(check_budget(setting, pools), pools)
    return {name: size // MIB for name, size in found.items()}


def test_mem_06_automatic_budget_follows_the_table() -> None:
    assert mib("auto", MAC) == {"unified": 8192}
    assert mib("auto", GPU) == {"gpu0": 8806, "host": 8192}  # 80% of 12,288 less 1,024.
    assert mib("auto", [pool("host", "host", 16 * GIB)]) == {"host": 8192}


def test_mem_06_cells_have_no_budget_of_their_own() -> None:
    cells = pool("cells", "cells", 2 * GIB)
    assert mib("auto", [*MAC, cells]) == {"unified": 8192}
    with pytest.raises(SettingsError):
        check_budget({"cells": 2048}, [*MAC, cells])


@pytest.mark.parametrize("size", [1024, 12288])
def test_mem_06_both_ends_of_the_range_are_allowed(size: int) -> None:
    assert allowed_mib(MAC[0]) == (1024, 12288)
    assert mib(size, MAC) == {"unified": size}


@pytest.mark.parametrize("size", [-1, 0, 1023, 12289])
def test_mem_06_out_of_range_names_the_allowed_range(size: int) -> None:
    with pytest.raises(SettingsError, match=r"'unified'.*1,024 to 12,288 MiB"):
        check_budget(size, MAC)


def test_mem_06_each_pool_has_its_own_range() -> None:
    assert allowed_mib(GPU[0])[1] == 11673 and allowed_mib(GPU[1])[1] == 24576
    assert mib({"gpu0": 11673, "host": 24576}, GPU) == {"gpu0": 11673, "host": 24576}
    with pytest.raises(SettingsError, match=r"'gpu0'.*11,673"):
        check_budget({"gpu0": 11674}, GPU)
    with pytest.raises(SettingsError, match=r"'host'.*24,576"):
        check_budget({"host": 24577}, GPU)


def test_mem_06_one_number_beside_a_gpu_is_the_gpu_budget() -> None:
    assert check_budget(4096, GPU) == {"gpu0": 4096}
    assert mib(4096, GPU) == {"gpu0": 4096, "host": 8192}
    with pytest.raises(SettingsError, match="gpu0, gpu1"):
        check_budget(4096, [GPU[0], pool("gpu1", "device", 12 * GIB)])


def test_mem_06_unknown_pool_lists_the_known_ones() -> None:
    with pytest.raises(SettingsError, match=r"'gpu'.*gpu0, host"):
        check_budget({"gpu": 4096}, GPU)


def test_mem_06_a_busy_gpu_is_not_given_memory_it_lacks() -> None:
    busy = [pool("gpu0", "device", 8 * GIB, 7 * GIB)]
    with pytest.raises(SettingsError, match=r"automatic value.*-615 MiB.*1,024 to 7,782"):
        check_budget("auto", busy)
    with pytest.raises(SettingsError, match="too small"):
        check_budget("auto", [pool("unified", "unified", 1 * GIB)])
