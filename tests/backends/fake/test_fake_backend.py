import threading
from dataclasses import replace

import pytest
from conformance.backend import BackendConformance, BackendHarness

from engine_app.backends.fake.backend import FAKE_MODEL, FakeBackend, FakeConfig
from engine_app.backends.fake.memory_model import FakeMemoryModel
from engine_app.contracts.backend import RowSpec
from engine_app.contracts.errors import AllocationFailed, BackendError, DeviceLost
from engine_app.contracts.memory import (
    KIB,
    MIB,
    UNIFIED,
    CacheGeometry,
    GroupShape,
    PoolFacts,
    RowShape,
)


class TestDense(BackendConformance):
    @pytest.fixture
    def harness(self) -> BackendHarness:
        return BackendHarness(FakeBackend, FAKE_MODEL)


class TestCells(BackendConformance):
    @pytest.fixture
    def harness(self) -> BackendHarness:
        config = FakeConfig(layout="cells", pool="gpu:0")
        return BackendHarness(lambda: FakeBackend(config), FAKE_MODEL)


def loaded(config: FakeConfig | None = None) -> FakeBackend:
    backend = FakeBackend(config)
    backend.load(FAKE_MODEL, {})
    backend.create_group(1)
    return backend


def test_scripted_failure_and_recovery() -> None:
    backend = loaded()
    backend.add_row(1, RowSpec("a", (1, 2), 5))
    backend.faults.fail_on_step[2] = DeviceLost("gone")
    backend.step(1, 256)
    with pytest.raises(DeviceLost):
        backend.step(1, 256)


def test_spike_appears_once_in_the_peak() -> None:
    backend = loaded()
    backend.add_row(1, RowSpec("a", (1, 2), 5))
    backend.faults.spike_on_step[1] = 500 * MIB
    backend.step(1, 256)
    memory = backend.measure()
    assert memory.peak[UNIFIED] == memory.active[UNIFIED] + 500 * MIB
    assert backend.measure().peak == memory.active


def test_hard_limit_raises_allocation_failed() -> None:
    backend = loaded()
    backend.faults.hard_limit = 1024 * MIB
    backend.add_row(1, RowSpec("a", (1,), 5))
    with pytest.raises(AllocationFailed):
        backend.step(1, 256)


def test_a_model_over_budget_does_not_load() -> None:
    with pytest.raises(AllocationFailed):
        FakeBackend().load(FAKE_MODEL, {UNIFIED: 1000 * MIB})


def test_use_from_another_thread_is_caught() -> None:
    backend = loaded()
    errors: list[Exception] = []

    def use() -> None:
        try:
            backend.step(1, 256)
        except BackendError as error:
            errors.append(error)

    thread = threading.Thread(target=use)
    thread.start()
    thread.join()
    assert len(errors) == 1


def test_fake_memory_model_matches_the_prd_example() -> None:
    dense = CacheGeometry("dense", 28 * KIB, 256, UNIFIED)
    model = FakeMemoryModel(dense, transient_bytes=384 * MIB)
    review, question = RowShape(8192, 256), RowShape(512, 256)
    mixed = GroupShape((review, question, question, question))
    questions = GroupShape((question,) * 3)
    assert model.reserved(mixed)[UNIFIED] == 924 * MIB
    assert model.reserved(GroupShape((review,)))[UNIFIED] == 231 * MIB
    assert model.reserved(questions)[UNIFIED] == 63 * MIB
    assert round(float(model.padding_share(mixed)), 3) == 0.682
    facts = {UNIFIED: PoolFacts(3072 * MIB, 1792 * MIB, 1792 * MIB)}
    temporary = {UNIFIED: 384 * MIB}
    for cache, expected in ((924, 3484), (294, 2854)):
        peak = model.projected_peak(facts, {UNIFIED: cache * MIB}, temporary)
        assert peak[UNIFIED] == expected * MIB
    assert FakeMemoryModel(replace(dense, layout="cells")).padding_share(mixed) == 0
