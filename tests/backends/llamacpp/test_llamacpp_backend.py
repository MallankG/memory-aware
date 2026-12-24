"""What the shared suite does not cover: the cell supply, failures, sizes and mixing of rows."""

import random
import threading
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

import pytest

from engine_app.contracts.backend import RowSpec
from engine_app.contracts.errors import (
    AllocationFailed,
    BackendError,
    CapacityExceeded,
    DeviceLost,
)
from engine_app.contracts.memory import MIB, UNIFIED
from engine_app.contracts.requests import ModelRef, Sampling
from engine_app.memory.model import safety_margin

CELLS = 1024


@pytest.fixture
def loading(library: Any, monkeypatch: pytest.MonkeyPatch) -> Any:
    from engine_app.backends.llamacpp import loading

    monkeypatch.setattr(loading, "MOST_CELLS", CELLS)
    return loading


@pytest.fixture
def backend(loading: Any, tiny_model: ModelRef) -> Iterator[Any]:
    from engine_app.backends.llamacpp.backend import LlamaCppBackend

    backend = LlamaCppBackend()
    backend.load(tiny_model, {})
    yield backend
    backend.close()


def row(name: str, prompt: int, output: int, seed: int = 0) -> RowSpec:
    source = random.Random(f"{name} {seed}")
    return RowSpec(name, tuple(source.randrange(256) for _ in range(prompt)), output)


def play(backend: Any, group: int, chunk: int = 256) -> dict[str, list[int]]:
    replies: dict[str, list[int]] = {}
    while rows := backend.step(group, chunk).rows:
        for progress in rows:
            replies.setdefault(progress.request_id, []).extend(progress.tokens)
    return replies


def held(backend: Any) -> int:
    """Cells in use, as llama.cpp counts them."""
    context = backend._loaded.context
    return sum(context.held(sequence) for sequence in range(128))


def test_the_supply_is_the_sum_of_positions(backend: Any) -> None:
    info_cells = backend._loaded.cells_pool.total // backend._loaded.geometry.bytes_per_token
    assert info_cells == CELLS
    backend.create_group(1)
    backend.create_group(2)
    backend.add_row(1, row("a", 500, 12))
    backend.add_row(2, row("b", 400, 112))
    with pytest.raises(CapacityExceeded, match="free cells"):
        backend.add_row(2, row("c", 1, 1))
    # The refused row left nothing behind, and the full cache still works.
    assert len(play(backend, 2)["b"]) == 112
    backend.add_row(2, row("c", 500, 12))
    assert len(play(backend, 1)["a"]) == 12
    assert len(play(backend, 2)["c"]) == 12
    assert held(backend) == 0


def test_scattered_free_cells_serve_a_long_row(backend: Any) -> None:
    alone = row("long", 500, 12)
    backend.create_group(1)
    backend.add_row(1, alone)
    expected = play(backend, 1)["long"]
    # Fill the whole cache in turns, then free every other row.
    for index in range(16):
        backend.add_row(1, row(f"r{index}", 60, 4))
    while backend.step(1, 7).rows[0].tokens == ():
        pass
    backend.remove_rows(1, [f"r{index}" for index in range(0, 16, 2)])
    backend.create_group(2)
    backend.add_row(2, alone)
    assert play(backend, 2)["long"] == expected


def test_live_cache_matches_the_library(backend: Any) -> None:
    backend.create_group(1)
    for index, (prompt, output) in enumerate([(300, 9), (20, 30), (1, 5)]):
        backend.add_row(1, row(f"r{index}", prompt, output))
    while True:
        cells = held(backend)
        live = backend.measure().live_cache["cells:unified"]
        assert live == cells * backend._loaded.geometry.bytes_per_token
        if not backend.step(1, 50).rows:
            break
    assert cells == 0


def test_a_step_larger_than_one_batch_gives_the_same_replies(
    loading: Any, backend: Any, monkeypatch: pytest.MonkeyPatch, tiny_model: ModelRef
) -> None:
    monkeypatch.setattr(loading, "MOST_CELLS", 8192)
    backend.close()
    backend.load(tiny_model, {})
    rows = [row(f"r{index}", 300 + index, 6) for index in range(16)]
    separate: dict[str, list[int]] = {}
    for each in rows:
        backend.create_group(1)
        backend.add_row(1, each)
        separate |= play(backend, 1)
        backend.destroy_group(1)
    backend.create_group(2)
    for each in rows:
        backend.add_row(2, each)
    assert play(backend, 2) == separate


@pytest.mark.parametrize("chunk", [50, 256])
def test_grouped_and_separate_replies_are_equal(backend: Any, chunk: int) -> None:
    """Fixed prompts, joining one step after another. ADR 0016 has the differences in scores."""
    rows = [row(f"r{index}", length, 24) for index, length in enumerate([3, 40, 7, 200, 120, 64])]
    separate: dict[str, list[int]] = {}
    for each in rows:
        backend.create_group(1)
        backend.add_row(1, each)
        separate |= play(backend, 1, chunk)
        backend.destroy_group(1)
    assert len({tuple(reply) for reply in separate.values()}) == len(rows)
    backend.create_group(2)
    grouped: dict[str, list[int]] = {}
    for each in rows:
        backend.add_row(2, each)
        for progress in backend.step(2, chunk).rows:
            grouped.setdefault(progress.request_id, []).extend(progress.tokens)
    for name, reply in play(backend, 2, chunk).items():
        grouped[name].extend(reply)
    assert grouped == separate


@pytest.mark.parametrize(
    "bad",
    [
        RowSpec("bad", (0, 259), 4),
        RowSpec("bad", (-1,), 4),
        RowSpec("bad", (), 4),
        RowSpec("bad", (1,), 0),
        RowSpec("bad", (1,) * CELLS, 1),
        RowSpec("a", (1,), 4),
    ],
)
def test_input_that_would_end_the_process_is_refused(backend: Any, bad: RowSpec) -> None:
    backend.create_group(1)
    backend.add_row(1, row("a", 5, 3))
    with pytest.raises(CapacityExceeded):
        backend.add_row(1, bad)
    assert len(play(backend, 1)["a"]) == 3


def test_a_failed_group_does_not_harm_others(
    backend: Any, library: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend.create_group(1)
    backend.add_row(1, row("a", 300, 8))
    expected = play(backend, 1)["a"]
    backend.add_row(1, row("a", 300, 8))
    backend.step(1, 100)
    backend.create_group(2)
    backend.add_row(2, row("b", 200, 8))
    backend.step(2, 100)
    with monkeypatch.context() as patch:
        patch.setattr(library.lib, "llama_process", lambda *_: -2)
        with pytest.raises(AllocationFailed):
            backend.step(2, 100)
    with pytest.raises(BackendError, match="destroyed"):
        backend.step(2, 100)
    assert held(backend) == 100
    backend.destroy_group(2)
    assert play(backend, 1, 100)["a"] == expected


def test_a_lost_device_stops_everything_but_close(
    backend: Any, library: Any, monkeypatch: pytest.MonkeyPatch, tiny_model: ModelRef
) -> None:
    backend.create_group(1)
    backend.add_row(1, row("a", 30, 8))
    with monkeypatch.context() as patch:
        patch.setattr(library.lib, "llama_process", lambda *_: -3)
        with pytest.raises(DeviceLost):
            backend.step(1, 100)
    for call in (backend.measure, lambda: backend.create_group(2), lambda: backend.step(1, 1)):
        with pytest.raises(DeviceLost):
            call()
    backend.close()
    backend.load(tiny_model, {})
    backend.create_group(1)


@pytest.mark.parametrize(
    ("status", "error"),
    [(1, AllocationFailed), (-2, AllocationFailed), (-3, DeviceLost), (-1, BackendError)],
)
def test_each_status_has_an_error(library: Any, status: int, error: type[Exception]) -> None:
    library.check(0)
    with pytest.raises(error) as caught:
        library.check(status)
    assert type(caught.value) is error


def test_sampling_follows_the_settings(backend: Any) -> None:
    def replies(sampling: Sampling) -> set[tuple[int, ...]]:
        found = set()
        for _ in range(4):
            backend.create_group(1)
            spec = row("a", 20, 12)
            backend.add_row(1, RowSpec("a", spec.prompt, 12, sampling))
            found.add(tuple(play(backend, 1)["a"]))
            backend.destroy_group(1)
        return found

    greedy = replies(Sampling(0.0, 1.0))
    assert len(greedy) == 1
    assert replies(Sampling(1.0, 0.0)) == greedy
    assert len(replies(Sampling(1.0, 1.0))) == 4


def test_another_thread_is_refused(backend: Any) -> None:
    errors: list[BaseException] = []

    def use() -> None:
        try:
            backend.create_group(1)
        except BackendError as error:
            errors.append(error)

    thread = threading.Thread(target=use)
    thread.start()
    thread.join()
    assert len(errors) == 1


# Loading


def test_cells_leave_room_for_the_engine(loading: Any) -> None:
    for budget in (1024 * MIB, 3841 * MIB + 7, 8192 * MIB):
        assert loading.headroom(budget) == safety_margin(budget) + 256 * MIB
    # 8192 - 820 - 256 - 6092 = 1024 MiB for the cache, which the most cells fill exactly.
    assert loading.choose_cells(8192 * MIB, 6092 * MIB, MIB) == 1024
    assert loading.choose_cells(8192 * MIB, 6093 * MIB, MIB) == 768
    assert loading.choose_cells(8192 * MIB, 9000 * MIB, MIB) == 0


def test_the_budget_limits_the_cells(
    loading: Any, monkeypatch: pytest.MonkeyPatch, tiny_model: ModelRef
) -> None:
    from engine_app.backends.llamacpp.backend import LlamaCppBackend

    monkeypatch.setattr(loading, "MOST_CELLS", 65_536)
    backend = LlamaCppBackend()
    # The working buffers of the largest cache alone would not fit here.
    budget = 1180 * MIB
    info = backend.load(tiny_model, {UNIFIED: budget})
    assert info.cells_pool is not None
    cells = info.cells_pool.total // info.geometry.bytes_per_token
    assert 1024 <= cells < 65_536 and cells % 256 == 0
    in_use = backend.measure().active[UNIFIED] + loading.PROCESS_ALLOWANCE
    assert in_use + loading.headroom(budget) <= budget
    backend.close()


def test_a_budget_without_room_is_refused(loading: Any, tiny_model: ModelRef) -> None:
    from engine_app.backends.llamacpp.backend import LlamaCppBackend

    for budget in (1, 700 * MIB):
        with pytest.raises(AllocationFailed):
            LlamaCppBackend().load(tiny_model, {UNIFIED: budget})


def test_a_wrong_description_of_the_cache_is_refused(
    loading: Any, monkeypatch: pytest.MonkeyPatch, tiny_model: ModelRef
) -> None:
    from engine_app.backends.llamacpp.backend import LlamaCppBackend

    monkeypatch.setattr(loading, "bytes_per_token", lambda model: 128)
    with pytest.raises(BackendError, match="cache uses"):
        LlamaCppBackend().load(tiny_model, {})


def test_a_broken_file_is_refused_without_its_folder(loading: Any, tmp_path: Path) -> None:
    from engine_app.backends.llamacpp.backend import LlamaCppBackend

    file = tmp_path / "broken.gguf"
    file.write_bytes(b"not a model")
    with pytest.raises(BackendError) as caught:
        LlamaCppBackend().load(ModelRef("x", "llamacpp", file, "0"), {})
    assert str(tmp_path) not in str(caught.value)


@pytest.mark.parametrize(
    ("names", "chosen"),
    [
        (["a.gguf", "notes.txt"], "a.gguf"),
        (["a-00001-of-00002.gguf", "a-00002-of-00002.gguf"], "a-00001-of-00002.gguf"),
        (["a.gguf", "b.gguf"], None),
        ([], None),
    ],
)
def test_the_model_file_in_a_folder(
    loading: Any, tmp_path: Path, names: Sequence[str], chosen: str | None
) -> None:
    for name in names:
        (tmp_path / name).write_bytes(b"12345")
    if chosen is None:
        with pytest.raises(BackendError, match="one GGUF"):
            loading.model_file(tmp_path)
    else:
        file = loading.model_file(tmp_path)
        assert file.name == chosen
        assert loading.weight_bytes(file) == 5 * sum(name.endswith("gguf") for name in names)


def test_buffers_of_a_separate_gpu_are_split(library: Any, loading: Any) -> None:
    """Message lines as a CUDA build prints them. Not seen on real hardware."""
    lines = [
        "load_tensors:        CUDA0 model buffer size =  4168.09 MiB",
        "load_tensors:   CPU_Mapped model buffer size =   292.36 MiB",
        "llama_kv_cache:      CUDA0 KV buffer size =  3584.00 MiB",
        "sched_reserve:  CUDA_Host compute buffer size =    16.01 MiB",
        "llama_context:  CUDA_Host  output buffer size =    74.25 MiB",
    ]
    buffers = library.buffer_bytes(lines)
    inside, outside = loading.split(buffers, library.Device("CUDA0", None, 1))
    assert inside == pytest.approx(7752.09 * MIB, abs=5)
    assert outside == pytest.approx(382.62 * MIB, abs=5)


@pytest.mark.cuda
def test_the_gpu_is_used_and_measured(library: Any, make_model: Callable[..., ModelRef]) -> None:
    from engine_app.backends.llamacpp.backend import LlamaCppBackend

    backend = LlamaCppBackend()
    (pool,) = backend.device_pools()
    assert pool.id == "gpu:0" and pool.kind == "device" and pool.total > 0
    info = backend.load(make_model(), {"gpu:0": pool.total - pool.used_by_others})
    assert info.cells_pool is not None and info.cells_pool.id == "cells:gpu:0"
    assert backend.measure().active["gpu:0"] >= info.cells_pool.total
    backend.create_group(1)
    backend.add_row(1, row("a", 30, 8))
    assert len(play(backend, 1)["a"]) == 8
    backend.close()
