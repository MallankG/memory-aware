import json
import random
import socket
import threading
from collections.abc import Callable, Iterator, Sequence
from dataclasses import replace
from typing import Any

import pytest

from engine_app.backends.fake.memory_model import FakeMemoryModel
from engine_app.contracts.backend import ModelBackend, RowSpec
from engine_app.contracts.enums import FinishReason
from engine_app.contracts.errors import (
    AllocationFailed,
    BackendError,
    CapacityExceeded,
    DeviceLost,
)
from engine_app.contracts.memory import UNIFIED, CacheGeometry, GroupShape, RowShape
from engine_app.contracts.requests import ModelRef, Sampling

pytest.importorskip("mlx_lm", reason="MLX-LM is not installed")

type MakeModel = Callable[..., ModelRef]
TINY_CACHE = CacheGeometry("dense", 2 * 2 * 2 * 16 * 4, 256, UNIFIED)
"""2 x layers x KV heads x head width x float32."""


def new_backend() -> Any:
    from engine_app.backends.mlx.plugin import PLUGIN

    return PLUGIN.create()


@pytest.fixture
def backend(tiny_model: ModelRef) -> Iterator[Any]:
    backend = new_backend()
    backend.load(tiny_model, {})
    yield backend
    backend.close()


def prompt(length: int, seed: int = 0) -> tuple[int, ...]:
    chooser = random.Random(seed)
    return tuple(chooser.randrange(256) for _ in range(length))


def finish(backend: ModelBackend, group: int, chunk: int = 256) -> dict[str, list[int]]:
    tokens: dict[str, list[int]] = {}
    while rows := backend.step(group, chunk).rows:
        for row in rows:
            tokens.setdefault(row.request_id, []).extend(row.tokens)
    return tokens


def alone(backend: ModelBackend, row: RowSpec) -> list[int]:
    backend.create_group(900)
    backend.add_row(900, row)
    tokens = finish(backend, 900)[row.request_id]
    backend.destroy_group(900)
    return tokens


# Loading


@pytest.mark.parametrize(("dtype", "size"), [("float32", 4), ("float16", 2)])
def test_geometry_is_measured_from_the_model(make_model: MakeModel, dtype: str, size: int) -> None:
    backend = new_backend()
    info = backend.load(make_model(dtype), {})
    assert info.geometry == replace(TINY_CACHE, bytes_per_token=2 * 2 * 2 * 16 * size)
    assert info.context_tokens == 4096
    backend.close()


@pytest.mark.parametrize("name", ["RotatingKVCache", "QuantizedKVCache", "ArraysCache"])
def test_unsupported_caches_are_refused(
    tiny_model: ModelRef, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    from mlx_lm.models import cache, qwen2

    library: Any = cache
    arguments = {"RotatingKVCache": (64,), "ArraysCache": (2,)}.get(name, ())

    def make_cache(model: Any) -> list[Any]:
        return [library.KVCache(), getattr(library, name)(*arguments)]

    monkeypatch.setattr(qwen2.Model, "make_cache", make_cache, raising=False)
    with pytest.raises(BackendError, match=name):
        new_backend().load(tiny_model, {})


def test_a_cache_that_does_not_match_the_config_is_refused(tiny_model: ModelRef) -> None:
    from mlx_lm import utils

    from engine_app.backends.mlx.loading import measure_geometry

    library: Any = utils
    model, config = library.load_model(tiny_model.path)
    with pytest.raises(BackendError, match="512 bytes per token"):
        measure_geometry(model, {**config, "num_key_value_heads": 4}, UNIFIED)


def test_loading_uses_no_network_and_runs_no_model_code(
    make_model: MakeModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = make_model()
    marker = model.path / "ran"
    code = f"open({str(marker)!r}, 'w').close()\n"
    (model.path / "custom.py").write_text(code)
    settings_file = model.path / "tokenizer_config.json"
    settings = json.loads(settings_file.read_text())
    settings["auto_map"] = {"AutoTokenizer": [None, "custom.Custom"]}
    settings_file.write_text(json.dumps(settings))

    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("tried to use the network")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    backend = new_backend()
    backend.load(model, {})
    backend.close()

    config_file = model.path / "config.json"
    config = json.loads(config_file.read_text())
    config_file.write_text(json.dumps({**config, "model_file": "custom.py"}))
    with pytest.raises(BackendError):
        backend.load(model, {})
    with pytest.raises(BackendError, match="does not exist"):
        backend.load(replace(model, path=model.path / "missing"), {})
    assert not marker.exists()


def test_a_damaged_file_is_not_a_lost_device(make_model: MakeModel) -> None:
    model = make_model()
    (model.path / "model.safetensors").write_bytes(b"damaged")
    with pytest.raises(BackendError) as caught:
        new_backend().load(model, {})
    assert not isinstance(caught.value, DeviceLost)


def test_a_model_over_budget_does_not_load(tiny_model: ModelRef) -> None:
    with pytest.raises(AllocationFailed):
        new_backend().load(tiny_model, {UNIFIED: 1000})


def test_close_returns_all_memory(tiny_model: ModelRef) -> None:
    import mlx.core as mx

    before = mx.get_active_memory()
    backend = new_backend()
    backend.load(tiny_model, {})
    backend.create_group(1)
    backend.add_row(1, RowSpec("a", prompt(300), 20))
    backend.step(1, 256)
    assert mx.get_active_memory() > before
    backend.close()
    assert mx.get_active_memory() <= before


def test_use_from_another_thread_is_caught(backend: Any) -> None:
    errors: list[Exception] = []

    def use() -> None:
        try:
            backend.create_group(1)
        except BackendError as error:
            errors.append(error)

    thread = threading.Thread(target=use)
    thread.start()
    thread.join()
    assert len(errors) == 1


# Stepping


def test_removing_the_middle_of_three_rows_leaves_the_others_unchanged(backend: Any) -> None:
    rows = [RowSpec(name, prompt(n, n), 30) for name, n in (("a", 70), ("b", 400), ("c", 201))]
    expected = {row.request_id: alone(backend, row) for row in rows}
    backend.create_group(1)
    for row in rows:
        backend.add_row(1, row)
    produced: dict[str, list[int]] = {"a": [], "b": [], "c": []}
    while len(produced["b"]) < 5:
        for progress in backend.step(1, 256).rows:
            produced[progress.request_id] += progress.tokens
    backend.remove_rows(1, ["b"])
    rest = finish(backend, 1)
    assert rest.keys() == {"a", "c"}
    for name in "ac":
        assert produced[name] + rest[name] == expected[name]


def test_chunk_size_applies_from_the_next_step(backend: Any) -> None:
    backend.create_group(1)
    backend.add_row(1, RowSpec("a", prompt(3500), 2))
    used = []
    for chunk in (256, 64, 1, 3000):
        (row,) = backend.step(1, chunk).rows
        used.append(row.prompt_consumed)
    assert used == [256, 64, 1, 3000]


def test_end_token_on_the_last_allowed_token_counts_as_stop(backend: Any) -> None:
    row = RowSpec("a", prompt(20), 4)
    tokens = alone(backend, row)
    length = tokens.index(tokens[3]) + 1
    backend.create_group(1)
    limited = replace(row, max_output_tokens=length, end_token_ids=frozenset({tokens[3]}))
    backend.add_row(1, limited)
    last = None
    while rows := backend.step(1, 256).rows:
        last = rows[0].finish
    assert last is FinishReason.STOP


def test_sampling_is_per_row(backend: Any) -> None:
    greedy = RowSpec("greedy", prompt(50), 40)
    expected = alone(backend, greedy)
    settings = {
        "greedy": Sampling(),
        "zero_top_p": Sampling(1.0, 0.0),
        "tiny_top_p": Sampling(1.0, 1e-6),
        "tiny_temperature": Sampling(1e-9, 1.0),
        "random": Sampling(1.5, 0.95),
    }
    backend.create_group(1)
    for name, sampling in settings.items():
        backend.add_row(1, replace(greedy, request_id=name, sampling=sampling))
    tokens = finish(backend, 1)
    assert tokens.pop("random") != expected
    for name, produced in tokens.items():
        assert produced == expected, name


@pytest.mark.parametrize(
    "row",
    [
        RowSpec("a", (), 1),
        RowSpec("a", (1,), 0),
        RowSpec("a", prompt(4000), 97),
        RowSpec("a", (1, 259), 1),
        RowSpec("a", (-1,), 1),
    ],
)
def test_impossible_rows_are_refused(backend: Any, row: RowSpec) -> None:
    backend.create_group(1)
    with pytest.raises(CapacityExceeded):
        backend.add_row(1, row)
    assert backend.step(1, 256).rows == ()


# Memory


def reservation(rows: Sequence[RowSpec]) -> int:
    shapes = tuple(RowShape(len(row.prompt), row.max_output_tokens) for row in rows)
    return FakeMemoryModel(TINY_CACHE).reserved(GroupShape(shapes)).get(UNIFIED, 0)


@pytest.mark.parametrize("seed", range(4))
def test_live_cache_never_exceeds_the_reservation(backend: Any, seed: int) -> None:
    """Joins, removals and changing chunks in any order. Each reply must also be correct."""
    chooser = random.Random(seed)
    backend.create_group(1)
    active: dict[str, RowSpec] = {}
    everything: dict[str, RowSpec] = {}
    produced: dict[str, list[int]] = {}
    completed = []

    def check() -> None:
        live = backend.measure().live_cache[UNIFIED]
        assert live <= reservation(list(active.values()))

    for number in range(120):
        if len(active) < 5 and number < 90 and chooser.random() < 0.3:
            name = f"r{number}"
            # Totals just under a block boundary leave no room for waste.
            total = 256 * chooser.randint(1, 3) - chooser.randint(0, 3)
            output = chooser.randint(1, 60)
            row = RowSpec(name, prompt(total - output, number), output)
            backend.add_row(1, row)
            active[name] = everything[name] = row
            produced[name] = []
            check()
        if active and chooser.random() < 0.05:
            name = chooser.choice(list(active))
            backend.remove_rows(1, [name])
            del active[name]
            check()
        for progress in backend.step(1, chooser.choice([256, 100, 64, 17])).rows:
            produced[progress.request_id] += progress.tokens
            if progress.finish is not None:
                del active[progress.request_id]
                completed.append(progress.request_id)
        check()
    assert len(completed) > 5
    for name in completed:
        assert produced[name] == alone(backend, everything[name])


def test_removed_rows_really_free_their_memory(backend: Any) -> None:
    backend.create_group(1)
    for name in "abc":
        backend.add_row(1, RowSpec(name, prompt(700), 60))
    for _ in range(6):
        backend.step(1, 256)
    before = backend.measure()
    backend.remove_rows(1, ["b"])
    after = backend.measure()
    freed = before.live_cache[UNIFIED] - after.live_cache[UNIFIED]
    assert freed == 768 * TINY_CACHE.bytes_per_token
    assert before.active[UNIFIED] - after.active[UNIFIED] >= freed


def test_peak_restarts_at_every_measurement(backend: Any) -> None:
    backend.create_group(1)
    backend.add_row(1, RowSpec("a", prompt(500), 60))
    backend.step(1, 256)
    busy = backend.measure()
    assert busy.peak[UNIFIED] > busy.active[UNIFIED]
    assert backend.measure().peak == busy.active


# Failures


def break_next_step(backend: Any, group: int, message: str) -> None:
    def fail() -> None:
        raise RuntimeError(message)

    backend._groups[group].generator.next = fail


def test_a_memory_error_loses_only_its_group(backend: Any) -> None:
    other = RowSpec("other", prompt(40), 5)
    expected = alone(backend, other)
    idle = backend.measure().active[UNIFIED]
    backend.create_group(1)
    backend.add_row(1, RowSpec("a", prompt(600), 5))
    backend.step(1, 256)
    assert backend.measure().active[UNIFIED] > idle
    break_next_step(backend, 1, "[metal::malloc] Attempting to allocate 99 bytes")
    with pytest.raises(AllocationFailed) as caught:
        backend.step(1, 256)
    # Even while the engine still holds the exception.
    assert caught.value is not None and backend.measure().active[UNIFIED] <= idle
    with pytest.raises(BackendError):
        backend.step(1, 256)
    backend.destroy_group(1)
    backend.create_group(2)
    backend.add_row(2, other)
    assert finish(backend, 2)["other"] == expected


@pytest.mark.parametrize(
    ("message", "kind"),
    [
        ("[malloc_or_wait] Unable to allocate 8 bytes.", AllocationFailed),
        ("Command buffer execution failed: Insufficient Memory", AllocationFailed),
        ("kIOGPUCommandBufferCallbackErrorOutOfMemory", AllocationFailed),
        ("Command buffer execution failed: Caused GPU Hang Error", DeviceLost),
    ],
)
def test_library_errors_are_translated(message: str, kind: type[BackendError]) -> None:
    from engine_app.backends.mlx.device import guard

    def fail() -> None:
        raise RuntimeError(message)

    with pytest.raises(kind) as caught:
        guard(fail)
    assert caught.value.__context__ is None


# Wired limit


@pytest.mark.parametrize("order", [(1, 2, 3), (3, 2, 1), (2, 3, 1)])
def test_the_wired_limit_is_set_once_and_restored_once(
    tiny_model: ModelRef, monkeypatch: pytest.MonkeyPatch, order: tuple[int, ...]
) -> None:
    import mlx.core as mx

    original, recommended = 111, 999
    limit = original

    def set_limit(value: int) -> int:
        nonlocal limit
        previous, limit = limit, value
        return previous

    facts = {**mx.device_info(), "max_recommended_working_set_size": recommended}
    monkeypatch.setattr(mx, "device_info", lambda *args: facts)
    monkeypatch.setattr(mx, "set_wired_limit", set_limit)
    backend = new_backend()
    backend.load(tiny_model, {})
    for group in (1, 2, 3):
        backend.create_group(group)
        assert limit == recommended
    for group in order:
        backend.destroy_group(group)
        assert limit == recommended
    backend.create_group(4)
    backend.close()
    assert limit == original
