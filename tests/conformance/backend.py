"""Subclass BackendConformance in tests/backends/<name>/ and provide a `harness` fixture.

class TestMlx(BackendConformance):
    @pytest.fixture
    def harness(self) -> BackendHarness: ...
"""

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field

import pytest

from engine_app.backends.fake.memory_model import FakeMemoryModel
from engine_app.contracts.backend import ModelBackend, ModelInfo, RowSpec
from engine_app.contracts.enums import FinishReason
from engine_app.contracts.errors import CapacityExceeded, UnknownGroup, UnknownRow
from engine_app.contracts.memory import Bytes, GroupShape, RowShape
from engine_app.contracts.requests import ChatMessage, ModelRef


def _identical(alone: Sequence[int], grouped: Sequence[int]) -> bool:
    return list(alone) == list(grouped)


@dataclass(frozen=True)
class BackendHarness:
    create: Callable[[], ModelBackend]
    model: ModelRef
    budgets: Bytes = field(default_factory=dict)
    same_output: Callable[[Sequence[int], Sequence[int]], bool] = _identical
    """Relax only with a recorded explanation of the numerical difference."""


@dataclass
class Driver:
    """Runs groups to completion and checks each step's accounting."""

    backend: ModelBackend
    info: ModelInfo
    consumed: dict[str, int] = field(default_factory=dict)
    tokens: dict[str, list[int]] = field(default_factory=dict)
    finish: dict[str, FinishReason] = field(default_factory=dict)
    steps_left: int = 500
    """A broken backend must fail the suite, not hang it."""

    def add(self, group: int, name: str, length: int, output: int) -> RowSpec:
        # Different ordinary text per row, long enough for any requested length.
        text = f"{name} " * length
        prompt = tuple(self.backend.tokenizer().render([ChatMessage("user", text)])[:length])
        assert len(prompt) == length
        row = RowSpec(name, prompt, output)
        self.backend.add_row(group, row)
        self.consumed[name], self.tokens[name] = 0, []
        return row

    def step(self, group: int, chunk: int = 256) -> set[str]:
        self.steps_left -= 1
        assert self.steps_left >= 0, "rows did not finish"
        result = self.backend.step(group, chunk)
        for row in result.rows:
            assert row.request_id not in self.finish, "a finished row advanced"
            assert 0 <= row.prompt_consumed <= chunk
            assert row.prompt_consumed or row.tokens, "a listed row must have advanced"
            self.consumed[row.request_id] += row.prompt_consumed
            self.tokens[row.request_id] += row.tokens
            if row.finish is not None:
                self.finish[row.request_id] = row.finish
        return {row.request_id for row in result.rows}

    def run(self, group: int, names: Sequence[str], chunk: int = 256) -> None:
        while not all(name in self.finish for name in names):
            self.step(group, chunk)


class BackendConformance:
    @pytest.fixture
    def harness(self) -> BackendHarness:
        raise NotImplementedError

    @pytest.fixture
    def driver(self, harness: BackendHarness) -> Iterator[Driver]:
        backend = harness.create()
        info = backend.load(harness.model, harness.budgets)
        yield Driver(backend, info)
        backend.close()

    def _alone(self, driver: Driver, name: str, length: int, output: int) -> list[int]:
        """Output of one row in its own group, for comparison."""
        solo = Driver(driver.backend, driver.info)
        driver.backend.create_group(900)
        solo.add(900, name, length, output)
        solo.run(900, [name])
        driver.backend.destroy_group(900)
        return solo.tokens[name]

    def test_model_info_is_usable(self, driver: Driver) -> None:
        geometry = driver.info.geometry
        assert driver.info.context_tokens > 0
        assert geometry.bytes_per_token > 0 and geometry.block_tokens > 0
        assert (geometry.layout == "cells") == (driver.info.cells_pool is not None)
        if driver.info.cells_pool is not None:
            assert geometry.pool == driver.info.cells_pool.id
            assert driver.info.cells_pool.kind == "cells"
        capabilities = driver.backend.capabilities()
        assert capabilities.max_groups >= 1 and capabilities.max_rows_per_group >= 1

    def test_one_row_consumes_its_prompt_and_stops_at_the_limit(self, driver: Driver) -> None:
        driver.backend.create_group(1)
        driver.add(1, "a", 600, 5)
        driver.run(1, ["a"])
        assert driver.consumed["a"] == 600
        assert len(driver.tokens["a"]) == 5
        assert driver.finish["a"] is FinishReason.LENGTH

    def test_end_token_stops_a_row_and_is_reported(self, driver: Driver) -> None:
        produced = self._alone(driver, "a", 20, 6)
        end = produced[3]
        driver.backend.create_group(1)
        prompt = driver.backend.tokenizer().render([ChatMessage("user", "a " * 20)])[:20]
        row = RowSpec("a", tuple(prompt), 6, end_token_ids=frozenset({end}))
        driver.backend.add_row(1, row)
        driver.consumed["a"], driver.tokens["a"] = 0, []
        driver.run(1, ["a"])
        assert driver.finish["a"] is FinishReason.STOP
        assert driver.tokens["a"] == produced[: produced.index(end) + 1]

    def test_a_one_token_prompt_and_reply_work(self, driver: Driver) -> None:
        driver.backend.create_group(1)
        driver.add(1, "a", 1, 1)
        driver.run(1, ["a"])
        assert driver.consumed["a"] == 1 and len(driver.tokens["a"]) == 1

    def test_long_prompt_yields_between_chunks(self, driver: Driver) -> None:
        driver.backend.create_group(1)
        driver.add(1, "a", 1000, 1)
        steps = 0
        while driver.consumed["a"] < 1000:
            driver.step(1, 256)
            steps += 1
            assert steps < 100
        assert steps >= 4

    def test_chunk_size_can_change(self, driver: Driver) -> None:
        if not driver.backend.capabilities().dynamic_chunk:
            pytest.skip("not supported by this backend")
        expected = self._alone(driver, "a", 700, 4)
        driver.backend.create_group(1)
        driver.add(1, "a", 700, 4)
        driver.step(1, 256)
        driver.step(1, 64)
        assert driver.consumed["a"] <= 320
        driver.run(1, ["a"], chunk=128)
        assert driver.consumed["a"] == 700
        assert len(driver.tokens["a"]) == len(expected)

    def test_removing_the_middle_row_and_adding_another(
        self, harness: BackendHarness, driver: Driver
    ) -> None:
        self._need_rows(driver, 3)
        shapes = {"a": (40, 12), "b": (300, 12), "c": (90, 12), "d": (150, 8)}
        expected = {n: self._alone(driver, n, *s) for n, s in shapes.items()}
        driver.backend.create_group(1)
        for name in "abc":
            driver.add(1, name, *shapes[name])
        while len(driver.tokens["b"]) < 3:
            driver.step(1)
        driver.backend.remove_rows(1, ["b"])
        before = len(driver.tokens["b"])
        driver.add(1, "d", *shapes["d"])
        driver.run(1, ["a", "c", "d"])
        assert len(driver.tokens["b"]) == before
        for name in "acd":
            assert harness.same_output(expected[name], driver.tokens[name]), name

    def test_rows_of_different_length_finish_independently(self, driver: Driver) -> None:
        self._need_rows(driver, 2)
        driver.backend.create_group(1)
        driver.add(1, "short", 30, 2)
        driver.add(1, "long", 500, 20)
        driver.run(1, ["short"])
        assert "long" not in driver.finish
        driver.run(1, ["long"])
        assert len(driver.tokens["short"]) == 2 and len(driver.tokens["long"]) == 20

    def test_groups_are_independent(self, harness: BackendHarness, driver: Driver) -> None:
        if driver.backend.capabilities().max_groups < 2:
            pytest.skip("one group only")
        expected = {n: self._alone(driver, n, 200, 6) for n in "ab"}
        driver.backend.create_group(1)
        driver.backend.create_group(2)
        driver.add(1, "a", 200, 6)
        driver.add(2, "b", 200, 6)
        while not {"a", "b"} <= driver.finish.keys():
            assert driver.step(1) <= {"a"}
            assert driver.step(2) <= {"b"}
        for name in "ab":
            assert harness.same_output(expected[name], driver.tokens[name]), name

    def test_removal_during_prefill(self, driver: Driver) -> None:
        driver.backend.create_group(1)
        driver.add(1, "a", 1000, 4)
        driver.step(1)
        driver.backend.remove_rows(1, ["a"])
        assert driver.step(1) == set()

    def test_unknown_ids_are_errors_and_change_nothing(self, driver: Driver) -> None:
        with pytest.raises(UnknownGroup):
            driver.backend.step(77, 256)
        driver.backend.create_group(1)
        driver.add(1, "a", 20, 3)
        with pytest.raises(UnknownRow):
            driver.backend.remove_rows(1, ["a", "ghost"])
        driver.run(1, ["a"])
        assert len(driver.tokens["a"]) == 3

    def test_declared_limits_are_enforced(self, driver: Driver) -> None:
        driver.backend.create_group(1)
        for index in range(driver.backend.capabilities().max_rows_per_group):
            driver.add(1, f"r{index}", 4, 1)
        with pytest.raises(CapacityExceeded):
            driver.add(1, "extra", 4, 1)
        with pytest.raises(CapacityExceeded):
            driver.backend.create_group(1)

    def test_cache_stays_within_the_reservation_and_is_released(self, driver: Driver) -> None:
        self._need_rows(driver, 2)
        pricing = FakeMemoryModel(driver.info.geometry)
        shape = GroupShape((RowShape(300, 30), RowShape(500, 10)))
        pool = driver.info.geometry.pool
        limit = pricing.reserved(shape)[pool]
        driver.backend.create_group(1)
        for name, row in zip("ab", shape.rows, strict=True):
            driver.add(1, name, row.prompt_tokens, row.max_output_tokens)
        highest = 0
        while not {"a", "b"} <= driver.finish.keys():
            driver.step(1)
            driver.backend.synchronize()
            highest = max(highest, driver.backend.measure().live_cache.get(pool, 0))
        assert 0 < highest <= limit
        driver.backend.destroy_group(1)
        driver.backend.release_unused()
        driver.backend.synchronize()
        assert driver.backend.measure().live_cache.get(pool, 0) == 0

    def test_tokenizer_round_trip(self, driver: Driver) -> None:
        tokenizer = driver.backend.tokenizer()
        text = "naïve café: 日本語 🚀  two  spaces\n\tend"
        rendered = tokenizer.render([ChatMessage("user", text)])
        detokenizer = tokenizer.detokenizer()
        pieces = [detokenizer.add(token) for token in rendered] + [detokenizer.finish()]
        assert text in "".join(pieces)
        assert not any("\ufffd" in piece for piece in pieces)
        assert tokenizer.end_token_ids

    def test_close_is_repeatable(self, driver: Driver) -> None:
        driver.backend.close()
        driver.backend.close()

    @staticmethod
    def _need_rows(driver: Driver, count: int) -> None:
        if driver.backend.capabilities().max_rows_per_group < count:
            pytest.skip(f"needs {count} rows per group")
