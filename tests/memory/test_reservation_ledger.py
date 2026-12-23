import pytest
from hypothesis import settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, precondition, rule

from engine_app.contracts.memory import KIB, MIB, UNIFIED, CacheGeometry, GroupShape, RowShape
from engine_app.memory import (
    CalibrationTable,
    LayoutMemoryModel,
    LedgerError,
    Reservation,
    ReservationLedger,
    Stage,
)

MODELS = {
    "dense": LayoutMemoryModel(
        CacheGeometry("dense", 28 * KIB, 256, UNIFIED), CalibrationTable("none")
    ),
    "cells": LayoutMemoryModel(
        CacheGeometry("cells", 28 * KIB, 1, "cells:gpu:0"),
        CalibrationTable("none"),
        device_pool="gpu:0",
    ),
}
REVIEW, QUESTION = RowShape(8192, 256), RowShape(512, 256)


def test_removing_a_row_reprices_the_group() -> None:
    ledger = ReservationLedger(MODELS["dense"])
    review = ledger.reserve(1, "review", REVIEW)
    questions = [ledger.reserve(1, f"q{i}", QUESTION) for i in range(3)]
    assert ledger.reserved() == {UNIFIED: 924 * MIB}

    assert ledger.begin_release(review)
    assert ledger.stage(review) is Stage.RELEASING
    assert ledger.reserved() == {UNIFIED: 924 * MIB}
    assert ledger.finish_release(review)
    assert ledger.reserved() == {UNIFIED: 63 * MIB}
    assert ledger.shape(1) == GroupShape((QUESTION,) * 3)

    for row in questions:
        ledger.begin_release(row)
        ledger.finish_release(row)
    assert ledger.reserved() == {}
    assert not ledger.group_ids


def test_groups_add_up() -> None:
    ledger = ReservationLedger(MODELS["dense"])
    ledger.reserve(1, "review", REVIEW)
    for i in range(3):
        ledger.reserve(2, f"q{i}", QUESTION)
    assert ledger.reserved() == {UNIFIED: 294 * MIB}


def test_repeated_release_is_harmless_and_reported() -> None:
    ledger = ReservationLedger(MODELS["dense"])
    old = ledger.reserve(1, "a", QUESTION)
    assert [ledger.begin_release(old), ledger.begin_release(old)] == [True, False]
    assert [ledger.finish_release(old), ledger.finish_release(old)] == [True, False]
    assert ledger.stage(old) is Stage.RELEASED
    # A late release must not touch a new row with the same ID.
    ledger.reserve(1, "a", QUESTION)
    assert not ledger.begin_release(old)
    assert not ledger.finish_release(old)
    assert ledger.reserved() == {UNIFIED: 21 * MIB}


def test_misuse_is_explained_and_changes_nothing() -> None:
    ledger = ReservationLedger(MODELS["dense"])
    row = ledger.reserve(1, "a", QUESTION)
    with pytest.raises(LedgerError, match="a already has"):
        ledger.reserve(2, "a", QUESTION)
    with pytest.raises(LedgerError, match="begin_release before"):
        ledger.finish_release(row)
    with pytest.raises(LedgerError, match="another ledger"):
        ReservationLedger(MODELS["dense"]).begin_release(row)
    assert ledger.reserved() == {UNIFIED: 21 * MIB}
    assert ledger.stage(row) is Stage.ACTIVE


class ReleaseRaces(RuleBasedStateMachine):
    """Finish, cancel and failure may all try to release the same row, in any order."""

    layout = "dense"

    def __init__(self) -> None:
        super().__init__()
        self.model = MODELS[self.layout]
        self.ledger = ReservationLedger(self.model)
        self.issued: list[Reservation] = []
        self.expected: dict[Reservation, Stage] = {}

    @rule(
        group=st.integers(1, 3),
        prompt=st.integers(1, 9000),
        reply=st.integers(1, 600),
    )
    def reserve(self, group: int, prompt: int, reply: int) -> None:
        row = self.ledger.reserve(group, f"r{len(self.issued)}", RowShape(prompt, reply))
        self.issued.append(row)
        self.expected[row] = Stage.ACTIVE

    @precondition(lambda self: bool(self.issued))
    @rule(data=st.data())
    def end(self, data: st.DataObject) -> None:
        row = data.draw(st.sampled_from(self.issued))
        assert self.ledger.begin_release(row) == (self.expected.get(row) is Stage.ACTIVE)
        if row in self.expected:
            self.expected[row] = Stage.RELEASING

    @precondition(lambda self: bool(self.issued))
    @rule(data=st.data())
    def confirm(self, data: st.DataObject) -> None:
        row = data.draw(st.sampled_from(self.issued))
        if self.expected.get(row) is Stage.ACTIVE:
            with pytest.raises(LedgerError):
                self.ledger.finish_release(row)
            return
        assert self.ledger.finish_release(row) == (row in self.expected)
        self.expected.pop(row, None)

    @rule(group=st.integers(1, 3))
    def lose_group(self, group: int) -> None:
        for row in self.ledger.reservations(group):
            self.ledger.begin_release(row)
            assert self.ledger.finish_release(row)
            del self.expected[row]

    @invariant()
    def charges_match_the_rows_held(self) -> None:
        total = 0
        for group in {row.group_id for row in self.expected}:
            shape = GroupShape(tuple(r.shape for r in self.expected if r.group_id == group))
            total += self.model.reserved(shape)[self.model.geometry.pool]
        assert self.ledger.reserved().get(self.model.geometry.pool, 0) == total
        assert set(self.ledger.reservations()) == set(self.expected)

    def teardown(self) -> None:
        for row in reversed(self.issued):
            self.ledger.begin_release(row)
            self.ledger.finish_release(row)
        assert self.ledger.reserved() == {}
        assert not self.ledger.group_ids


class CellReleaseRaces(ReleaseRaces):
    layout = "cells"


RACES = settings(max_examples=60, stateful_step_count=30, deadline=None)
TestDenseRaces = ReleaseRaces.TestCase
TestDenseRaces.settings = RACES
TestCellRaces = CellReleaseRaces.TestCase
TestCellRaces.settings = RACES
