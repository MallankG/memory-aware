import json
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from engine_app.contracts import messages as m
from engine_app.contracts.codec import from_json, to_json
from engine_app.contracts.enums import (
    STATE_TRANSITIONS,
    PressureLevel,
    ReasonCode,
    RequestState,
    ServiceClass,
    WorkerState,
)
from engine_app.contracts.errors import HTTP_STATUS, ApiError, ErrorCode, ProtocolError
from engine_app.contracts.memory import MIB, UNIFIED, PoolFacts, RowShape
from engine_app.contracts.policy import (
    ActiveRow,
    GroupState,
    PressureState,
    Snapshot,
    WaitingRequest,
)
from engine_app.contracts.requests import ChatMessage, Limits, ModelRef
from engine_app.contracts.status import PoolStatus, StatusReport, WorkerStatus

MARKER = "SECRET-PROMPT"


def submit(text: str = MARKER) -> m.Submit:
    return m.Submit(
        request_id="r1",
        client_id="c",
        service_class=ServiceClass.NORMAL,
        messages=(ChatMessage("user", text),),
        max_output_tokens=5,
        stop=(MARKER,),
    )


def test_every_error_code_has_a_status() -> None:
    assert set(HTTP_STATUS) == set(ErrorCode)


def test_error_envelope() -> None:
    error = ApiError(ErrorCode.BUDGET_EXCEEDED, "Too big.", param="max_tokens")
    assert error.envelope("r1") == {
        "error": {
            "type": "invalid_request_error",
            "code": "budget_exceeded",
            "message": "Too big.",
            "param": "max_tokens",
        },
        "request_id": "r1",
        "retryable": False,
    }
    assert ApiError(ErrorCode.QUEUE_FULL, "").retryable


def test_state_table_is_complete() -> None:
    assert set(STATE_TRANSITIONS) == set(RequestState)
    final = {s for s in RequestState if s.is_final}
    assert {s.value for s in final} == {"completed", "canceled", "failed", "expired", "rejected"}


@pytest.mark.parametrize(
    ("groups", "reserved", "background"), [(1, 0, 1), (2, 1, 1), (3, 1, 1), (5, 1, 3)]
)
def test_group_reserves(groups: int, reserved: int, background: int) -> None:
    limits = Limits(max_groups=groups)
    assert limits.reserved_interactive_groups == reserved
    assert limits.max_background_groups == background


@pytest.mark.parametrize(("rows", "reserved"), [(1, 0), (2, 1), (8, 1), (9, 2), (64, 8)])
def test_row_reserves(rows: int, reserved: int) -> None:
    assert Limits(max_active=rows).reserved_interactive_rows == reserved


def test_snapshot_survives_json() -> None:
    snapshot = Snapshot(
        now=12.5,
        generation=3,
        memory={UNIFIED: PoolFacts(8 * MIB, 1 * MIB, 2 * MIB)},
        waiting=(WaitingRequest("w", "c", ServiceClass.NORMAL, RowShape(5, 6), 1, 99.0, 2),),
        groups=(
            GroupState(1, ServiceClass.BACKGROUND, (ActiveRow("a", RowShape(9, 9), 1, 4),), 7),
        ),
        pressure=PressureState(PressureLevel.CONSTRAINED, "one", 3.0, 2),
        cycle_position=4,
    )
    assert from_json(Snapshot, to_json(snapshot)) == snapshot


@given(st.text(), st.data())
def test_frames_survive_any_split(text: str, data: st.DataObject) -> None:
    sent: list[m.ToWorker] = [submit(text), m.Hello(), m.Cancel(request_id="r1")]
    stream = b"".join(m.encode(s) for s in sent)
    reader, received = m.FrameReader(), []
    while stream:
        size = data.draw(st.integers(1, len(stream)))
        received += [m.decode_for_worker(body) for body in reader.feed(stream[:size])]
        stream = stream[size:]
    assert received == sent


def test_unknown_field_is_ignored_and_unknown_type_is_not() -> None:
    assert m.decode_for_worker(b'{"type":"hello","new_field":1}') == m.Hello()
    with pytest.raises(ProtocolError):
        m.decode_for_worker(b'{"type":"dance"}')
    with pytest.raises(ProtocolError):
        m.decode_for_worker(m.encode(m.Heartbeat())[4:])


def test_version_mismatch() -> None:
    with pytest.raises(ProtocolError, match="version"):
        m.check_version(m.Hello(protocol_version=99))


def test_oversized_frame_is_refused_from_its_header() -> None:
    with pytest.raises(ProtocolError):
        list(m.FrameReader().feed(b"\xff\xff\xff\xff"))


def test_text_stays_out_of_reprs_and_errors() -> None:
    delta = m.Delta(request_id="r1", text=MARKER, completion_tokens=1)
    assert MARKER not in repr(submit()) + repr(delta) + repr(ChatMessage("user", MARKER))
    with pytest.raises(ProtocolError) as caught:
        m.decode_for_worker(f'{{"type":"submit","messages":"{MARKER}"}}'.encode())
    assert MARKER not in str(caught.value)


def test_reason_codes_are_stable() -> None:
    assert len(ReasonCode) == 21
    assert all(code.name.lower() == code.value for code in ReasonCode)


def report() -> StatusReport:
    return StatusReport(
        state=WorkerState.READY,
        state_reason="",
        model="large, small",
        generation=1,
        pressure=PressureLevel.NORMAL,
        pressure_source="native",
        pools=(PoolStatus(UNIFIED, "unified", 100, 50, 10, 20, 5, 60, projected_peak=30),),
        workers=(
            WorkerStatus("large", WorkerState.READY, share={UNIFIED: 40}),
            WorkerStatus("small", WorkerState.LOADING, "Loading."),
        ),
    )


def test_several_workers_survive_json() -> None:
    assert from_json(StatusReport, to_json(report())) == report()


def test_a_report_without_the_newer_fields_is_still_read() -> None:
    old = json.loads(to_json(report()))
    del old["workers"], old["pools"][0]["projected_peak"]
    found = from_json(StatusReport, json.dumps(old).encode())
    assert found.workers == ()
    assert found.pools[0].projected_peak is None


def test_the_wait_for_a_victim_is_limited() -> None:
    model = ModelRef("small", "fake", Path("small"), "r1")
    assert m.Load(model=model).victim_order == 0
    assert m.Load(model=model, victim_order=4).victim_order == 4
    for wrong in (-1, 5):
        with pytest.raises(ValidationError):
            m.Load(model=model, victim_order=wrong)
