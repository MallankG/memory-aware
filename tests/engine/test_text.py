from hypothesis import given
from hypothesis import strategies as st

from engine_app.engine.text import StopFilter


def _run(stops: list[str], pieces: list[str]) -> tuple[str, bool]:
    keep = StopFilter(stops)
    out = ""
    for piece in pieces:
        text, stopped = keep.push(piece)
        out += text
        if stopped:
            return out, True
    return out + keep.flush(), False


def test_a_stop_string_split_over_pieces_is_found() -> None:
    assert _run(["</end>"], ["a<", "/e", "nd", ">b"]) == ("a", True)


def test_a_false_start_is_sent_as_soon_as_it_is_known() -> None:
    keep = StopFilter(["STOP"])
    assert keep.push("xST") == ("x", False)
    assert keep.push("A") == ("STA", False)


@given(
    st.lists(st.text("ab", min_size=1, max_size=4), max_size=3),
    st.text("abc", max_size=30),
)
def test_text_before_the_first_stop_is_never_lost_or_exceeded(stops: list[str], text: str) -> None:
    out, stopped = _run(stops, list(text))
    assert text.startswith(out)
    assert stopped == any(stop in text for stop in stops)
    assert not any(stop in out for stop in stops)
    if not stopped:
        assert out == text
