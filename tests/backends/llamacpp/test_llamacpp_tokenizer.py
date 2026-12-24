"""Chat rendering and streaming text, with the vocabulary of the tiny model."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from backends.llamacpp.tiny_gguf import write_gguf

from engine_app.backends.llamacpp.tokenizer import LlamaCppDetokenizer, LlamaCppTokenizer
from engine_app.contracts.errors import BackendError, PromptRejected
from engine_app.contracts.requests import ChatMessage

type Make = Callable[..., LlamaCppTokenizer]


@pytest.fixture
def make(library: Any, tmp_path: Path) -> Make:
    def make(template: str | None, **changes: Any) -> LlamaCppTokenizer:
        file = write_gguf(tmp_path / "vocabulary.gguf", template, **changes)
        return LlamaCppTokenizer(library.Model(file, vocab_only=True))

    return make


def user(text: str) -> list[ChatMessage]:
    return [ChatMessage("user", text)]


def test_the_template_of_the_model_is_used(library: Any, tiny_file: Path) -> None:
    tokenizer = LlamaCppTokenizer(library.Model(tiny_file, vocab_only=True))
    tokens = tokenizer.render(user("Hi"))
    # Special tokens are one token each.
    assert tokens[0] == tokens[-11] == 257 and tokens.count(258) == 1
    detokenizer = tokenizer.detokenizer()
    text = "".join(map(detokenizer.add, tokens)) + detokenizer.finish()
    assert text == "user\nHi\nassistant\n"
    assert tokenizer.end_token_ids == {256, 258}


def test_a_refusal_does_not_quote_the_messages(make: Make) -> None:
    tokenizer = make("{{ raise_exception('no: ' + messages[0].content) }}")
    with pytest.raises(PromptRejected) as caught:
        tokenizer.render(user("secret"))
    assert "secret" not in str(caught.value)
    assert caught.value.__cause__ is None and caught.value.__context__ is None


def test_text_that_is_not_valid_unicode_is_refused(make: Make) -> None:
    with pytest.raises(PromptRejected):
        make("{{ messages[0].content }}").render(user("\ud800"))


def test_a_template_cannot_reach_python(make: Make) -> None:
    tokenizer = make("{{ messages.__class__.__mro__[1].__subclasses__() }}")
    with pytest.raises(PromptRejected):
        tokenizer.render(user("Hi"))


@pytest.mark.parametrize(("template", "reason"), [(None, "no chat"), ("{% if %}", "be read")])
def test_a_model_without_a_usable_template_is_refused(
    make: Make, template: str | None, reason: str
) -> None:
    with pytest.raises(BackendError, match=reason):
        make(template)


class Words:
    """TEST ONLY. A vocabulary of three tokens that wants a first token."""

    vocabulary = 3
    chat_template = "{% if messages[0].content == 'own' %}{{ bos_token }}{% endif %}x"

    def end_tokens(self) -> frozenset[int]:
        return frozenset({2})

    def first_token(self) -> int:
        return 0

    def special_text(self, name: str) -> str:
        return f"<{name}>"

    def tokenize(self, text: bytes) -> list[int]:
        return [0, 1] if text.startswith(b"<bos>") else [1]

    def piece(self, token: int) -> bytes:
        return [b"", "é".encode()[:1], b"end"][token]


def test_the_first_token_is_added_only_once() -> None:
    pytest.importorskip("jinja2", reason="Jinja is not installed")
    tokenizer = LlamaCppTokenizer(Words())
    assert tokenizer.render(user("own")) == tokenizer.render(user("other")) == [0, 1]


def test_a_cut_off_character_and_unknown_tokens_give_no_text() -> None:
    detokenizer = LlamaCppDetokenizer(Words(), frozenset({2}))
    assert [detokenizer.add(token) for token in (1, 2, 3, -1)] == ["", "", "", ""]
    assert detokenizer.finish() == ""
