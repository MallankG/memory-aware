import importlib
import json
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest

from engine_app.contracts.errors import BackendError, PromptRejected
from engine_app.contracts.requests import ChatMessage, ModelRef

type MakeModel = Callable[..., ModelRef]


def load(model: ModelRef) -> Any:
    from mlx_lm import utils

    from engine_app.backends.mlx.tokenizer import MlxTokenizer

    library: Any = utils
    return MlxTokenizer(library.load_tokenizer(model.path, {"local_files_only": True}))


def encode(text: str) -> list[int]:
    """The tiny tokenizer has one token per byte."""
    pre_tokenizers: Any = importlib.import_module("tokenizers").pre_tokenizers
    letters = {c: i for i, c in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    pieces = pre_tokenizers.ByteLevel(add_prefix_space=False).pre_tokenize_str(text)
    return [letters[c] for piece, _ in pieces for c in piece]


def test_render_ends_with_the_reply_marker(tiny_model: ModelRef) -> None:
    tokenizer = load(tiny_model)
    start, end = 257, 258
    rendered = tokenizer.render([ChatMessage("system", "Hi"), ChatMessage("user", "x")])
    assert rendered == [
        *(start, *encode("system\nHi"), end, *encode("\n")),
        *(start, *encode("user\nx"), end, *encode("\n")),
        *(start, *encode("assistant\n")),
    ]
    assert tokenizer.end_token_ids == {end}


def test_text_is_exact_and_only_whole_characters_appear(tiny_model: ModelRef) -> None:
    text = "  leading, double  spaces\n\n\tdef f():\n    pass 日本 🚀\x00 \ufffd end "
    detokenizer = load(tiny_model).detokenizer()
    pieces = [detokenizer.add(token) for token in encode(text)]
    assert "🚀" in pieces and "日" in pieces
    assert "".join([*pieces, detokenizer.finish()]) == text


def test_a_character_cut_off_by_the_limit_is_dropped(tiny_model: ModelRef) -> None:
    detokenizer = load(tiny_model).detokenizer()
    assert [detokenizer.add(token) for token in encode("a🚀")[:3]] == ["a", "", ""]
    assert detokenizer.finish() == ""


def test_special_and_unknown_tokens_have_no_text(tiny_model: ModelRef) -> None:
    detokenizer = load(tiny_model).detokenizer()
    assert [detokenizer.add(token) for token in (257, 258, 9_999)] == ["", "", ""]


def test_a_saved_truncation_length_is_ignored(make_model: MakeModel) -> None:
    model = make_model()
    file = model.path / "tokenizer.json"
    content = json.loads(file.read_text(encoding="utf-8"))
    content["truncation"] = {
        "direction": "Right",
        "max_length": 5,
        "strategy": "LongestFirst",
        "stride": 0,
    }
    file.write_text(json.dumps(content), encoding="utf-8")
    assert len(load(model).render([ChatMessage("user", "x" * 100)])) > 100


def test_two_threads_can_use_it_together(tiny_model: ModelRef) -> None:
    tokenizer = load(tiny_model)

    def work(index: int) -> bool:
        text = f"row {index} é🚀 " * 50
        detokenizer = tokenizer.detokenizer()
        rendered = tokenizer.render([ChatMessage("user", text)])
        return text in "".join(detokenizer.add(token) for token in rendered)

    with ThreadPoolExecutor(8) as pool:
        assert all(pool.map(work, range(64)))


def test_a_model_without_a_template_is_refused(make_model: MakeModel) -> None:
    model = make_model()
    file = model.path / "tokenizer_config.json"
    settings = json.loads(file.read_text())
    del settings["chat_template"]
    file.write_text(json.dumps(settings))
    with pytest.raises(BackendError, match="chat template"):
        load(model)


def test_a_template_error_does_not_quote_the_prompt(make_model: MakeModel) -> None:
    model = make_model()
    file = model.path / "tokenizer_config.json"
    settings = json.loads(file.read_text())
    settings["chat_template"] = "{{ raise_exception(messages[0].content) }}"
    file.write_text(json.dumps(settings))
    with pytest.raises(PromptRejected) as caught:
        load(model).render([ChatMessage("user", "secret")])
    assert "secret" not in str(caught.value)
    assert caught.value.__cause__ is None and caught.value.__context__ is None
