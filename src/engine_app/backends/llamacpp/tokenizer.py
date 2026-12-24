"""Chat rendering and streaming text, from the vocabulary inside the GGUF file.

llama.cpp has a fixed list of chat templates and guesses which one a model uses. This module
runs the template of the model itself, in the sandbox that Jinja offers for untrusted input.
"""

import codecs
import importlib
from collections.abc import Sequence
from datetime import datetime
from typing import Any, Protocol

from engine_app.contracts.errors import BackendError, PromptRejected
from engine_app.contracts.requests import ChatMessage


class Vocabulary(Protocol):
    @property
    def vocabulary(self) -> int: ...
    @property
    def chat_template(self) -> str | None: ...
    def end_tokens(self) -> frozenset[int]: ...
    def first_token(self) -> int | None: ...
    def special_text(self, name: str) -> str: ...
    def tokenize(self, text: bytes) -> list[int]: ...
    def piece(self, token: int) -> bytes: ...


class LlamaCppDetokenizer:
    def __init__(self, vocabulary: Vocabulary, silent: frozenset[int]) -> None:
        self._vocabulary = vocabulary
        self._size = vocabulary.vocabulary
        self._silent = silent
        self._decoder = codecs.getincrementaldecoder("utf-8")("replace")

    def add(self, token: int) -> str:
        # llama.cpp ends the process for a token outside the vocabulary.
        if token in self._silent or not 0 <= token < self._size:
            return ""
        return self._decoder.decode(self._vocabulary.piece(token))

    def finish(self) -> str:
        """Drop a character cut off by the reply limit. All other text is already out."""
        self._decoder.reset()
        return ""


class LlamaCppTokenizer:
    """Has its own copy of the vocabulary, so it stays valid after the model is closed."""

    def __init__(self, vocabulary: Vocabulary) -> None:
        source = vocabulary.chat_template
        if not source:
            raise BackendError("the model has no chat template")
        self._end = vocabulary.end_tokens()
        if not self._end:
            raise BackendError("the model has no end token")
        self._vocabulary = vocabulary
        self._first = vocabulary.first_token()
        self._template = _compile(source)
        self._names = {f"{name}_token": vocabulary.special_text(name) for name in ("bos", "eos")}

    @property
    def end_token_ids(self) -> frozenset[int]:
        return self._end

    def render(self, messages: Sequence[ChatMessage]) -> list[int]:
        chat = [{"role": message.role, "content": message.content} for message in messages]
        try:
            text = self._template.render(messages=chat, add_generation_prompt=True, **self._names)
            data = text.encode()
        except Exception:
            data = None
        if data is None:
            # Raised here without the cause, which may quote the messages.
            raise PromptRejected("the model's chat template rejected the messages")
        tokens = self._vocabulary.tokenize(data)
        # Most templates write this token themselves.
        if self._first is not None and tokens[:1] != [self._first]:
            tokens.insert(0, self._first)
        return tokens

    def detokenizer(self) -> LlamaCppDetokenizer:
        return LlamaCppDetokenizer(self._vocabulary, self._end)


def _compile(source: str) -> Any:
    jinja: Any = importlib.import_module("jinja2")
    sandbox: Any = importlib.import_module("jinja2.sandbox")
    # The settings that chat templates are written for.
    environment = sandbox.ImmutableSandboxedEnvironment(
        trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"]
    )

    def refuse(message: str) -> None:
        raise jinja.TemplateError(message)

    environment.globals["raise_exception"] = refuse
    environment.globals["strftime_now"] = lambda pattern: datetime.now().strftime(pattern)
    try:
        return environment.from_string(source)
    except jinja.TemplateError as error:
        raise BackendError(f"the chat template cannot be read: {error}") from error
