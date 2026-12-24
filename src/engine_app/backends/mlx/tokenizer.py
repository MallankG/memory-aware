"""Chat rendering and streaming text.

The MLX-LM streaming detokenizers drop a leading space, so this module has its own. It uses
the Rust tokenizer directly. Encoding and decoding do not change it, so any thread may call.
"""

from collections.abc import Sequence
from typing import Any

from engine_app.contracts.errors import BackendError, PromptRejected
from engine_app.contracts.requests import ChatMessage

_INCOMPLETE = "\ufffd"
"""How the tokenizer shows bytes that are not a whole character yet."""


class MlxDetokenizer:
    def __init__(self, tokenizer: Any, silent: frozenset[int]) -> None:
        self._tokenizer = tokenizer
        self._silent = silent
        # Tokens decode differently at the start of a text, so the last emitted ones are kept
        # in front of the new ones.
        self._context: list[int] = []
        self._pending: list[int] = []

    def add(self, token: int) -> str:
        if token in self._silent or self._tokenizer.id_to_token(token) is None:
            return ""
        self._pending.append(token)
        text = self._new_text()
        if not text or text.endswith(_INCOMPLETE):
            return ""
        self._context, self._pending = self._pending, []
        return text

    def finish(self) -> str:
        """Return held text. A character cut off by the reply limit is dropped."""
        text = self._new_text().rstrip(_INCOMPLETE)
        self._context, self._pending = [], []
        return text

    def _new_text(self) -> str:
        before = self._decode(self._context)
        return self._decode(self._context + self._pending)[len(before) :]

    def _decode(self, tokens: list[int]) -> str:
        return str(self._tokenizer.decode(tokens, skip_special_tokens=False))


class MlxTokenizer:
    def __init__(self, wrapper: Any) -> None:
        if not wrapper.has_chat_template:
            raise BackendError("the model has no chat template")
        if not wrapper.eos_token_ids:
            raise BackendError("the model has no end token")
        rust = getattr(wrapper, "backend_tokenizer", None)
        if rust is None:
            raise BackendError("the model needs a tokenizer.json file")
        # A saved truncation length would silently shorten prompts.
        rust.no_truncation()
        rust.no_padding()
        self._wrapper = wrapper
        self._rust = rust
        self._end = frozenset(int(token) for token in wrapper.eos_token_ids)
        added = rust.get_added_tokens_decoder()
        self._silent = self._end | {token for token, info in added.items() if info.special}

    @property
    def end_token_ids(self) -> frozenset[int]:
        return self._end

    def render(self, messages: Sequence[ChatMessage]) -> list[int]:
        chat = [{"role": message.role, "content": message.content} for message in messages]
        try:
            text = self._wrapper.apply_chat_template(
                chat, tokenize=False, add_generation_prompt=True
            )
        except Exception:
            text = None
        if text is None:
            # Raised here without the cause, which may quote the messages.
            raise PromptRejected("the model's chat template rejected the messages")
        return list(self._rust.encode(text, add_special_tokens=False).ids)

    def detokenizer(self) -> MlxDetokenizer:
        return MlxDetokenizer(self._rust, self._silent)
