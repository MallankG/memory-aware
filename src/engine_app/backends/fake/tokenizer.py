"""One token per UTF-8 byte, so multi-byte characters are split across tokens."""

import codecs
from collections.abc import Sequence

from engine_app.contracts.requests import ChatMessage

END_TOKEN = 256
_ROLE_TOKENS = {"system": 257, "user": 258, "assistant": 259}


class FakeDetokenizer:
    def __init__(self) -> None:
        self._decoder = codecs.getincrementaldecoder("utf-8")("replace")

    def add(self, token: int) -> str:
        return self._decoder.decode(bytes([token])) if token < 256 else ""

    def finish(self) -> str:
        return self._decoder.decode(b"", final=True)


class FakeTokenizer:
    @property
    def end_token_ids(self) -> frozenset[int]:
        return frozenset({END_TOKEN})

    def render(self, messages: Sequence[ChatMessage]) -> list[int]:
        tokens: list[int] = []
        for message in messages:
            tokens += [_ROLE_TOKENS[message.role], *message.content.encode(), END_TOKEN]
        return [*tokens, _ROLE_TOKENS["assistant"]]

    def detokenizer(self) -> FakeDetokenizer:
        return FakeDetokenizer()
