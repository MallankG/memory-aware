"""Recognizes keys that were pasted where they do not belong."""

import re

KEY_PREFIX = "mek_"
"""Starts every key this service makes."""

_SECRET = re.compile(r"(?<![A-Za-z0-9])(?:mek_|hf_|sk-)[A-Za-z0-9_-]{20,}")


def find_secret(text: str) -> int | None:
    """Position of the first known kind of key, or None."""
    match = _SECRET.search(text)
    return match.start() if match else None
