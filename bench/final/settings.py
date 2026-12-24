"""The choices that must be fixed, and committed, before the test runs."""

import tomllib
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

FILE = Path(__file__).with_name("settings.toml")


@dataclass(frozen=True, slots=True)
class G1Settings:
    pairs: int
    pause_s: float
    first_text_limit_s: float
    limit_confirmed_at: datetime
    gap_s: float | None = None
    """None until the owner has chosen."""


@dataclass(frozen=True, slots=True)
class FinalSettings:
    g1: G1Settings
    text: str = field(default="", repr=False)
    """The file itself. Results only count for exactly these settings."""


def load_settings(file: Path = FILE) -> FinalSettings:
    text = file.read_text(encoding="utf-8")
    try:
        g1 = G1Settings(**tomllib.loads(text)["g1"])
        gap = g1.gap_s
        valid = g1.pairs >= 5 and g1.pause_s >= 0 and (gap is None or gap > 0)
        valid = valid and g1.limit_confirmed_at.utcoffset() is not None
    except (KeyError, TypeError, ValueError, AttributeError) as error:
        raise ValueError(f"{file.name} has a wrong or unknown value: {error}") from error
    if not valid:
        raise ValueError(f"{file.name} needs 5 pairs or more, a gap above 0 and a UTC offset")
    return FinalSettings(g1, text)
