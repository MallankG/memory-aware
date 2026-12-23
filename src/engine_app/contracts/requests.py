"""Requests, settings and models."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Protocol

from .enums import ServiceClass

type RequestId = str
"""Internal ID, unique in the whole service. Client-supplied IDs are kept beside it."""


@dataclass(frozen=True, slots=True)
class ChatMessage:
    role: Literal["system", "user", "assistant"]
    content: str = field(repr=False)


@dataclass(frozen=True, slots=True)
class Sampling:
    temperature: float = 0.0
    top_p: float = 1.0


@dataclass(frozen=True, slots=True)
class Usage:
    prompt_tokens: int
    completion_tokens: int


@dataclass(frozen=True, slots=True)
class ModelRef:
    """A verified local model. Backends must never download anything."""

    alias: str
    backend: str
    path: Path
    revision: str


class Catalog(Protocol):
    def resolve(self, alias: str, backend: str) -> ModelRef:
        """Raise ApiError(MODEL_NOT_FOUND) unless a verified copy is installed."""
        ...


@dataclass(frozen=True, slots=True)
class Limits:
    """Scheduling limits. Defaults follow PRD section 8."""

    max_active: int = 8
    max_groups: int = 3
    queue_requests: int = 32
    queue_requests_per_client: int = 8
    queue_prompt_tokens: int = 131_072
    max_padding_percent: int = 25
    comfort_percent: int = 85
    protect_after_bypasses: int = 8
    reserve_prompt_tokens: int = 2048
    reserve_output_tokens: int = 512
    chunk_tokens: int = 256
    constrained_chunk_tokens: int = 64
    queue_timeout_s: Mapping[ServiceClass, float] = field(
        default_factory=lambda: {
            ServiceClass.INTERACTIVE: 30.0,
            ServiceClass.NORMAL: 120.0,
            ServiceClass.BACKGROUND: 1800.0,
        }
    )

    @property
    def reserved_interactive_groups(self) -> int:
        return 1 if self.max_groups >= 2 else 0

    @property
    def reserved_interactive_rows(self) -> int:
        return -(-self.max_active // 8) if self.max_active >= 2 else 0

    @property
    def max_background_groups(self) -> int:
        return max(1, self.max_groups - 2)


@dataclass(frozen=True, slots=True)
class Settings:
    """Validated service settings. Never holds secrets."""

    model: str
    port: int = 9000
    budget_mib: Mapping[str, int] | None = None
    """Budget per pool ID, or None for automatic."""
    limits: Limits = field(default_factory=Limits)
    shutdown_grace_s: float = 15.0
