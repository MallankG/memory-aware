"""The one place where these commands meet the packages WP-09 to WP-14.

Nothing here works yet. At integration every function that raises NotWired gets its body, and
NotWired goes away. docs/handoff/WP-15.md says what each one needs.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from engine_app import discovery
from engine_app.contracts.memory import Bytes
from engine_app.contracts.platform import Platform
from engine_app.contracts.requests import Limits, ModelRef
from engine_app.memory import CalibrationTable


class NotWired(Exception):
    """This build lacks the part. The message is safe to show."""


class SetupProblem(Exception):
    """The command cannot start. The message says what to do and holds no secret."""


@dataclass(frozen=True, slots=True)
class ServeOptions:
    """What the user typed. None means: not given, so file and environment decide."""

    alias: str
    port: int | None = None
    budget: str | None = None
    config: Path | None = None
    backend: str | None = None


@dataclass(frozen=True, slots=True)
class ModelSetup:
    """One model as the worker will load it."""

    model: ModelRef
    budgets: Bytes
    limits: Limits


class TableStore(Protocol):
    def load(self) -> CalibrationTable | None: ...

    def save(self, table: CalibrationTable) -> None: ...


def platform() -> Platform:
    """The adapter for this machine. The fake one is never chosen by itself."""
    found = {n: p for n, p in discovery.platforms().items() if n != "fake"}
    for plugin in found.values():
        if plugin.probe().ok:
            return plugin.create()
    raise SetupProblem("No platform adapter supports this system yet. Run: engine doctor")


def installed_model(alias: str, backend: str | None) -> ModelRef:
    """WP-12: ModelCatalog(paths.models).resolve(alias, backend or default_backend())."""
    raise NotWired("The model catalog is not part of this build yet.")


def worker_command() -> Sequence[str] | None:
    """How to start the worker process. None for the default of WP-09. Tests replace it."""
    return None


def model_setup(options: ServeOptions) -> ModelSetup:
    """WP-11: load_settings and budget_bytes. Then installed_model."""
    raise NotWired("Settings are not part of this build yet.")


def table_store(model: ModelRef) -> TableStore:
    """WP-09: CalibrationStore(platform()) with read and write for this model."""
    raise NotWired("Saved measurements are not part of this build yet.")


def serve(options: ServeOptions) -> int:
    """WP-09: Service(...).run(), and the exit code."""
    raise NotWired("The service is not part of this build yet.")


def configured_port() -> int | None:
    """WP-11: the port from file and environment."""
    return None


def doctor_checks() -> Sequence[tuple[str, Callable[[], object]]]:
    """More checks as (name, function). A function returns a doctor.Result.

    WP-11: settings are valid, the key file is private, an operator key exists.
    WP-12: ModelCatalog.installed() is not empty. WP-09: each of them has measurements.
    """
    return ()
