"""Puts the service together. This is the only place that knows every part."""

import asyncio
import logging.config
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from engine_app import discovery
from engine_app.catalog import CatalogError, ModelCatalog, default_backend
from engine_app.config.budget import budget_bytes
from engine_app.config.errors import SettingsError
from engine_app.config.logs import log_config
from engine_app.config.settings import load_settings, settings_path
from engine_app.contracts.errors import ApiError
from engine_app.contracts.memory import Bytes
from engine_app.contracts.platform import Platform
from engine_app.contracts.requests import ModelProfile, ModelRef, Settings
from engine_app.gateway.app.service import Service, StartFailed
from engine_app.gateway.app.supervisor import WorkerFailed
from engine_app.gateway.auth.authenticator import KeyAuthenticator
from engine_app.gateway.auth.store import KeyStore, KeyStoreError
from engine_app.gateway.diagnostics.export import provide_settings
from engine_app.gateway.operator.registry import Registry
from engine_app.platforms.common.system_clock import SystemClock

WORKER_COMMAND: Sequence[str] | None = None
"""How to start the worker process. None for the real one. Tests replace it."""


class SetupProblem(Exception):
    """The command cannot do its work. The message says what to do and holds no secret."""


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
    """One model as the worker will load it. `calibrate` and `serve` use the same."""

    model: ModelRef
    profile: ModelProfile
    settings: Settings
    budgets: Bytes
    """Pools of a GPU are missing, because only the worker may ask for them."""


def platform() -> Platform:
    """The adapter for this machine. The fake one is never chosen by itself."""
    reasons = []
    for name, plugin in discovery.platforms().items():
        if name == "fake":
            continue
        if (found := plugin.probe()).ok:
            return plugin.create()
        reasons.append(f"{name}: {found.reason}")
    raise SetupProblem(f"This system is not supported ({'; '.join(reasons) or 'none found'}).")


def catalog(here: Platform) -> ModelCatalog:
    return ModelCatalog(here.paths().models)


def model_setup(options: ServeOptions, here: Platform) -> ModelSetup:
    if options.config is not None and not options.config.is_file():
        raise SetupProblem("The settings file given with --config does not exist.")
    pools = here.pools()
    try:
        settings = load_settings(
            options.config or settings_path(here),
            pools,
            overrides={"model": options.alias, "port": options.port, "budget": options.budget},
        )
        budgets = budget_bytes(settings.budget_mib, pools)
        models = catalog(here)
        model = models.resolve(settings.model, options.backend or default_backend())
        return ModelSetup(model, models.profile(settings.model), settings, budgets)
    except (SettingsError, ApiError, CatalogError) as error:
        raise SetupProblem(str(error)) from None


def serve(options: ServeOptions) -> None:
    """Run the service until it is told to stop."""
    # Before anything can log. The server and the libraries then use it too.
    logging.config.dictConfig(log_config())
    here = platform()
    setup = model_setup(options, here)
    keys = KeyStore(here)
    clock = SystemClock()
    try:
        if not any(entry.verifier for entry in keys.read().values()):
            logging.getLogger(__name__).warning(
                "no key exists yet, so nobody can use the service. "
                "Run: engine key create NAME --class interactive"
            )
        service = Service(
            settings=setup.settings,
            model=setup.model,
            authenticator=KeyAuthenticator(keys),
            registry=Registry(clock),
            platform=here,
            clock=clock,
            profiles={setup.settings.model: setup.profile},
            command=WORKER_COMMAND,
        )
        provide_settings(service.app, setup.settings)
        asyncio.run(service.run())
    except (KeyStoreError, StartFailed, WorkerFailed) as error:
        raise SetupProblem(str(error)) from None
