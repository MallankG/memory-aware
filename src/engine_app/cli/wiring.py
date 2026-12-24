"""Puts the service together. This is the only place that knows every part."""

import asyncio
import logging.config
import multiprocessing
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from engine_app import discovery
from engine_app.catalog import CatalogError, ModelCatalog, default_backend
from engine_app.config.budget import MINIMUM_MIB, allowed_mib, budget_bytes
from engine_app.config.errors import SettingsError
from engine_app.config.logs import log_config
from engine_app.config.settings import (
    ModelChoice,
    has_budget,
    load_models,
    load_settings,
    settings_path,
)
from engine_app.contracts.errors import ApiError
from engine_app.contracts.memory import MIB, Bytes, PoolCapacity
from engine_app.contracts.platform import Platform
from engine_app.contracts.requests import ModelProfile, ModelRef, Settings
from engine_app.gateway.app.service import Service, StartFailed
from engine_app.gateway.app.supervisor import WorkerFailed
from engine_app.gateway.auth.authenticator import KeyAuthenticator
from engine_app.gateway.auth.store import KeyStore, KeyStoreError
from engine_app.gateway.diagnostics.export import provide_settings
from engine_app.gateway.operator.registry import Registry
from engine_app.gateway.routing.workers import SharedModels
from engine_app.memory import safety_margin
from engine_app.platforms.common.system_clock import SystemClock
from engine_app.worker.registry import WorkerSpec, divide
from engine_app.worker.setup import weight_bytes

LEAST_TEMPORARY = 256 * MIB
"""For one of several models. The least that PRD section 7 allows for a step."""
WORKER_COMMAND: Sequence[str] | None = None
"""How to start the worker process. None for the real one. Tests replace it."""


class SetupProblem(Exception):
    """The command cannot do its work. The message says what to do and holds no secret."""


@dataclass(frozen=True, slots=True)
class ServeOptions:
    """What the user typed. None means: not given, so file and environment decide."""

    alias: str | None
    """None serves the models in the settings, which can be several."""
    port: int | None = None
    budget: str | None = None
    config: Path | None = None
    backend: str | None = None

    @property
    def overrides(self) -> dict[str, object]:
        return {"model": self.alias, "port": self.port, "budget": self.budget}


@dataclass(frozen=True, slots=True)
class ModelSetup:
    """One model as the worker will load it. `calibrate` and `serve` use the same."""

    model: ModelRef
    profile: ModelProfile
    settings: Settings
    budgets: Bytes
    """Of every pool if the user chose a budget. An automatic one leaves out a GPU, because the
    worker then works out its own."""


def platform(separate_gpu: bool = False) -> Platform:
    """The adapter for this machine. The fake one is never chosen by itself."""
    reasons = []
    for name, plugin in discovery.platforms().items():
        if name == "fake":
            continue
        if (found := plugin.probe()).ok:
            return plugin.create(separate_gpu=separate_gpu)
        reasons.append(f"{name}: {found.reason}")
    raise SetupProblem(f"This system is not supported ({'; '.join(reasons) or 'none found'}).")


def catalog(here: Platform) -> ModelCatalog:
    return ModelCatalog(here.paths().models)


def _settings_file(options: ServeOptions, here: Platform) -> Path:
    if options.config is None:
        return settings_path(here)
    if not options.config.is_file():
        raise SetupProblem("The settings file given with --config does not exist.")
    return options.config


def model_setup(options: ServeOptions, here: Platform) -> ModelSetup:
    file = _settings_file(options, here)
    try:
        chosen = load_models(file, overrides=options.overrides)[0]
        models = catalog(here)
        model = models.resolve(chosen.alias, options.backend or default_backend())
        # One number means the pool that holds the model, so a GPU must be known first.
        asked = has_budget(file, overrides=options.overrides)
        pools = machine_pools(model.backend) if asked else here.pools()
        settings = load_settings(file, pools, overrides=options.overrides)
        budgets = budget_bytes(settings.budget_mib, pools)
        return ModelSetup(model, models.profile(settings.model), settings, budgets)
    except (SettingsError, ApiError, CatalogError) as error:
        raise SetupProblem(str(error)) from None


@dataclass(frozen=True, slots=True)
class SharedSetup:
    """Several models that divide one budget."""

    models: SharedModels
    profiles: Mapping[str, ModelProfile]
    settings: Settings


def machine_pools(backend: str) -> Sequence[PoolCapacity]:
    """Every pool, also those of a GPU, before any worker uses them.

    Only the backend knows its GPU, so a short-lived process asks it. The gateway itself must
    not load a model library. That process has ended when this returns, so it holds no memory
    when the first worker starts.
    """
    context = multiprocessing.get_context("spawn")
    try:
        with ProcessPoolExecutor(max_workers=1, mp_context=context) as child:
            return child.submit(_ask_pools, backend).result()
    except SetupProblem:
        raise
    except Exception as error:
        raise SetupProblem(
            f"The memory of this machine cannot be read ({type(error).__name__})."
        ) from None


def _ask_pools(backend: str) -> tuple[PoolCapacity, ...]:
    plugin = discovery.backends().get(backend)
    if plugin is None:
        raise SetupProblem(f"There is no backend named {backend!r}.")
    if not (available := plugin.probe()).ok:
        raise SetupProblem(f"The {backend} backend cannot run here: {available.reason}.")
    library = plugin.create()
    try:
        devices = tuple(library.device_pools())
    finally:
        library.close()
    pools = (*platform(separate_gpu=bool(devices)).pools(), *devices)
    return tuple(pool for pool in pools if pool.kind != "cells")  # These have no budget.


def shared_setup(
    options: ServeOptions, here: Platform, chosen: Sequence[ModelChoice]
) -> SharedSetup:
    file = _settings_file(options, here)
    try:
        backend = options.backend or default_backend()
        models = catalog(here)
        found = {choice: models.resolve(choice.alias, backend) for choice in chosen}
        pools = machine_pools(found[chosen[0]].backend)
        settings = load_settings(file, pools, overrides=options.overrides)
        budgets = budget_bytes(settings.budget_mib, pools)
        specs = [
            WorkerSpec(model, minimum_memory(weight_bytes(model.path), pools), choice.weight)
            for choice, model in found.items()
        ]
        divide(budgets, specs)  # Fails now if they do not fit, before the port is taken.
        return SharedSetup(
            SharedModels(specs, budgets, {p.id: allowed_mib(p)[1] * MIB for p in pools}),
            {choice.alias: models.profile(choice.alias) for choice in chosen},
            settings,
        )
    except (SettingsError, ApiError, CatalogError) as error:
        raise SetupProblem(str(error)) from None


def minimum_memory(weights: int, pools: Sequence[PoolCapacity]) -> Bytes:
    """What one of several models needs before it can answer.

    The smallest budget a worker accepts. Where the weights live, also the weights, the safety
    margin and the smallest amount of temporary memory of PRD section 7.
    """
    result = {pool.id: MINIMUM_MIB * MIB for pool in pools}
    home = next((pool for pool in pools if pool.kind == "device"), pools[0]).id
    fixed = -(-weights // MIB) * MIB + LEAST_TEMPORARY
    # The margin grows with the share, so repeat until the share covers its own margin.
    while (needed := fixed + safety_margin(result[home])) > result[home]:
        result[home] = needed
    return result


def serve(options: ServeOptions) -> None:
    """Run the service until it is told to stop."""
    # Before anything can log. The server and the libraries then use it too.
    logging.config.dictConfig(log_config())
    here = platform()
    try:
        chosen = load_models(_settings_file(options, here), overrides=options.overrides)
    except SettingsError as error:
        raise SetupProblem(str(error)) from None
    model: ModelRef | SharedModels
    profiles: Mapping[str, ModelProfile]
    if len(chosen) == 1:
        one = model_setup(options, here)
        model, settings, profiles = one.model, one.settings, {one.settings.model: one.profile}
    else:
        several = shared_setup(options, here, chosen)
        model, settings, profiles = several.models, several.settings, several.profiles
    keys = KeyStore(here)
    clock = SystemClock()
    try:
        if not any(entry.verifier for entry in keys.read().values()):
            logging.getLogger(__name__).warning(
                "no key exists yet, so nobody can use the service. "
                "Run: engine key create NAME --class interactive"
            )
        service = Service(
            settings=settings,
            model=model,
            authenticator=KeyAuthenticator(keys),
            registry=Registry(clock),
            platform=here,
            clock=clock,
            profiles=profiles,
            command=WORKER_COMMAND,
        )
        provide_settings(service.app, settings)
        asyncio.run(service.run())
    except (KeyStoreError, StartFailed, WorkerFailed) as error:
        raise SetupProblem(str(error)) from None
