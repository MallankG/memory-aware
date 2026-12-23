"""Finds commands, routes, backends and platforms by folder, so nothing is registered twice.

- cli/<name>.py may define `register(app: typer.Typer) -> None`
- gateway/<name>/routes.py and ui/routes.py may define `register(app: FastAPI) -> None`
- backends/<name>/plugin.py and platforms/<name>/plugin.py define `PLUGIN`

Folders without the file are skipped. A file that fails to import is an error, not a skip.
"""

import importlib
import importlib.util
import pkgutil
from collections.abc import Callable, Iterator
from types import ModuleType
from typing import Any

from engine_app.contracts.backend import BackendPlugin
from engine_app.contracts.platform import PlatformPlugin


def _package(name: str) -> ModuleType:
    return importlib.import_module(name)


def _child_modules(package: str, leaf: str | None) -> Iterator[ModuleType]:
    for info in sorted(pkgutil.iter_modules(_package(package).__path__), key=lambda i: i.name):
        name = f"{package}.{info.name}"
        if leaf is None:
            if not info.ispkg:
                yield importlib.import_module(name)
        elif info.ispkg and importlib.util.find_spec(f"{name}.{leaf}") is not None:
            yield importlib.import_module(f"{name}.{leaf}")


def _registers(modules: Iterator[ModuleType]) -> list[Callable[[Any], None]]:
    return [m.register for m in modules if hasattr(m, "register")]


def command_registrars(package: str = "engine_app.cli") -> list[Callable[[Any], None]]:
    return _registers(_child_modules(package, None))


def route_registrars(package: str = "engine_app.gateway") -> list[Callable[[Any], None]]:
    return _registers(_child_modules(package, "routes"))


def ui_registrars() -> list[Callable[[Any], None]]:
    if importlib.util.find_spec("engine_app.ui.routes") is None:
        return []
    return _registers(iter([importlib.import_module("engine_app.ui.routes")]))


def _plugins[T](package: str, kind: type[T]) -> dict[str, T]:
    found: dict[str, T] = {}
    for module in _child_modules(package, "plugin"):
        plugin = getattr(module, "PLUGIN", None)
        if not isinstance(plugin, kind):
            raise TypeError(f"{module.__name__} must define PLUGIN as a {kind.__name__}")
        found[module.__name__.split(".")[-2]] = plugin
    return found


def backends(package: str = "engine_app.backends") -> dict[str, BackendPlugin]:
    return _plugins(package, BackendPlugin)


def platforms(package: str = "engine_app.platforms") -> dict[str, PlatformPlugin]:
    return _plugins(package, PlatformPlugin)
