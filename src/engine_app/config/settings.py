"""Loads and saves Settings. Order: defaults, file, environment, command line."""

import math
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import tomlkit
from tomlkit.exceptions import ParseError, TOMLKitError

from engine_app.contracts.enums import ServiceClass
from engine_app.contracts.memory import PoolCapacity
from engine_app.contracts.platform import Platform
from engine_app.contracts.requests import IntakeLimits, Limits, Settings

from .budget import BudgetSetting, check_budget
from .errors import SettingsError
from .private_files import locked
from .secret_text import find_secret

FILE_NAME = "settings.toml"
ENV_PREFIX = "ENGINE_SETTING_"
"""ENGINE_SETTING_PORT, and two underscores for a table: ENGINE_SETTING_LIMITS__MAX_ACTIVE."""

_HIGHEST = 10**9
_LIMITS = [f.name for f in fields(Limits) if f.name != "queue_timeout_s"]
_INTAKE = [f.name for f in fields(IntakeLimits)]
_TABLES = {
    "limits": _LIMITS,
    "queue_timeout_s": [c.value for c in ServiceClass],
    "intake": _INTAKE,
}
_WHOLE: dict[str, tuple[int, int]] = {
    "port": (1, 65535),
    **{f"limits.{name}": (1, _HIGHEST) for name in _LIMITS},
    **{f"intake.{name}": (1, _HIGHEST) for name in _INTAKE},
    "limits.max_padding_percent": (0, 100),
    "limits.comfort_percent": (1, 100),
}
_SECONDS = ["shutdown_grace_s", *(f"queue_timeout_s.{c.value}" for c in ServiceClass)]
_TOP = ["model", "models", "port", "budget", "shutdown_grace_s"]
KEYS = ["model", "models", "budget", *_WHOLE, *_SECONDS]
"""Every setting, with a dot after the table name."""

_NO_SECRETS = "Secrets are never stored in settings. Use `engine key` to manage access."
_SECRET_NAME = re.compile(r"(?:^|[_.-])(?:api_?key|key|token|secret|password)s?$", re.IGNORECASE)

MOST_MODELS = 5
"""`Load.victim_order` has five values, and each model needs its own."""
_HIGHEST_WEIGHT = 1000


@dataclass(frozen=True, slots=True)
class ModelChoice:
    """One of several models that share the budget. The most important one comes first."""

    alias: str
    weight: int = 1
    """Its part of the memory that is left after every model has what it needs at least."""


type Layer = dict[str, Any]
"""Checked values by setting name."""


def settings_path(platform: Platform) -> Path:
    return platform.paths().config / FILE_NAME


def load_settings(
    path: Path,
    pools: Sequence[PoolCapacity],
    *,
    environ: Mapping[str, str] = os.environ,
    overrides: Mapping[str, object] | None = None,
) -> Settings:
    """Raise SettingsError for anything unknown, wrong or missing.

    With several models, Settings.model is the first. load_models returns all of them.
    `pools` are all pools of the machine: Platform.pools() plus ModelBackend.device_pools().
    `overrides` come from the command line, by setting name such as "limits.max_active".
    None means the option was not given.
    """
    values = _values(path, environ, overrides)
    top = {name: values[name] for name in ("port", "shutdown_grace_s") if name in values}
    return Settings(
        **top,
        model=_models(values)[0].alias,
        budget_mib=check_budget(values.get("budget", "auto"), pools),
        limits=_limits(values),
        intake=IntakeLimits(**_part(values, "intake")),
    )


def load_models(
    path: Path,
    *,
    environ: Mapping[str, str] = os.environ,
    overrides: Mapping[str, object] | None = None,
) -> tuple[ModelChoice, ...]:
    """The models to serve, at least one. Needs no memory pools."""
    return _models(_values(path, environ, overrides))


def has_budget(
    path: Path,
    *,
    environ: Mapping[str, str] = os.environ,
    overrides: Mapping[str, object] | None = None,
) -> bool:
    """Whether the user chose a budget. Checking it needs the memory pools, but this does not."""
    return bool(_values(path, environ, overrides).get("budget", "auto") != "auto")


def _values(
    path: Path, environ: Mapping[str, str], overrides: Mapping[str, object] | None
) -> Layer:
    given = {name: value for name, value in (overrides or {}).items() if value is not None}
    values: Layer = {}
    for layer in (
        _file_layer(_read(path), path.name),
        _environment_layer(environ),
        {name: _check(name, value, "command line") for name, value in given.items()},
    ):
        if "model" in layer or "models" in layer:
            # Both answer the same question, so a stronger source replaces either of them.
            values.pop("model", None)
            values.pop("models", None)
        values.update(layer)
    return values


def _models(values: Layer) -> tuple[ModelChoice, ...]:
    if "model" in values:
        return (ModelChoice(values["model"]),)
    if "models" in values:
        found: tuple[ModelChoice, ...] = values["models"]
        return found
    raise SettingsError("No model is chosen. Set `model` or name one on the command line.")


def save_settings(
    platform: Platform,
    path: Path,
    changes: Mapping[str, object],
    pools: Sequence[PoolCapacity],
) -> None:
    """Change some settings in the file and keep its comments. None removes a setting.

    The file is replaced as a whole or not at all.
    """
    if changes.get("models") is not None:
        raise SettingsError(f"The list of models can only be changed in {path.name} itself.")
    checked: Layer = {
        name: None if value is None and name in KEYS else _check(name, value, path.name)
        for name, value in changes.items()
    }
    check_budget(checked.get("budget") or "auto", pools)
    try:
        with locked(platform, path):
            text = _read(path)
            merged = {**_file_layer(text, path.name), **checked}
            wanted = {name: value for name, value in merged.items() if value is not None}
            _limits(wanted)
            changed = _edit(text, checked)
            if _file_layer(changed, path.name) != wanted:
                raise SettingsError(f"{path.name} has an unusual layout. Change it by hand.")
            platform.write_private(path, changed.encode())
    except OSError as error:
        raise SettingsError(
            f"{path.name} cannot be written ({type(error).__name__}). "
            "It must be a normal file, not a link, and no other command may be holding it."
        ) from None


def _read(path: Path) -> str:
    try:
        return path.read_bytes().decode("utf-8-sig")
    except FileNotFoundError:
        return ""
    except UnicodeDecodeError:
        raise SettingsError(f"{path.name} is not UTF-8 text.") from None
    except OSError as error:
        raise SettingsError(f"{path.name} cannot be read ({type(error).__name__}).") from None


def _file_layer(text: str, source: str) -> Layer:
    secret = find_secret(text)
    if secret is not None:
        line = text.count("\n", 0, secret) + 1
        raise SettingsError(f"{source}: line {line} holds a key. {_NO_SECRETS}")
    try:
        document: dict[str, Any] = tomlkit.parse(text).unwrap()
    except ParseError as error:
        # The library quotes the file in its message, so only the position is shown.
        raise SettingsError(f"{source}: line {error.line} is not valid TOML.") from None
    except (TOMLKitError, ValueError):
        raise SettingsError(f"{source} is not valid TOML.") from None
    layer = {}
    for key, value in document.items():
        if key in _TABLES:
            if not isinstance(value, dict):
                raise SettingsError(f"{source}: {key} must be a table.")
            for name, item in value.items():
                if name not in _TABLES[key]:
                    raise _unknown(f"{key}.{name}", source)
                layer[f"{key}.{name}"] = _check(f"{key}.{name}", item, source)
        elif key in _TOP:
            layer[key] = _check(key, value, source)
        else:
            raise _unknown(key, source)
    return _one_choice(layer, source)


def _one_choice(layer: Layer, source: str) -> Layer:
    if "model" in layer and "models" in layer:
        raise SettingsError(f"{source}: set either model or models, not both.")
    return layer


def _environment_layer(environ: Mapping[str, str]) -> Layer:
    known = {ENV_PREFIX + name.upper().replace(".", "__"): name for name in KEYS}
    layer = {}
    for variable, value in environ.items():
        if variable.startswith(ENV_PREFIX):
            if variable not in known:
                raise _unknown(variable, "environment")
            layer[known[variable]] = _check(known[variable], value, "environment")
    return _one_choice(layer, "environment")


def _unknown(name: str, source: str) -> SettingsError:
    if find_secret(name) is not None:
        return SettingsError(f"{source}: a key was used as a setting name. {_NO_SECRETS}")
    advice = f" {_NO_SECRETS}" if _SECRET_NAME.search(name) else ""
    return SettingsError(f"{source}: unknown setting {name!r}.{advice}")


def _check(name: str, value: object, source: str) -> Any:
    """Text is accepted for numbers outside the file, where everything is text."""
    if name not in KEYS:
        raise _unknown(name, source)
    if isinstance(value, str) and find_secret(value) is not None:
        raise SettingsError(f"{source}: {name} holds a key. {_NO_SECRETS}")
    is_text = isinstance(value, str) and source in ("environment", "command line")
    if name == "model":
        if _is_alias(value):
            return value
        raise SettingsError(f"{source}: model must be a model alias.")
    if name == "models":
        return _choices(value, is_text, source)
    if name == "budget":
        return _budget(value, is_text, source)
    if name in _WHOLE:
        low, high = _WHOLE[name]
        number = _whole(value, is_text)
        if number is None or not low <= number <= high:
            raise SettingsError(f"{source}: {name} must be a whole number from {low} to {high}.")
        return number
    seconds = _seconds(value, is_text)
    lowest = 0.0 if name == "shutdown_grace_s" else 0.001
    if seconds is None or not lowest <= seconds <= _HIGHEST:
        raise SettingsError(f"{source}: {name} must be a number of seconds, at least {lowest:g}.")
    return seconds


def _is_alias(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[!-~]{1,128}", value) is not None


def _choices(value: object, is_text: bool, source: str) -> tuple[ModelChoice, ...]:
    """A list of tables, or text such as "coder=3,small=1"."""
    if is_text and isinstance(value, str):
        pairs = [part.strip().partition("=") for part in value.split(",")]
        value = [
            {"alias": alias, **({"weight": weight} if equals else {})}
            for alias, equals, weight in pairs
        ]
    if not isinstance(value, list) or not 1 <= len(value) <= MOST_MODELS:
        raise SettingsError(f"{source}: models must be a list of 1 to {MOST_MODELS} models.")
    choices = []
    for item in value:
        if not isinstance(item, Mapping):
            raise SettingsError(f"{source}: every entry of models must be a table.")
        for key in item:
            if key not in ("alias", "weight"):
                raise _unknown(f"models.{key}", source)
        alias, weight = item.get("alias"), _whole(item.get("weight", 1), is_text)
        if isinstance(alias, str) and find_secret(alias) is not None:
            raise SettingsError(f"{source}: models holds a key. {_NO_SECRETS}")
        if not isinstance(alias, str) or not _is_alias(alias):
            raise SettingsError(f"{source}: every entry of models needs a model alias.")
        if weight is None or not 1 <= weight <= _HIGHEST_WEIGHT:
            raise SettingsError(
                f"{source}: models.weight must be a whole number from 1 to {_HIGHEST_WEIGHT}."
            )
        choices.append(ModelChoice(alias, weight))
    if len({choice.alias for choice in choices}) != len(choices):
        raise SettingsError(f"{source}: models names a model twice.")
    return tuple(choices)


def _budget(value: object, is_text: bool, source: str) -> BudgetSetting:
    if value == "auto":
        return "auto"
    if isinstance(value, str) and is_text and "=" in value:
        pairs = [part.partition("=") for part in value.split(",")]
        value = {pool.strip(): size.strip() for pool, _, size in pairs}
        if len(value) != len(pairs):
            raise SettingsError(f"{source}: budget names a pool twice.")
    if isinstance(value, Mapping):
        sizes = {str(pool): _whole(size, is_text) for pool, size in value.items()}
        whole = {pool: size for pool, size in sizes.items() if size is not None}
        if whole and len(whole) == len(sizes):
            return whole
    size = _whole(value, is_text)
    if size is not None:
        return size
    raise SettingsError(f'{source}: budget must be "auto", whole MiB, or whole MiB for each pool.')


def _whole(value: object, is_text: bool) -> int | None:
    if is_text and isinstance(value, str) and re.fullmatch(r"-?[0-9]{1,18}", value):
        return int(value)
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _seconds(value: object, is_text: bool) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float | str):
        return None
    if isinstance(value, str) and not is_text:
        return None
    try:
        number = float(value)
    except (ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _limits(values: Layer) -> Limits:
    timeouts = {**Limits().queue_timeout_s}
    for service_class in ServiceClass:
        name = f"queue_timeout_s.{service_class.value}"
        timeouts[service_class] = values.get(name, timeouts[service_class])
    limits = Limits(**_part(values, "limits"), queue_timeout_s=timeouts)
    if limits.constrained_chunk_tokens > limits.chunk_tokens:
        raise SettingsError(
            f"limits.constrained_chunk_tokens ({limits.constrained_chunk_tokens}) must not be "
            f"larger than limits.chunk_tokens ({limits.chunk_tokens})."
        )
    return limits


def _part(values: Layer, table: str) -> Layer:
    start = f"{table}."
    return {name.removeprefix(start): v for name, v in values.items() if name.startswith(start)}


def _edit(text: str, changes: Mapping[str, Any]) -> str:
    document: Any = tomlkit.parse(text)
    for name, value in changes.items():
        table, _, key = name.rpartition(".")
        if table and table not in document:
            if value is None:
                continue
            document[table] = tomlkit.table()
        target = document[table] if table else document
        if value is None:
            target.pop(key, None)
        elif isinstance(value, Mapping):
            target.pop(key, None)  # So that a [budget] table is not merged with the new one.
            inline = tomlkit.inline_table()
            inline.update(value)
            target[key] = inline
        else:
            target[key] = value
    return tomlkit.dumps(document)
