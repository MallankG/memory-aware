"""Lossless JSON for contract dataclasses, used to save and replay snapshots."""

from typing import Any

from pydantic import TypeAdapter

_ADAPTERS: dict[type[Any], TypeAdapter[Any]] = {}


def _adapter(kind: type[Any]) -> TypeAdapter[Any]:
    if kind not in _ADAPTERS:
        _ADAPTERS[kind] = TypeAdapter(kind)
    return _ADAPTERS[kind]


def to_json(value: object) -> bytes:
    return _adapter(type(value)).dump_json(value)


def from_json[T](kind: type[T], data: bytes) -> T:
    result: T = _adapter(kind).validate_json(data)
    return result
