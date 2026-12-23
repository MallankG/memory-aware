"""Reads result format 1, described in README.md, into the types in records.py.

The report format of WP-05 was not known when this was written. An adapter for it only has to
build a ResultSet. The evaluator does not change.
"""

import json
from collections.abc import Mapping
from datetime import datetime
from enum import StrEnum
from pathlib import Path

from engine_app.contracts.enums import RequestState, ServiceClass

from .records import (
    Environment,
    Manifest,
    RequestRecord,
    ResultSet,
    Run,
    RunStatus,
    System,
    Trace,
)

FORMAT = 1
REQUIRED_VERSIONS = frozenset({"engine", "mlx", "mlx_lm", "python"})


class RecordError(ValueError):
    """A record that does not follow the format."""


class _Fields:
    """Checked access to one JSON object. Every field must be present, even when null."""

    def __init__(self, value: object, where: str) -> None:
        if not isinstance(value, dict):
            raise RecordError(f"{where} must be an object")
        self._values: Mapping[str, object] = value
        self._where = where

    def error(self, name: str, rule: str) -> RecordError:
        return RecordError(f"{self._where}: {name} {rule}")

    def raw(self, name: str) -> object:
        if name not in self._values:
            raise self.error(name, "is missing")
        return self._values[name]

    def text(self, name: str) -> str:
        value = self.raw(name)
        if not isinstance(value, str) or not value.strip():
            raise self.error(name, "must be non-empty text")
        return value

    def whole(self, name: str, minimum: int = 0) -> int:
        value = self.raw(name)
        if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
            raise self.error(name, f"must be a whole number of at least {minimum}")
        return value

    def optional_whole(self, name: str, minimum: int = 0) -> int | None:
        return None if self.raw(name) is None else self.whole(name, minimum)

    def flag(self, name: str) -> bool:
        value = self.raw(name)
        if not isinstance(value, bool):
            raise self.error(name, "must be true or false")
        return value

    def choice[E: StrEnum](self, name: str, kind: type[E]) -> E:
        value = self.text(name)
        try:
            return kind(value)
        except ValueError:
            allowed = ", ".join(kind)
            raise self.error(name, f"must be one of: {allowed}") from None

    def time(self, name: str) -> datetime:
        try:
            value = datetime.fromisoformat(self.text(name))
        except ValueError:
            raise self.error(name, "must be an ISO 8601 time") from None
        if value.utcoffset() is None:
            raise self.error(name, "must include a UTC offset")
        return value

    def format(self) -> None:
        if self.whole("format") != FORMAT:
            raise self.error("format", f"must be {FORMAT}")


def _request(value: object, where: str) -> RequestRecord:
    fields = _Fields(value, where)
    record = RequestRecord(
        id=fields.text("id"),
        service_class=fields.choice("class", ServiceClass),
        review=fields.flag("review"),
        arrival_us=fields.whole("arrival_us"),
        prompt_tokens=fields.whole("prompt_tokens", 1),
        max_output_tokens=fields.whole("max_output_tokens", 1),
        outcome=fields.choice("outcome", RequestState),
        first_text_us=fields.optional_whole("first_text_us"),
        end_us=fields.whole("end_us"),
        output_tokens=fields.whole("output_tokens"),
    )
    if not record.outcome.is_final:
        raise fields.error("outcome", "must be a final state")
    if record.end_us < record.arrival_us:
        raise fields.error("end_us", "is before arrival_us")
    first = record.first_text_us
    if first is not None and not record.arrival_us <= first <= record.end_us:
        raise fields.error("first_text_us", "must be between arrival_us and end_us")
    return record


def _environment(value: object, where: str) -> Environment:
    fields = _Fields(value, where)
    names = fields.raw("versions")
    versions = _Fields(names, f"{where}: versions")
    assert isinstance(names, dict)
    return Environment(
        machine=fields.text("machine"),
        memory_bytes=fields.whole("memory_bytes", 1),
        os=fields.text("os"),
        power_mode=fields.text("power_mode"),
        versions=tuple(
            (name, versions.text(name)) for name in sorted(REQUIRED_VERSIONS | set(names))
        ),
    )


def parse_run(value: object, source: str) -> Run:
    fields = _Fields(value, source)
    fields.format()
    items = fields.raw("requests")
    if not isinstance(items, list):
        raise fields.error("requests", "must be a list")
    requests = tuple(
        _request(item, f"{source}: requests[{index}]") for index, item in enumerate(items)
    )
    if len({request.id for request in requests}) != len(requests):
        raise fields.error("requests", "contains the same id twice")
    status = fields.choice("status", RunStatus)
    reason = "" if status is RunStatus.COMPLETED else fields.text("status_reason")
    return Run(
        source=source,
        trace=fields.choice("trace", Trace),
        pair=fields.whole("pair", 1),
        system=fields.choice("system", System),
        status=status,
        status_reason=reason,
        started_at=fields.time("started_at"),
        environment=_environment(fields.raw("environment"), f"{source}: environment"),
        model=fields.text("model"),
        budget_bytes=fields.optional_whole("budget_bytes", 1),
        planned_requests=fields.whole("planned_requests", 1),
        peak_gpu_bytes=fields.optional_whole("peak_gpu_bytes", 1),
        allocation_failures=fields.optional_whole("allocation_failures"),
        requests=requests,
    )


def parse_manifest(value: object, source: str) -> Manifest:
    fields = _Fields(value, source)
    fields.format()
    confirmed = fields.raw("limit_confirmed_by") is not None
    return Manifest(
        reference_machine=fields.text("reference_machine"),
        default_model=fields.text("default_model"),
        first_text_limit_us=fields.whole("first_text_limit_us", 1),
        limit_confirmed_by=fields.text("limit_confirmed_by") if confirmed else None,
        limit_confirmed_at=fields.time("limit_confirmed_at") if confirmed else None,
    )


def _load(path: Path) -> object:
    value: object = json.loads(path.read_text(encoding="utf-8"))
    return value


def read_result_set(folder: Path) -> ResultSet:
    """Read manifest.json and runs/*.json. Problems are reported, never skipped silently."""
    problems: list[str] = []
    manifest: Manifest | None = None
    runs: list[Run] = []
    try:
        manifest = parse_manifest(_load(folder / "manifest.json"), "manifest.json")
    except FileNotFoundError:
        problems.append("manifest.json is missing")
    except (OSError, ValueError, RecursionError) as error:
        problems.append(f"manifest.json cannot be read: {error}")
    for path in sorted((folder / "runs").glob("*")):
        source = f"runs/{path.name}"
        if path.name.startswith("."):
            continue  # Finder and editors leave hidden files behind.
        if path.suffix != ".json":
            problems.append(f"{source} is not a .json run record")
            continue
        try:
            runs.append(parse_run(_load(path), source))
        except (OSError, ValueError, RecursionError) as error:
            problems.append(f"{source} cannot be read: {error}")
    if not runs:
        problems.append("no readable run records in runs/")
    return ResultSet(manifest=manifest, runs=tuple(runs), problems=tuple(problems))
