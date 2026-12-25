"""The owner's record of the two real clients of gate G2: `<out>/clients.toml`.

It is not in the repository, because it is a note about one computer.
"""

import json
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from ..environment import code_version, machine, same_program
from .part import write_atomically

FILE = "clients.toml"
KINDS = {"editor_extension": "editor extension", "chat_app": "chat app"}
FIELDS = ("name", "version", "date", "worked", "note")


@dataclass(frozen=True, slots=True)
class Client:
    name: str
    version: str
    tried: date
    worked: bool
    note: str = ""

    def __str__(self) -> str:
        text = f"{self.name} {self.version}, {'worked' if self.worked else 'did not work'}"
        return f"{text}, {self.tried}{f'. {self.note}' if self.note else ''}"


class WrongRecord(ValueError):
    """The record cannot be used. The message says what to change."""


def write_template(out: Path) -> None:
    """Never replaces a file that is there."""
    file = out / FILE
    if file.exists():
        return
    lines = [
        "# Try one editor extension and one chat app with the running service, then fill this in.",
        "# docs/guide/final-test.md has the steps. worked is yes or no, date is like 2000-01-31.",
        "",
        "# Written by the final test. The record counts only for this code and this machine.",
        *(f"{name} = {json.dumps(value, ensure_ascii=False)}" for name, value in _here().items()),
    ]
    for kind in KINDS:
        lines += ["", f"[{kind}]", *(f'{field} = ""' for field in FIELDS)]
    write_atomically(file, "\n".join(lines) + "\n")


def read_clients(out: Path) -> dict[str, Client]:
    """The clients that were tried, by kind. Raises WrongRecord."""
    try:
        data = tomllib.loads((out / FILE).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as error:
        raise WrongRecord(f"{FILE} cannot be read: {error}.") from error
    if unknown := sorted(data.keys() - KINDS.keys() - _here().keys()):
        raise WrongRecord(f"{FILE} has an unknown entry: {unknown[0]}.")
    found = {kind: client for kind in KINDS if (client := _client(kind, data.get(kind, {})))}
    if found:
        for name, value in _here().items():
            saved = str(data.get(name))
            if saved != value and not (name == "commit" and same_program(saved, value)):
                raise WrongRecord(
                    f"{FILE} is for another {name}. Rename it, start the final test again to get a "
                    "new file, and try both clients with this code on this machine."
                )
    return found


def _here() -> dict[str, str]:
    m = machine()
    return {"commit": code_version(), "machine": f"{m.model}, {m.system} {m.system_version}"}


def _client(kind: str, table: object) -> Client | None:
    """None if nothing is filled in yet."""
    if not isinstance(table, Mapping):
        raise WrongRecord(f"{FILE}: {kind} must be a section, [{kind}].")
    if unknown := sorted(table.keys() - set(FIELDS)):
        raise WrongRecord(f"{FILE}, [{kind}]: unknown field {unknown[0]}.")
    # A date may also be written without quotes.
    values = {field: str(table.get(field, "")).strip() for field in FIELDS}
    if not any(values.values()):
        return None
    if empty := [field for field in FIELDS if field != "note" and not values[field]]:
        raise WrongRecord(f"{FILE}, [{kind}]: {empty[0]} is missing.")
    if values["worked"] not in ("yes", "no"):
        raise WrongRecord(f'{FILE}, [{kind}]: worked must be "yes" or "no".')
    try:
        tried = date.fromisoformat(values["date"])
    except ValueError:
        raise WrongRecord(f"{FILE}, [{kind}]: date must look like 2000-01-31.") from None
    worked = values["worked"] == "yes"
    return Client(values["name"], values["version"], tried, worked, values["note"])
