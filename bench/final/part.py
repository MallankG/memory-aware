"""What every part of the final test returns, and the file it becomes.

A part is a module in this folder with

    def run(out: Path, *, quick: bool) -> PartResult

It keeps raw data in `out / name /`. It does not write its own result file, the runner does that.

The report collects `measurements["not_tested"]`, a list of sentences, from every part. Use it for
gaps that remain although the part passed.
"""

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from engine_app.contracts.codec import from_json, to_json

from ..environment import Machine, machine, same_program

type Status = Literal["passed", "failed", "not_tested"]


@dataclass(frozen=True, slots=True)
class PartResult:
    name: str
    status: Status
    """A quick run of a gate is always "not_tested"."""
    reason: str
    """One plain sentence. Required for every status. Never a prompt, key or path."""
    measurements: Mapping[str, object] = field(default_factory=dict)
    """Values that JSON can hold."""
    machine: Machine = field(default_factory=machine)


def result_path(out: Path, name: str) -> Path:
    return out / f"{name}.json"


def write_atomically(path: Path, text: str) -> None:
    """A reader sees the old file or the new one, never a half, also after a power cut."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f"{path.name}.part")
    with part.open("w", encoding="utf-8") as file:
        file.write(text)
        file.flush()
        os.fsync(file.fileno())
    part.replace(path)


def save(result: PartResult, out: Path, key: str = "") -> Path:
    """Write `<out>/<name>.json`. `key` says for which commit, machine and settings it holds."""
    data = {**json.loads(to_json(result)), "key": key}
    path = result_path(out, result.name)
    write_atomically(path, json.dumps(data, indent=1, sort_keys=True) + "\n")
    return path


def counts(saved: object, key: str) -> bool:
    """Whether something saved under one key is still true under another.

    A key is the commit, a space, and a digest of everything else. Commits that hold the same
    program are equal, so a change of a test or a document throws nothing away.
    """
    if not isinstance(saved, str) or saved == key:
        return saved == key
    old, _, facts = saved.partition(" ")
    new, _, wanted = key.partition(" ")
    return bool(facts) and facts == wanted and same_program(old, new)


def load(out: Path, name: str, key: str = "") -> PartResult | None:
    """The saved result, or None if there is none that is readable and has this key."""
    try:
        text = result_path(out, name).read_bytes()
        if not counts(json.loads(text).get("key"), key):
            return None
        return from_json(PartResult, text)
    except (OSError, ValueError, AttributeError):
        return None
