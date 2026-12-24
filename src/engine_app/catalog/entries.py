"""The list of known models, read from models.toml and checked."""

import re
import sys
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from importlib import resources
from typing import Any

from engine_app.contracts.requests import ModelProfile, Sampling

# One path component that means the same on every system. This leaves out separators, drive
# letters, Windows streams, hidden files and "..".
_NAME = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9_-])?")
_RESERVED = re.compile(r"(?:con|prn|aux|nul|com[0-9]|lpt[0-9])(?:\..*)?", re.IGNORECASE)
_BACKEND = re.compile(r"[a-z]+")
_REVISION = re.compile(r"[0-9a-f]{40}")
_SHA256 = re.compile(r"[0-9a-f]{64}")
PART = ".part"


@dataclass(frozen=True, slots=True)
class CatalogFile:
    name: str
    size: int
    sha256: str

    def __post_init__(self) -> None:
        check_name(self.name)
        if self.name.lower().endswith(PART):
            raise ValueError(f"file names may not end in {PART}: {self.name!r}")
        if type(self.size) is not int or self.size < 1:
            raise ValueError(f"{self.name} needs a size")
        if not _SHA256.fullmatch(self.sha256):
            raise ValueError(f"{self.name} needs a SHA-256 value")


@dataclass(frozen=True, slots=True)
class Artifact:
    """The files of one model for one backend."""

    repository: str
    revision: str
    format: str
    license: str
    license_url: str
    files: tuple[CatalogFile, ...]
    entry: str | None = None
    """The file a backend opens. None if it takes the whole folder."""

    def __post_init__(self) -> None:
        owner, _, name = self.repository.partition("/")
        check_name(owner)
        check_name(name)
        if not _REVISION.fullmatch(self.revision):
            raise ValueError("a revision must be a full commit hash, not a branch")
        names = {file.name for file in self.files}
        # Two names that differ only in case are one file on macOS and Windows.
        if not names or len({name.lower() for name in names}) != len(self.files):
            raise ValueError("an artifact needs files with different names")
        if self.entry is not None and self.entry not in names:
            raise ValueError("the entry must be one of the files")

    @property
    def size(self) -> int:
        return sum(file.size for file in self.files)


@dataclass(frozen=True, slots=True)
class ModelEntry:
    alias: str
    title: str
    profile: ModelProfile
    artifacts: Mapping[str, Artifact]
    """By backend."""
    other_names: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in (self.alias, *self.other_names):
            check_name(name)
            if name != name.lower():
                raise ValueError(f"aliases are lower case: {name!r}")
        for backend in self.artifacts:
            if not _BACKEND.fullmatch(backend):
                raise ValueError(f"not a backend name: {backend!r}")


def check_name(name: str) -> None:
    if not _NAME.fullmatch(name) or _RESERVED.fullmatch(name):
        raise ValueError(f"unsafe name in the catalog: {name!r}")


def parse_models(text: str) -> tuple[ModelEntry, ...]:
    """Raise ValueError, KeyError or TypeError for a file that is not a valid catalog."""
    models = tuple(_model(dict(raw)) for raw in tomllib.loads(text)["models"])
    names = [name for model in models for name in (model.alias, *model.other_names)]
    if len(set(names)) != len(names):
        raise ValueError("two models share an alias")
    return models


def _model(raw: dict[str, Any]) -> ModelEntry:
    profile = ModelProfile(
        max_output_tokens=raw.pop("max_output_tokens"),
        default_output_tokens=raw.pop("default_output_tokens"),
        sampling=Sampling(temperature=raw.pop("temperature"), top_p=raw.pop("top_p")),
    )
    artifacts = {
        backend: Artifact(**{**values, "files": tuple(CatalogFile(**f) for f in values["files"])})
        for backend, values in raw.pop("artifacts").items()
    }
    names = tuple(raw.pop("other_names", ()))
    return ModelEntry(**raw, profile=profile, artifacts=artifacts, other_names=names)


def builtin_models() -> tuple[ModelEntry, ...]:
    text = resources.files(__package__).joinpath("models.toml").read_text(encoding="utf-8")
    return parse_models(text)


def default_backend(system: str = sys.platform) -> str:
    """The backend PRD section 4 names for this operating system."""
    return "mlx" if system == "darwin" else "llamacpp"
