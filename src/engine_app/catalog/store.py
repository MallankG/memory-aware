"""Installed models on disk.

    <models>/coder-7b.mlx/            one verified model and its manifest
    <models>/.work/coder-7b.mlx.partial/   a download that is not finished
    <models>/.work/coder-7b.mlx.removed/   being deleted
    <models>/.work/coder-7b.mlx.lock       held by pull and remove

A model appears in <models> by one rename, after every file was verified. The manifest records
size and modification time of each file. `resolve` compares those instead of reading gigabytes.
"""

import errno
import json
import os
import shutil
import stat
import sys
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from filelock import FileLock, Timeout

from engine_app.contracts.errors import ApiError, ErrorCode
from engine_app.contracts.requests import ModelProfile, ModelRef

from .download import OpenUrl, fetch, flush_to_disk, has_digest, open_https
from .entries import PART, Artifact, ModelEntry, builtin_models
from .errors import CatalogError

MANIFEST = ".engine-manifest.json"
_MANIFEST_LIMIT = 1024 * 1024
_FREE_MARGIN = 64 * 1024 * 1024
# File managers add these by themselves. Anything else that is unexpected could be loaded.
_HARMLESS = {".DS_Store", "Thumbs.db", "desktop.ini"}

type State = Literal["missing", "ready", "damaged"]
type Progress = Callable[[int, int], None]
"""Gets bytes done and bytes in total."""


@dataclass(frozen=True, slots=True)
class Installed:
    alias: str
    backend: str
    size: int
    ready: bool


@dataclass(frozen=True, slots=True)
class _Copy:
    """One model for one backend, and where it lives."""

    alias: str
    backend: str
    artifact: Artifact
    folder: Path
    partial: Path
    removed: Path
    lock: Path


class ModelCatalog:
    """The `Catalog` of the service. Only `pull` uses the network."""

    def __init__(
        self,
        models: Path,
        entries: Sequence[ModelEntry] | None = None,
        open_url: OpenUrl = open_https,
    ) -> None:
        self._models = models
        self._work = models / ".work"
        self.entries = tuple(builtin_models() if entries is None else entries)
        self._by_name = {n: e for e in self.entries for n in (e.alias, *e.other_names)}
        self._open_url = open_url

    # Catalog

    def profile(self, alias: str) -> ModelProfile:
        return self._entry(alias).profile

    def resolve(self, alias: str, backend: str) -> ModelRef:
        copy = self._copy(self._entry(alias), backend)
        state = self._state(copy)
        if state != "ready":
            why = "is not installed" if state == "missing" else "has changed or is out of date"
            raise ApiError(
                ErrorCode.MODEL_NOT_FOUND,
                f"The {backend} copy of {copy.alias} {why}. "
                f"Run: engine pull {copy.alias} --backend {backend}",
                param="model",
            )
        artifact = copy.artifact
        path = copy.folder / artifact.entry if artifact.entry else copy.folder
        return ModelRef(alias, backend, path.absolute(), artifact.revision)

    # Commands

    def installed(self) -> list[Installed]:
        found = []
        for entry in self.entries:
            for backend, artifact in entry.artifacts.items():
                state = self._state(self._copy(entry, backend))
                if state != "missing":
                    found.append(Installed(entry.alias, backend, artifact.size, state == "ready"))
        return found

    def pull(
        self,
        alias: str,
        backend: str,
        progress: Progress = lambda done, total: None,
        waiting: Callable[[], None] = lambda: None,
    ) -> ModelRef:
        """Install a model, or check an installed copy in full and repair it.

        `waiting` is called once if another process is busy with the same model.
        """
        copy = self._copy(self._entry(alias), backend)
        with _readable_errors():
            self._models.mkdir(mode=0o700, parents=True, exist_ok=True)
            with self._locked(copy, waiting):
                _delete(copy.removed)
                if not self._verified(copy, progress):
                    self._download(copy, progress)
        return self.resolve(alias, backend)

    def remove(self, alias: str, backend: str | None = None) -> list[str]:
        """Delete the installed copies and unfinished downloads. Returns their backends."""
        entry = self._entry(alias)
        removed = []
        for name in [backend] if backend else list(entry.artifacts):
            copy = self._copy(entry, name)
            if not any(os.path.lexists(p) for p in (copy.folder, copy.partial, copy.removed)):
                continue
            with _readable_errors(), self._locked(copy, None):
                _delete(copy.removed)
                _refuse_link(copy.folder)
                if copy.folder.exists():
                    # Renaming first means that a half-deleted model is never visible.
                    _rename(copy.folder, copy.removed)
                _delete(copy.partial)
                _delete(copy.removed)
            removed.append(name)
        return removed

    # Internals

    def _entry(self, alias: str) -> ModelEntry:
        entry = self._by_name.get(alias)
        if entry is None:
            raise ApiError(
                ErrorCode.MODEL_NOT_FOUND, "This model is not in the catalog.", param="model"
            )
        return entry

    def _copy(self, entry: ModelEntry, backend: str) -> _Copy:
        artifact = entry.artifacts.get(backend)
        if artifact is None:
            raise ApiError(
                ErrorCode.MODEL_NOT_FOUND,
                f"The catalog has no files of {entry.alias} for this backend.",
                param="model",
            )
        key = f"{entry.alias}.{backend}"
        return _Copy(
            entry.alias,
            backend,
            artifact,
            folder=self._models / key,
            partial=self._work / f"{key}.partial",
            removed=self._work / f"{key}.removed",
            lock=self._work / f"{key}.lock",
        )

    def _state(self, copy: _Copy) -> State:
        if not os.path.lexists(copy.folder):
            return "missing"
        try:
            if _is_link(copy.folder):
                return "damaged"
            names = {entry.name for entry in os.scandir(copy.folder)} - _HARMLESS
            if names != {MANIFEST, *(file.name for file in copy.artifact.files)}:
                return "damaged"
            manifest = copy.folder / MANIFEST
            info = manifest.lstat()
            if not stat.S_ISREG(info.st_mode) or info.st_size > _MANIFEST_LIMIT:
                return "damaged"
            recorded = json.loads(manifest.read_bytes())
            return "ready" if recorded == _describe(copy, copy.folder) else "damaged"
        except (OSError, ValueError, RecursionError):
            return "damaged"

    def _verified(self, copy: _Copy, progress: Progress) -> bool:
        """Check an installed copy byte by byte."""
        if self._state(copy) != "ready":
            return False
        report = _Report(copy.artifact.size, progress)
        return all(
            has_digest(copy.folder / file.name, file, report.file(file.size))
            for file in copy.artifact.files
        )

    @contextmanager
    def _locked(self, copy: _Copy, waiting: Callable[[], None] | None) -> Iterator[None]:
        self._work.mkdir(mode=0o700, parents=True, exist_ok=True)
        _refuse_link(self._work)
        _refuse_link(copy.lock)
        lock = FileLock(copy.lock)
        try:
            lock.acquire(timeout=0)
        except Timeout:
            if waiting is None:
                raise CatalogError(f"{copy.alias} is being downloaded or removed now.") from None
            waiting()
            lock.acquire()
        try:
            yield
        finally:
            lock.release()

    def _download(self, copy: _Copy, progress: Progress) -> None:
        artifact, partial = copy.artifact, copy.partial
        _refuse_link(copy.folder)
        if copy.folder.exists():  # Damaged or out of date. Its good files are used again.
            _delete(partial)
            _rename(copy.folder, partial)
        _refuse_link(partial)
        partial.mkdir(mode=0o700, exist_ok=True)
        wanted = {file.name for file in artifact.files}
        for path in list(partial.iterdir()):
            known = path.name.removesuffix(PART) in wanted
            if not known or _is_link(path) or not stat.S_ISREG(path.lstat().st_mode):
                _delete(path, links=True)

        report = _Report(artifact.size, progress)
        missing = []
        for file in artifact.files:
            path = partial / file.name
            if path.exists() and has_digest(path, file, report.peek):
                report.file(file.size)(file.size)
                (partial / (file.name + PART)).unlink(missing_ok=True)
            else:
                path.unlink(missing_ok=True)
                missing.append(file)
        self._check_space(partial, sum(f.size - _size(partial / (f.name + PART)) for f in missing))
        base = f"https://huggingface.co/{artifact.repository}/resolve/{artifact.revision}"
        for file in missing:
            part = partial / (file.name + PART)
            fetch(self._open_url, f"{base}/{file.name}", file, part, report.file(file.size))
            _rename(part, partial / file.name)

        with (partial / MANIFEST).open("x", encoding="utf-8") as out:
            json.dump(_describe(copy, partial), out, indent=1)
            flush_to_disk(out)
        _flush_folder(partial)
        _rename(partial, copy.folder)
        _flush_folder(self._models)

    def _check_space(self, folder: Path, needed: int) -> None:
        free = shutil.disk_usage(folder).free
        if needed > 0 and free < needed + _FREE_MARGIN:
            raise CatalogError(
                f"Not enough free disk space. The download needs {_mib(needed + _FREE_MARGIN)} "
                f"and {_mib(free)} is free."
            )


class _Report:
    """Adds the progress of single files up to one number."""

    def __init__(self, total: int, progress: Progress) -> None:
        self._total, self._progress, self._before = total, progress, 0

    def file(self, size: int) -> Callable[[int], None]:
        before = self._before
        self._before += size
        return lambda done: self._progress(before + done, self._total)

    def peek(self, done: int) -> None:
        """Progress on a file that may still turn out to be bad."""
        self._progress(self._before + done, self._total)


def _describe(copy: _Copy, folder: Path) -> dict[str, object]:
    """The manifest that fits the files in `folder` now. OSError if one is not as expected."""
    files = {}
    for file in copy.artifact.files:
        info = (folder / file.name).lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_size != file.size:
            raise OSError("not the expected file")
        files[file.name] = {
            "size": file.size,
            "sha256": file.sha256,
            "mtime_ns": info.st_mtime_ns,
        }
    return {
        "format": 1,
        "alias": copy.alias,
        "backend": copy.backend,
        "repository": copy.artifact.repository,
        "revision": copy.artifact.revision,
        "files": files,
    }


def _size(path: Path) -> int:
    return path.stat().st_size if path.exists() else 0


def _mib(size: int) -> str:
    return f"{size / 1024**2:,.0f} MiB"


def _is_link(path: Path) -> bool:
    return path.is_symlink() or path.is_junction()


def _refuse_link(path: Path) -> None:
    if _is_link(path):
        raise CatalogError("The models folder contains a link where a model belongs. Remove it.")


def _delete(path: Path, links: bool = False) -> None:
    """Delete a file or folder below the work folder. Never follows a link."""
    if _is_link(path):
        if not links:
            _refuse_link(path)
        if path.is_junction():
            path.rmdir()
        else:
            path.unlink()
    elif path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink(missing_ok=True)


def _rename(source: Path, target: Path) -> None:
    attempts = 20 if sys.platform == "win32" else 1
    for attempt in range(1, attempts + 1):
        try:
            source.rename(target)
            return
        except PermissionError:
            # Windows virus scanners hold new files open for a moment.
            if attempt == attempts:
                raise
            time.sleep(0.1)


def _flush_folder(folder: Path) -> None:
    """Make new names in a folder durable. Windows has no such call."""
    if sys.platform != "win32":
        handle = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(handle)
        finally:
            os.close(handle)


@contextmanager
def _readable_errors() -> Iterator[None]:
    """OSError text contains private paths, so it is replaced."""
    try:
        yield
    except OSError as error:
        if error.errno in (errno.ENOSPC, errno.EDQUOT):
            message = (
                "The disk is full. Free some space and run the same command again, "
                "or use engine remove to delete the unfinished download."
            )
        elif isinstance(error, PermissionError):
            message = "The files could not be changed. The model may be in use by a program."
        else:
            message = f"The files could not be changed: {error.strerror or 'unknown reason'}."
        raise CatalogError(message) from None
