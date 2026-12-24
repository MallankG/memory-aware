"""Where measured memory tables are kept, one private file per model.

`engine calibrate` writes them and the worker reads them. A table only counts on the machine,
device, model revision and library versions it was measured with, so all of these are in its
source text, and the text must match exactly.
"""

import hashlib
import importlib.metadata
import platform as system
import re
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path

from engine_app.contracts.platform import Platform
from engine_app.contracts.requests import ModelRef
from engine_app.memory import CalibrationTable

UNKNOWN = "unknown"
_MLX = ("mlx", "mlx-lm")
LIBRARIES: Mapping[str, tuple[str, ...]] = {"mlx": _MLX, "llamacpp": ("llama-cpp-python",)}
"""Packages whose version changes how much memory a backend uses."""


def calibration_source(model: ModelRef, device: str) -> str:
    """The facts a table depends on. `device` is what the backend's probe reported."""
    names = LIBRARIES.get(model.backend, _MLX)
    libraries = ", ".join(f"{name} {version}" for name in names if (version := _version(name)))
    machine, processor = _machine()
    return (
        f"measured on {machine}, {processor}, {device or 'default device'}; "
        f"{model.backend} backend, {libraries}; model revision {model.revision}"
    )


class CalibrationStore:
    def __init__(self, platform: Platform) -> None:
        self._platform = platform

    def path(self, model: ModelRef) -> Path:
        """Two models never share a file, even if their names differ only in odd characters."""
        digest = hashlib.sha256(f"{model.backend}\n{model.alias}".encode()).hexdigest()[:8]
        name = re.sub(r"[^A-Za-z0-9._-]", "_", model.alias)[:64]
        return self._platform.paths().data / "calibration" / f"{name}-{model.backend}-{digest}.json"

    def read(self, model: ModelRef) -> CalibrationTable | None:
        """The stored table, for any source. None if there is none or it cannot be used."""
        try:
            return CalibrationTable.from_json(self.path(model).read_bytes())
        except (OSError, ValueError):
            return None

    def find(self, model: ModelRef, source: str) -> CalibrationTable | None:
        """The stored table if it has measurements and was made under exactly these facts."""
        table = self.read(model)
        return table if table is not None and table.points and table.source == source else None

    def write(self, model: ModelRef, table: CalibrationTable) -> None:
        self._platform.write_private(self.path(model), table.to_json())


def _version(package: str) -> str | None:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def _machine() -> tuple[str, str]:
    """Model and processor. Never a host name."""
    if sys.platform == "darwin":
        return _sysctl("hw.model"), _sysctl("machdep.cpu.brand_string")
    if sys.platform == "linux":
        found = re.search(r"^model name\s*:\s*(.+)$", _read("/proc/cpuinfo"), re.MULTILINE)
        product = _read("/sys/class/dmi/id/product_name").strip()
        return product or UNKNOWN, found[1] if found else UNKNOWN
    return UNKNOWN, system.processor() or UNKNOWN


def _read(path: str) -> str:
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _sysctl(name: str) -> str:
    try:
        done = subprocess.run(  # noqa: S603 - fixed names only
            ["/usr/sbin/sysctl", "-n", name], capture_output=True, text=True, timeout=5, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return UNKNOWN
    return done.stdout.strip() or UNKNOWN
