"""Where measured memory tables are kept, one private file per model.

`engine calibrate` writes them and the worker reads them. A table only counts on the machine,
device, model revision and library versions it was measured with, so all of these are in its
source text, and the text must match exactly.
"""

import hashlib
import re
from collections.abc import Mapping
from pathlib import Path

from engine_app.contracts.backend import Availability
from engine_app.contracts.platform import Platform
from engine_app.contracts.requests import ModelRef
from engine_app.memory import CalibrationTable
from engine_app.platforms.common.machine import machine

LIBRARIES: Mapping[str, tuple[str, ...]] = {
    "mlx": ("mlx", "mlx-lm"),
    "llamacpp": ("llama-cpp-python",),
}
"""Packages whose version changes how much memory a backend uses."""


def device_of(probe: Availability) -> str:
    """What the backend says about its device, for `calibration_source`."""
    return probe.device or probe.reason


def calibration_source(model: ModelRef, device: str) -> str:
    """The facts a table depends on. `device` comes from `device_of`."""
    m = machine()
    versions = [
        f"{name} {m.packages[name]}"
        for name in LIBRARIES.get(model.backend, ())
        if name in m.packages
    ]
    return (
        f"measured on {m.model}, {m.processor}, {device or 'default device'}; "
        f"{', '.join([f'{model.backend} backend', *versions])}; model revision {model.revision}"
    )


class CalibrationStore:
    def __init__(self, platform: Platform) -> None:
        self._platform = platform

    def path(self, model: ModelRef) -> Path:
        """One file per copy on disk, so every alias of a model finds the same measurements."""
        digest = hashlib.sha256(f"{model.backend}\n{model.path}".encode()).hexdigest()[:8]
        name = re.sub(r"[^A-Za-z0-9._-]", "_", model.path.name)[:64]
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
