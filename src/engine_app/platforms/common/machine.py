"""Facts about the machine and the installed libraries. Never a host name, user name or path."""

import importlib.metadata
import os
import platform
import re
import subprocess
import sys
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

import psutil

UNKNOWN = "unknown"
PACKAGES = ("memory-aware-engine", "mlx", "mlx-lm", "transformers", "llama-cpp-python")


@dataclass(frozen=True, slots=True)
class Machine:
    system: str
    system_version: str
    architecture: str
    model: str
    processor: str
    cores: int
    memory_bytes: int
    python: str
    packages: Mapping[str, str]


def machine() -> Machine:
    model = processor = UNKNOWN
    version = platform.release()
    if sys.platform == "darwin":
        version = platform.mac_ver()[0]
        model = command_output(["/usr/sbin/sysctl", "-n", "hw.model"]).strip() or UNKNOWN
        brand = command_output(["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"])
        processor = brand.strip() or UNKNOWN
    elif sys.platform == "linux":
        found = re.search(r"^model name\s*:\s*(.+)$", read_text("/proc/cpuinfo"), re.MULTILINE)
        processor = found[1] if found else UNKNOWN
        model = read_text("/sys/class/dmi/id/product_name").strip() or UNKNOWN
    else:
        version = platform.version()
        processor = platform.processor() or UNKNOWN
    return Machine(
        system=platform.system(),
        system_version=version,
        architecture=platform.machine(),
        model=model,
        processor=processor,
        cores=os.cpu_count() or 0,
        memory_bytes=psutil.virtual_memory().total,
        python=platform.python_version(),
        packages=_packages(),
    )


def _packages() -> dict[str, str]:
    versions = {}
    for name in PACKAGES:
        with suppress(importlib.metadata.PackageNotFoundError):
            versions[name] = importlib.metadata.version(name)
    return versions


def read_text(path: str) -> str:
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def command_output(command: list[str]) -> str:
    try:
        # Only the fixed commands in this file reach this.
        done = subprocess.run(command, capture_output=True, text=True, timeout=5, check=False)  # noqa: S603
    except (OSError, subprocess.SubprocessError):
        return ""
    return done.stdout
