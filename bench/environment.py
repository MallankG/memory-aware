"""Facts about the machine. Never a host name, user name or path."""

import importlib.metadata
import os
import platform
import re
import shutil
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


@dataclass(frozen=True, slots=True)
class Condition:
    """State that can change between runs."""

    power_mode: str = UNKNOWN
    power_source: str = UNKNOWN
    thermal: str = UNKNOWN


def machine() -> Machine:
    model = processor = UNKNOWN
    version = platform.release()
    if sys.platform == "darwin":
        version = platform.mac_ver()[0]
        model = _output(["/usr/sbin/sysctl", "-n", "hw.model"]).strip() or UNKNOWN
        brand = _output(["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"])
        processor = brand.strip() or UNKNOWN
    elif sys.platform == "linux":
        found = re.search(r"^model name\s*:\s*(.+)$", _read("/proc/cpuinfo"), re.MULTILINE)
        processor = found[1] if found else UNKNOWN
        model = _read("/sys/class/dmi/id/product_name").strip() or UNKNOWN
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


def code_version(root: Path = Path(__file__).parents[1]) -> str:
    """The commit in use, ending in "-dirty" if tracked files differ from it."""
    git = shutil.which("git")
    if git is None or not (root / ".git").exists():
        return UNKNOWN
    commit = _output([git, "-C", str(root), "rev-parse", "HEAD"]).strip()
    if not commit:
        return UNKNOWN
    changed = _output([git, "-C", str(root), "status", "--porcelain", "--untracked-files=no"])
    return f"{commit}-dirty" if changed.strip() else commit


def condition() -> Condition:
    mode = thermal = UNKNOWN
    if sys.platform == "darwin":
        mode, thermal = parse_pmset(
            _output(["/usr/bin/pmset", "-g"]), _output(["/usr/bin/pmset", "-g", "therm"])
        )
    elif sys.platform == "linux":
        mode = _read("/sys/firmware/acpi/platform_profile").strip() or UNKNOWN
        zones = Path("/sys/class/thermal").glob("thermal_zone*/temp")
        degrees = [int(t) // 1000 for z in zones if (t := _read(str(z)).strip()).isdigit()]
        thermal = f"{max(degrees)} C" if degrees else UNKNOWN
    battery = None
    with suppress(OSError, AttributeError):
        battery = psutil.sensors_battery()
    source = UNKNOWN if battery is None else "mains" if battery.power_plugged else "battery"
    return Condition(mode, source, thermal)


def parse_pmset(settings: str, therm: str) -> tuple[str, str]:
    """Power mode and thermal state from `pmset -g` and `pmset -g therm`."""
    mode = UNKNOWN
    if found := re.search(r"^\s*(?:lowpowermode|powermode)\s+(\d)", settings, re.MULTILINE):
        mode = {"0": "normal", "1": "low power", "2": "high power"}.get(found[1], UNKNOWN)
    thermal = UNKNOWN
    if limit := re.search(r"CPU_Speed_Limit\s*=\s*(\d+)", therm):
        thermal = f"CPU speed limit {limit[1]}%"
    elif "No thermal warning level" in therm:
        thermal = "no warning"
    return mode, thermal


def _packages() -> dict[str, str]:
    versions = {}
    for name in PACKAGES:
        with suppress(importlib.metadata.PackageNotFoundError):
            versions[name] = importlib.metadata.version(name)
    return versions


def _read(path: str) -> str:
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _output(command: list[str]) -> str:
    try:
        # Only the fixed commands in this file reach this.
        done = subprocess.run(command, capture_output=True, text=True, timeout=5, check=False)  # noqa: S603
    except (OSError, subprocess.SubprocessError):
        return ""
    return done.stdout
