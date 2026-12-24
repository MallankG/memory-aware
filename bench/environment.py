"""The state of the machine and the code during a run. Never a host name, user name or path."""

import re
import shutil
import sys
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

import psutil

from engine_app.platforms.common.machine import (
    UNKNOWN,
    Machine,
    command_output,
    machine,
    read_text,
)

__all__ = ["UNKNOWN", "Condition", "Machine", "code_version", "condition", "machine", "parse_pmset"]


@dataclass(frozen=True, slots=True)
class Condition:
    """State that can change between runs."""

    power_mode: str = UNKNOWN
    power_source: str = UNKNOWN
    thermal: str = UNKNOWN


def code_version(root: Path = Path(__file__).parents[1]) -> str:
    """The commit in use, ending in "-dirty" if tracked files differ from it."""
    git = shutil.which("git")
    if git is None or not (root / ".git").exists():
        return UNKNOWN
    commit = command_output([git, "-C", str(root), "rev-parse", "HEAD"]).strip()
    if not commit:
        return UNKNOWN
    changed = command_output(
        [git, "-C", str(root), "status", "--porcelain", "--untracked-files=no"]
    )
    return f"{commit}-dirty" if changed.strip() else commit


def condition() -> Condition:
    mode = thermal = UNKNOWN
    if sys.platform == "darwin":
        mode, thermal = parse_pmset(
            command_output(["/usr/bin/pmset", "-g"]),
            command_output(["/usr/bin/pmset", "-g", "therm"]),
        )
    elif sys.platform == "linux":
        mode = read_text("/sys/firmware/acpi/platform_profile").strip() or UNKNOWN
        zones = Path("/sys/class/thermal").glob("thermal_zone*/temp")
        degrees = [int(t) // 1000 for z in zones if (t := read_text(str(z)).strip()).isdigit()]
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
