"""Facts about the machine and the installed versions.

Nothing here reads a host name, a user name, a path or an environment value. That rules out
`platform.processor()` and `platform.machine()` as they are: on Windows they may answer from
the environment. A kernel release may end in a name chosen by its builder, so only the
numbers of a version are kept.
"""

import importlib.metadata
import os
import platform
import re
import subprocess
import sys
from pathlib import Path

import psutil

from engine_app import __version__
from engine_app.contracts.messages import PROTOCOL_VERSION
from engine_app.gateway.metrics.labels import OTHER, one_of

UNKNOWN = "unknown"
PACKAGES = (
    "fastapi",
    "llama-cpp-python",
    "mlx",
    "mlx-lm",
    "nvidia-ml-py",
    "prometheus-client",
    "psutil",
    "pydantic",
    "transformers",
    "uvicorn",
)
_SYSTEMS = ("Darwin", "Linux", "Windows")
_ARCHITECTURES = ("arm64", "aarch64", "x86_64", "amd64")
_PROCESSOR = re.compile(r"(?:(?:\d+th Gen )?Intel|AMD|Apple|Neoverse|Qualcomm|Snapdragon)\b.*")
_PROCESSOR_TEXT = re.compile(r"[\w ()@.+/-]{1,80}", re.ASCII)


def versions() -> dict[str, object]:
    return {
        "service": numeric_version(__version__),
        "protocol": PROTOCOL_VERSION,
        "python": numeric_version(platform.python_version()),
        "packages": {name: _package(name) for name in PACKAGES},
    }


def machine() -> dict[str, object]:
    """Blocks for a moment on macOS, so call it from a thread."""
    release = platform.release()
    if sys.platform == "darwin":
        release = platform.mac_ver()[0]
    elif sys.platform == "win32":
        release = platform.version()
    return {
        "system": one_of(_SYSTEMS, platform.system()),
        "system_version": numeric_version(release),
        "architecture": one_of(_ARCHITECTURES, platform.machine().lower()),
        "processor": known_processor(_processor()),
        "cores": os.cpu_count(),
        "memory_bytes": psutil.virtual_memory().total,
    }


def numeric_version(text: str) -> str:
    """The leading numbers: 6.1.0 of "6.1.0-built-by-alice", 1.2 of "1.2+local"."""
    found = re.match(r"\d{1,8}(?:\.\d{1,8}){0,5}", text, re.ASCII)
    return found[0] if found else UNKNOWN


def known_processor(text: str) -> str:
    """The name if a known maker comes first. A virtual machine can report any text."""
    text = " ".join(text.split())
    if not text:
        return UNKNOWN
    if _PROCESSOR.fullmatch(text) and _PROCESSOR_TEXT.fullmatch(text):
        return text
    return OTHER


def _package(name: str) -> str | None:
    try:
        return numeric_version(importlib.metadata.version(name))
    except importlib.metadata.PackageNotFoundError:
        return None


def _processor() -> str:
    try:
        if sys.platform == "darwin":
            command = ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"]
            done = subprocess.run(  # noqa: S603  a fixed command
                command, capture_output=True, text=True, timeout=5, check=False
            )
            return done.stdout
        if sys.platform == "win32":
            import winreg

            key = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as handle:
                return str(winreg.QueryValueEx(handle, "ProcessorNameString")[0])
        info = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace")
        found = re.search(r"^model name\s*:\s*(.+)$", info, re.MULTILINE)
        return found[1] if found else ""
    except (OSError, subprocess.SubprocessError):
        return ""
