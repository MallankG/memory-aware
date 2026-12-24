"""Lists every bundled dependency with its version and license.

Names and versions come from uv.lock. Licenses come from the installed packages, so the list
describes exactly what is shipped. The build stops if the two disagree.
"""

import email.message
import email.policy
import importlib.metadata
import subprocess
from dataclasses import dataclass
from pathlib import Path

from packaging.licenses import InvalidLicenseExpression, canonicalize_license_expression
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

FILE_NAME = "dependency-inventory.md"
PROJECT = "memory-aware-engine"

PERMISSIVE = {
    "0BSD", "APACHE-2.0", "BSD-2-CLAUSE", "BSD-3-CLAUSE", "CC0-1.0", "CNRI-PYTHON", "HPND", "ISC",
    "MIT", "MIT-0", "PSF-2.0", "PYTHON-2.0", "UNLICENSE", "ZLIB",
}  # fmt: skip

# What older packages write instead of a license expression. Bare "BSD" is left out on purpose,
# because it does not say which BSD license.
_SPELLINGS = {
    "apache 2.0": "Apache-2.0",
    "apache 2.0 license": "Apache-2.0",
    "apache license 2.0": "Apache-2.0",
    "apache license, version 2.0": "Apache-2.0",
    "bsd 3-clause": "BSD-3-Clause",
    "mit license": "MIT",
    "the mit license (mit)": "MIT",
    "isc license (iscl)": "ISC",
    "mozilla public license 2.0 (mpl 2.0)": "MPL-2.0",
}

# Not in uv.lock. They come with Python, inside another package or from the build machine.
_OTHERS = {
    "all": (
        ("Python and its standard library", "PSF-2.0", "ok"),
        ("OpenSSL, SQLite, expat, zlib and others inside Python", "several", "no license texts"),
    ),
    "llamacpp": (("Libraries inside llama.cpp", "MIT and others", "no license texts"),),
    "linux": (("GCC runtime libraries", "GPL-3.0-or-later WITH GCC-exception-3.1", "review"),),
    "win32": (("Microsoft C++ and OpenMP runtime", "Microsoft terms", "review"),),
    "cuda": (("NVIDIA CUDA runtime", "NVIDIA terms", "review"),),
}


@dataclass(frozen=True, slots=True)
class License:
    text: str
    status: str
    """ok, or what a person has to look at."""


def license_of(metadata: email.message.Message, has_text: bool) -> License:
    expression = _expression(metadata)
    if expression is None:
        named = [c.split(" :: ")[-1] for c in _classifiers(metadata)]
        found = named or [(metadata.get("License") or "").strip()]
        # Some packages put the whole license text into this field.
        shown = ", ".join(line.splitlines()[0][:60] for line in found if line)
        return License(shown, "unclear") if shown else License("none given", "missing")
    words = expression.replace("(", " ").replace(")", " ").split()
    names = {w.upper() for w in words if w not in ("AND", "OR", "WITH")}
    if not names <= PERMISSIVE:
        return License(expression, "review")
    return License(expression, "ok" if has_text else "no license text")


def _classifiers(metadata: email.message.Message) -> list[str]:
    found = [str(c) for c in metadata.get_all("Classifier", [])]
    return [c for c in found if c.startswith("License :: ") and c != "License :: OSI Approved"]


def _expression(metadata: email.message.Message) -> str | None:
    """A valid SPDX expression, or None if the metadata does not say it clearly."""
    given = [metadata.get("License-Expression"), metadata.get("License")]
    classifiers = _classifiers(metadata)
    if len(classifiers) == 1:
        given.append(classifiers[0].split(" :: ")[-1])
    for text in given:
        if not text:
            continue
        try:
            return str(canonicalize_license_expression(_SPELLINGS.get(text.lower(), text)))
        except InvalidLicenseExpression:
            continue
    return None


def locked(root: Path, extra: str, environment: dict[str, str]) -> dict[str, str]:
    """Name and version of every package that uv.lock gives to this system."""
    text = subprocess.run(
        ["uv", "export", "--quiet", "--locked", "--no-dev", "--extra", extra, "--no-emit-project",
         "--no-hashes", "--no-annotate", "--no-header"],
        cwd=root, capture_output=True, text=True, check=True,
    ).stdout  # fmt: skip
    found: dict[str, str] = {}
    for line in text.splitlines():
        needed = Requirement(line)
        if needed.marker is None or needed.marker.evaluate(environment):
            found[canonicalize_name(needed.name)] = str(needed.specifier).removeprefix("==")
    return found


def _has_text(found: importlib.metadata.Distribution) -> bool:
    words = ("licen", "copying", "notice")
    return any(
        any(w in file.name.lower() for w in words) or "licenses" in file.parts
        for file in found.files or ()
        if ".dist-info" in str(file)
    )


def report(
    root: Path, extra: str, system: tuple[str, str], packages: Path, *, cuda: bool
) -> tuple[str, int]:
    """The inventory and the number of entries that somebody has to look at.

    `system` is `sys.platform` and `platform.machine()` of the computer the package is for.
    """
    environment = {"sys_platform": system[0], "platform_machine": system[1]}
    expected = locked(root, extra, environment)
    installed = {}
    for found in importlib.metadata.distributions(path=[str(packages)]):
        name = canonicalize_name(found.metadata["Name"])
        if name != PROJECT:
            installed[name] = found
    actual = {name: found.version for name, found in installed.items()}
    if actual != expected:
        wrong = sorted(dict(set(actual.items()) ^ set(expected.items())))
        raise ValueError(f"The bundle differs from uv.lock: {', '.join(wrong)}")
    rows, open_points = [], 0
    for name, found in sorted(installed.items()):
        # Reading the raw text keeps this independent of the Python version.
        metadata = email.message_from_string(
            found.read_text("METADATA") or "", policy=email.policy.compat32
        )
        license_ = license_of(metadata, _has_text(found))
        open_points += license_.status != "ok"
        rows.append(f"| {name} | {found.version} | {license_.text} | {license_.status} |\n")
    others = []
    for part in ("all", extra, system[0], *(["cuda"] if cuda else [])):
        for what, license_text, status in _OTHERS.get(part, ()):
            open_points += status != "ok"
            others.append(f"| {what} | {license_text} | {status} |\n")
    return (
        f"# Dependency inventory for {' '.join(system)}\n\n"
        "Generated by packaging/inventory.py. Do not edit.\n\n"
        "`review` means the license has conditions beyond keeping its text. `unclear` and "
        "`missing` mean the package does not say it properly. `no license text` means the "
        "text has to be added before a release. This list is not legal advice.\n\n"
        "| Name | Version | License | Status |\n| --- | --- | --- | --- |\n"
        f"{''.join(rows)}\n## Not in uv.lock\n\n"
        "| Name | License | Status |\n| --- | --- | --- |\n"
        f"{''.join(others)}",
        open_points,
    )
