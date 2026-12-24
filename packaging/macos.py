"""The macOS installer: signed programs in a signed and notarized .pkg file."""

import shutil
from pathlib import Path

from bundle import HERE, ROOT, TARGETS, project_version, run

IDENTIFIER = "memory-aware-engine"
"""macOS recognizes an upgrade by this name, so it must never change after a release."""
LOCATION = "/usr/local/lib/memory-aware-engine"
_MACH_O = (b"\xcf\xfa\xed\xfe", b"\xca\xfe\xba\xbe")


def programs(folder: Path) -> list[Path]:
    """Every program and library. Notarization fails if one of them is unsigned."""
    found = []
    for path in sorted(folder.rglob("*")):
        if path.is_file() and not path.is_symlink():
            with path.open("rb") as file:
                if file.read(4) in _MACH_O:
                    found.append(path)
    return found


def make(folder: Path, out: Path, name: str, identities: tuple[str, ...] | None) -> Path:
    helper = folder / TARGETS["darwin"].packages / "engine_app/platforms/macos/bin"
    run(ROOT / "native" / "macos" / "build.sh", helper / "engine-pressure-helper")
    (folder / "bin").mkdir()
    shutil.copy2(HERE / "posix" / "engine", folder / "bin" / "engine")
    shutil.copy2(HERE / "posix" / "uninstall.sh", folder)
    package = out / f"{name}.pkg"
    command: list[str | Path] = [
        "pkgbuild", "--root", folder, "--install-location", LOCATION, "--identifier", IDENTIFIER,
        "--version", project_version(), "--scripts", HERE / "macos",
    ]  # fmt: skip
    if identities is None:
        run(*command, package)
        return package
    application, installer, profile = identities
    run("codesign", "--force", "--timestamp", "--options", "runtime", "--sign", application,
        *programs(folder))  # fmt: skip
    run(*command, "--timestamp", "--sign", installer, package)
    run("xcrun", "notarytool", "submit", package, "--keychain-profile", profile, "--wait")
    # Fails if Apple refused the package, because then there is no ticket to attach.
    run("xcrun", "stapler", "staple", package)
    run("spctl", "--assess", "--type", "install", package)
    return package
