"""Builds the package of this operating system.

    uv run --no-sync python packaging/build.py [--cuda] [--out FOLDER]

It writes one package, its SHA-256 sum, the dependency inventory and the check script.
Without signing identities the package is named UNSIGNED. packaging/signing.py lists them.
"""

import argparse
import hashlib
import platform
import shutil
import sys
import tempfile
from pathlib import Path

import bundle
import inventory
import linux
import macos
import signing
import windows

MAKERS = {"linux": linux.make, "darwin": macos.make, "win32": windows.make}


def package_name(version: str, system: str, gpu: str, label: str) -> str:
    parts = ["memory-aware-engine", version, system, gpu, label]
    return "-".join(part for part in parts if part)


def main() -> int:
    parser = argparse.ArgumentParser(prog="build.py")
    parser.add_argument("--cuda", action="store_true", help="for NVIDIA GPUs. Needs CUDA tools")
    parser.add_argument("--out", type=Path, default=bundle.ROOT / "dist" / "packages")
    options = parser.parse_args()
    target = bundle.TARGETS.get(sys.platform)
    if target is None or platform.machine() != target.markers[1]:
        parser.error("this system is not supported")
    if options.cuda and target.extra != "llamacpp":
        parser.error("--cuda is for Linux and Windows")
    out: Path = options.out.resolve()
    try:
        identities = signing.identities(sys.platform)  # Before the long part.
        gpu = "" if target.extra == "mlx" else "cuda" if options.cuda else "cpu"
        label = "" if identities else "UNSIGNED"
        name = package_name(bundle.project_version(), target.system, gpu, label)
        out.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="engine-package-") as work:
            folder = Path(work) / name / "engine"
            bundle.build(target, folder, cuda=options.cuda)
            package = MAKERS[sys.platform](folder, out, name, identities)
            shutil.copy2(folder / inventory.FILE_NAME, out / f"{name}.{inventory.FILE_NAME}")
    except (bundle.BuildFailed, signing.SigningProblem) as problem:
        print(f"Build failed: {problem}", file=sys.stderr)
        return 1
    with package.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    (out / f"{package.name}.sha256").write_text(f"{digest}  {package.name}\n", encoding="ascii")
    check = "check.ps1" if sys.platform == "win32" else "check.sh"
    shutil.copy2(bundle.HERE / "check" / check, out)
    print(f"Built {package}, {package.stat().st_size / 1024**2:,.0f} MiB")
    if not identities:
        print("This package is UNSIGNED. Do not give it to users.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
