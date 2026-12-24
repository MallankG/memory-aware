"""Makes the program folder that every installer contains.

    python/            a complete Python with the engine and its backend
    bin/engine         the command, engine.cmd on Windows
    selftest.py        checks the installed program
    user_data.py       deletes models or settings when the user asks
    build-info.json    what this folder was made from
    dependency-inventory.md

Python stays a normal folder tree. So finding plugins by folder, `python -m engine_app.worker`
and child processes work as in a source checkout.
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import tomllib
from dataclasses import dataclass
from pathlib import Path

import inventory

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "packaging"
PYTHON = "3.12.13"
"""One exact version, so that two builds contain the same Python."""

LLAMA = "llama-cpp-python"
# Without the first, the library would need the processor of the build machine.
# uv keeps one build per set of these settings. It ignores the variable CMAKE_ARGS.
LLAMA_SETTINGS = {"GGML_NATIVE": "OFF"}

_UNUSED = (
    # The database library behind _dbm on Linux is under the AGPL. The engine never uses it.
    "**/_dbm*",
    "**/_tkinter*",
    "**/tcl*",
    "**/tk*",
    "**/itcl*",
    "**/libtcl*",
    "**/thread3*",
    "**/tkinter",
    "**/turtledemo",
    "**/idlelib",
    "**/ensurepip",
    "**/lib2to3",
    "**/test",
    "**/_test*.pyd",
    "**/pip",
    "**/pip-*",
    "**/pkgconfig",
    "**/EXTERNALLY-MANAGED",
    "include",
    "libs",
    "Scripts",
    "share",
)


class BuildFailed(Exception):
    """The message says what is wrong."""


@dataclass(frozen=True, slots=True)
class Target:
    system: str
    extra: str
    """The optional dependencies in pyproject.toml that hold the backend."""
    runtime: str
    """uv's name for the Python build."""
    platform: str
    """uv's name for the oldest system whose packages may be used."""
    markers: tuple[str, str]
    """`sys.platform` and `platform.machine()`."""
    python: str
    packages: str


TARGETS = {
    "darwin": Target(
        "macos-arm64",
        "mlx",
        f"cpython-{PYTHON}-macos-aarch64-none",
        "aarch64-apple-darwin",
        ("darwin", "arm64"),
        "python/bin/python3.12",
        "python/lib/python3.12/site-packages",
    ),
    "linux": Target(
        "linux-x86_64",
        "llamacpp",
        f"cpython-{PYTHON}-linux-x86_64-gnu",
        "x86_64-unknown-linux-gnu",
        ("linux", "x86_64"),
        "python/bin/python3.12",
        "python/lib/python3.12/site-packages",
    ),
    "win32": Target(
        "windows-x86_64",
        "llamacpp",
        f"cpython-{PYTHON}-windows-x86_64-none",
        "x86_64-pc-windows-msvc",
        ("win32", "AMD64"),
        "python/python.exe",
        "python/Lib/site-packages",
    ),
}


def run(*command: str | Path, **environment: str) -> None:
    clean = {k: v for k, v in os.environ.items() if k not in ("CMAKE_ARGS", "PYTHONPATH")}
    done = subprocess.run([str(c) for c in command], cwd=ROOT, env=clean | environment)
    if done.returncode != 0:
        # The arguments may name a signing identity, so only the tool is shown.
        raise BuildFailed(f"{Path(command[0]).name} failed with exit code {done.returncode}")


def output(*command: str | Path) -> str:
    done = subprocess.run([str(c) for c in command], cwd=ROOT, capture_output=True, text=True)
    if done.returncode != 0:
        raise BuildFailed(f"{Path(command[0]).name} failed:\n{done.stderr.strip()}")
    return done.stdout.strip()


def project_version() -> str:
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    version = tomllib.loads(text)["project"]["version"]
    assert isinstance(version, str)
    return version


def build(target: Target, folder: Path, *, cuda: bool) -> None:
    """Fill `folder`, which must not exist yet."""
    with tempfile.TemporaryDirectory(prefix="engine-build-") as name:
        work = Path(name)
        folder.mkdir(parents=True)
        _add_python(target, folder, work)
        _add_packages(target, folder, work, cuda=cuda)
    for source in sorted((HERE / "common").glob("*.py")):
        shutil.copy2(source, folder)
    _precompile(target, folder)
    text, open_points = inventory.report(
        ROOT, target.extra, target.markers, folder / target.packages, cuda=cuda
    )
    (folder / inventory.FILE_NAME).write_text(text, encoding="utf-8")
    print(f"dependency inventory: {open_points} entries need a look")
    info = {
        "version": project_version(),
        "source": output("git", "describe", "--always", "--dirty"),
        "python": PYTHON,
        "system": target.system,
        "gpu": "metal" if target.extra == "mlx" else "cuda" if cuda else "none",
    }
    (folder / "build-info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")


def _add_python(target: Target, folder: Path, work: Path) -> None:
    run("uv", "python", "install", target.runtime, "--install-dir", work, "--no-bin",
        "--no-registry")  # fmt: skip
    python = folder / "python"
    shutil.move(work / target.runtime, python)
    for pattern in _UNUSED:
        for path in list(python.glob(pattern)):  # A match can lie inside another one.
            if path.is_dir() and not path.is_symlink():
                shutil.rmtree(path)
            else:
                path.unlink(missing_ok=True)
    if (scripts := python / "bin").is_dir():
        for path in scripts.iterdir():
            if path.name != "python3.12":
                path.unlink()


def _add_packages(target: Target, folder: Path, work: Path, *, cuda: bool) -> None:
    locked = work / "requirements.txt"
    run("uv", "export", "--quiet", "--locked", "--no-dev", "--extra", target.extra,
        "--no-emit-project", "--output-file", locked)  # fmt: skip
    run("uv", "build", "--quiet", "--wheel", "--out-dir", work / "wheel")
    install = ("uv", "pip", "install", "--quiet", "--python", sys.executable,
               "--target", folder / target.packages, "--link-mode", "copy",
               "--python-platform", target.platform)  # fmt: skip
    settings = LLAMA_SETTINGS | ({"GGML_CUDA": "ON"} if cuda else {})
    options = [
        part
        for key, value in settings.items()
        for part in ("--config-settings-package", f"{LLAMA}:cmake.define.{key}={value}")
    ]
    # The deployment target selects packages for macOS 15 also on a newer Mac.
    run(*install, "--require-hashes", "--only-binary", ":all:", "--no-binary", LLAMA, *options,
        "--requirements", locked, MACOSX_DEPLOYMENT_TARGET="15.0")  # fmt: skip
    run(*install, "--no-deps", *(work / "wheel").glob("*.whl"))
    packages = folder / target.packages
    # Start scripts with the path of the build machine, and files for C++ developers.
    for name in ("bin", "Scripts", "include", "lib", "share"):
        shutil.rmtree(packages / name, ignore_errors=True)
    for path in packages.glob("*.dist-info/direct_url.json"):
        path.unlink()  # Holds a path of the build machine.


def _precompile(target: Target, folder: Path) -> None:
    """The program folder may be read-only later. Paths of the build machine are left out."""
    library = (folder / target.packages).parent
    run(folder / target.python, "-I", "-m", "compileall", "-q", "-f", "-j", "0",
        "--invalidation-mode", "unchecked-hash", "-s", folder, library)  # fmt: skip
