"""The Windows installer, made by Inno Setup 6."""

import os
import shutil
from itertools import batched
from pathlib import Path

from bundle import HERE, TARGETS, BuildFailed, output, project_version, run

PROGRAMS = {".exe", ".dll", ".pyd"}
_VSWHERE = "Microsoft Visual Studio/Installer/vswhere.exe"


def _program_files() -> Path:
    return Path(os.environ["PROGRAMFILES(X86)"])


def add_libraries(libraries: Path) -> None:
    """llama.cpp needs the C++ and OpenMP libraries of Visual Studio. A new Windows has none."""
    studio = Path(output(_program_files() / _VSWHERE, "-latest", "-products", "*",
                         "-property", "installationPath"))  # fmt: skip
    for name in ("msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll", "vcomp140.dll"):
        found = sorted(studio.glob(f"VC/Redist/MSVC/*/x64/Microsoft.VC*/{name}"))
        if not found:
            raise BuildFailed(f"Visual Studio has no {name} to include")
        shutil.copy2(found[-1], libraries)
    if (libraries / "ggml-cuda.dll").exists():
        for pattern in ("cudart64_*.dll", "cublas64_*.dll", "cublasLt64_*.dll"):
            found = list(Path(os.environ["CUDA_PATH"], "bin").rglob(pattern))
            if not found:
                raise BuildFailed(f"The CUDA tools have no {pattern} to include")
            for path in found:
                shutil.copy2(path, libraries)


def make(folder: Path, out: Path, name: str, identities: tuple[str, ...] | None) -> Path:
    add_libraries(folder / TARGETS["win32"].packages / "llama_cpp" / "lib")
    (folder / "bin").mkdir()
    shutil.copy2(HERE / "windows" / "engine.cmd", folder / "bin")
    compiler = shutil.which("iscc") or _program_files() / "Inno Setup 6" / "ISCC.exe"
    if not Path(compiler).exists():
        raise BuildFailed("Inno Setup 6 is not installed. See docs/adr/0029-packaging.md")
    options = [f"/DVersion={project_version()}", f"/DBundle={folder}", f"/DName={name}"]
    if identities:
        certificate, timestamp = identities
        sign = ["signtool", "sign", "/sha1", certificate, "/fd", "SHA256",
                "/tr", timestamp, "/td", "SHA256"]  # fmt: skip
        programs = [p for p in sorted(folder.rglob("*")) if p.suffix.lower() in PROGRAMS]
        for some in batched(programs, 50):  # Windows limits the length of a command.
            run(*sign, *some)
        # Inno Setup replaces $f by the file. It signs the uninstaller and the installer.
        options += ["/DSigned", f"/Ssigntool={' '.join(sign)} $f"]
    run(compiler, "/Q", f"/O{out}", *options, HERE / "windows" / "installer.iss")
    return out / f"{name}.exe"
