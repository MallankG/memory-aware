"""The Linux package: an archive with the program folder and install.sh."""

import re
import shutil
from pathlib import Path

from bundle import HERE, TARGETS, BuildFailed, output, run

COMPILER_LIBRARIES = ("libgomp.so.1", "libstdc++.so.6", "libgcc_s.so.1")
_GLIBC = re.compile(rb"GLIBC_2\.(\d+)")


def add_libraries(libraries: Path) -> None:
    """llama.cpp looks for libraries beside itself, so the user need not install these."""
    for name in COMPILER_LIBRARIES:
        shutil.copy(output("gcc", f"-print-file-name={name}"), libraries / name)
    if (libraries / "libggml-cuda.so").exists():
        cuda = Path("/usr/local/cuda/lib64")
        for name in ("libcudart", "libcublas", "libcublasLt"):
            # The name with one number is the one that programs ask for.
            found = [p for p in cuda.glob(f"{name}.so.*") if p.name.count(".") == 2]
            if not found:
                raise BuildFailed(f"{cuda} has no {name} to include")
            for path in found:
                shutil.copy(path, libraries / path.name)


def needed_glibc(folder: Path) -> str:
    """The oldest C library on which every program in the folder can start."""
    newest = 0
    for path in folder.rglob("*"):
        if path.is_file() and (".so" in path.name or path.parent.name == "bin"):
            newest = max([newest, *(int(n) for n in _GLIBC.findall(path.read_bytes()))])
    return f"2.{newest}"


def make(folder: Path, out: Path, name: str, identities: tuple[str, ...] | None) -> Path:
    add_libraries(folder / TARGETS["linux"].packages / "llama_cpp" / "lib")
    top = folder.parent
    (folder / "bin").mkdir()
    shutil.copy2(HERE / "posix" / "engine", folder / "bin" / "engine")
    shutil.copy2(HERE / "posix" / "uninstall.sh", folder)
    shutil.copy2(HERE / "linux" / "install.sh", top)
    (top / "glibc-version").write_text(needed_glibc(folder) + "\n", encoding="ascii")
    package = out / f"{name}.tar.gz"
    run("tar", "--owner=0", "--group=0", "-C", top.parent, "-czf", package, top.name)
    if identities:
        run("gpg", "--batch", "--yes", "--local-user", identities[0], "--armor", "--detach-sign",
            package)  # fmt: skip
    return package
