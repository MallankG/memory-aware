# 0029 Packaging

Status: proposed. The owner has to confirm the points under "For the owner".

## A normal Python folder, not a frozen program

| Option | Result |
| --- | --- |
| **A complete, movable Python with the packages installed in it** | Chosen. `python -m engine_app.worker`, the child process that measures memory, finding plugins by folder and data files work as in a checkout. No special code and no list of hidden imports. The tool is `uv`, which the project already uses |
| PyInstaller, Nuitka | One program file, but `sys.executable` is then not a Python. Plugins found by folder must be listed by hand, and `src/` would need changes |
| Briefcase | Made for programs with a window. It adds its own project layout and brings no part that is missing here |
| Docker image | Not a way to use Metal, and asks a user to install Docker |

Python comes from the builds that `uv python install` uses. The version is fixed in `packaging/bundle.py`. `uv.lock` decides every package, with hashes.

## Installers

| System | Tool | Installs to | Reason |
| --- | --- | --- | --- |
| macOS | `pkgbuild`, part of Apple's tools | `/usr/local/lib/memory-aware-engine`, for all users | `/usr/local/bin` is already in `PATH`. A disk image fits programs with a window |
| Windows | Inno Setup 6 | `%LOCALAPPDATA%\Programs`, for one user | One short script gives upgrade, removal, `PATH` and signing. WiX and MSIX need more parts |
| Linux | `tar.gz` with `install.sh` | `~/.local`, or `--prefix` | Works on every distribution with a new enough glibc, without root. A `.deb` would serve one family only |

## Details that matter

| Topic | Decision |
| --- | --- |
| Backend | MLX on macOS, llama.cpp on Linux and Windows. A CUDA build needs the NVIDIA driver to start, so there are two packages, `cpu` and `cuda` |
| llama.cpp build | `GGML_NATIVE=OFF`. By default it would need the processor of the build machine. It still needs AVX2, which `install.sh` checks |
| Compiler libraries | Copied beside llama.cpp, because a new system may lack them |
| glibc on Linux | The build finds the oldest version that works, and `install.sh` checks it. Build on the oldest system you want to support |
| MLX on macOS | The packages for macOS 15 are taken also on a newer Mac. The library has separate packages for macOS 26 and 27, which would not start on macOS 15 |
| Berkeley DB | The Linux Python contains version 6 of it, which is under the AGPL, inside the module `_dbm`. The build deletes that module. The engine does not use it |
| Foreign Python files | The start script ignores `PYTHONPATH`, user packages and the current folder. Its settings also reach the worker |
| Upgrade | The old program folder is replaced as a whole. On Linux, the new version must start once before that |
| Running service | On macOS and Linux, install and removal refuse. On Windows, that is left to Inno Setup |
| Removal | Keeps models, settings and keys. Options delete the models or everything. Models behind a link are never deleted |
| Signing | Names of identities come from the environment, see `packaging/signing.py`. Keys stay in the keychain, the certificate store or the GPG agent. With none, the name contains `UNSIGNED`. With only some, the build stops |

## For the owner

- `memory-aware-engine` is the package identifier on macOS and Windows. It must never change after the first release.
- Two GPU packages per system, or only `cuda` for users. The PRD promises NVIDIA GPUs on Linux and Windows.
- The dependency inventory flags licenses. Texts for the libraries inside Python and llama.cpp have to be added before a release.
- Terms to read: NVIDIA's for the CUDA libraries, Microsoft's for its runtime, and those of Inno Setup.
