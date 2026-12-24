# Supported systems

Gate G3 is **open**. No NVIDIA GPU, no Windows 11 computer and no real model on Linux or Windows has run this code yet. "Tested" below always says where.

## Overview

| | macOS | Linux | Windows |
| --- | --- | --- | --- |
| Needs | macOS 15 or newer, Apple silicon | x86_64 | Windows 11 or its server versions, x86_64, 64-bit Python |
| Default backend | MLX on Metal | llama.cpp | llama.cpp |
| GPU | The one in the chip | One NVIDIA GPU with a CUDA build, else the CPU | Same as Linux |
| Memory pools | `unified` | `gpu:0` and `host` with a GPU, else `unified`. With llama.cpp also `cells:gpu:0` or `cells:unified` | Same as Linux |
| Size of the system pool | RAM | RAM, or the lowest limit of the control groups | RAM, or the commit limit if that is lower |
| Available memory | Free, cached and purgeable pages | `MemAvailable`, or what is left below the group limits | The lower of free RAM and free commit |
| Process memory | Physical footprint | Resident memory, with shared pages in proportion | Private bytes |
| Pressure source | A small native helper that reads the level of the kernel | Pressure stall information (PSI) | Low and high memory notifications |
| Private files | Mode 0600 and 0700 | Mode 0600 and 0700 | An access list for the current user only |
| Stop signal | SIGTERM | SIGTERM | Ctrl+Break, then termination |

Without a pressure source, the service uses available memory alone and reports `pressure_source: estimated`.

A CPU without a supported GPU is for development. It is slow.

## Install

All systems need [uv](https://docs.astral.sh/uv/) and a checkout of this repository. Installers do not exist yet.

### macOS

```bash
uv sync --extra mlx
native/macos/build.sh        # needs the Swift compiler: xcode-select --install
```

Without the helper, everything works, but pressure is estimated.

### Linux

llama.cpp is compiled during the installation, which needs a C and a C++ compiler.

```bash
uv sync --extra llamacpp                                    # CPU only

CMAKE_ARGS=-DGGML_CUDA=on uv sync --extra llamacpp \
  --reinstall-package llama-cpp-python --no-cache           # NVIDIA GPU, needs the CUDA toolkit
```

### Windows

Needs the C++ build tools of Visual Studio. In PowerShell:

```powershell
uv sync --extra llamacpp                                    # CPU only

$env:CMAKE_ARGS = "-DGGML_CUDA=on"                          # NVIDIA GPU, needs the CUDA toolkit
uv sync --extra llamacpp --reinstall-package llama-cpp-python --no-cache
```

### All systems

uv does not notice a change of `CMAKE_ARGS`, so the last two options are needed after every change. A plain `uv run` removes the extras again. Use `uv run --no-sync`:

```bash
uv run --no-sync engine doctor               # names the GPU problem, if there is one
uv run --no-sync engine pull coder-1.5b
uv run --no-sync engine calibrate coder-1.5b
uv run --no-sync engine key create me --class interactive
uv run --no-sync engine serve coder-1.5b
```

The build took about 1 minute on the macOS, 5 on the Ubuntu and 14 on the Windows machine of the CI, without CUDA. A CUDA build has never been made.

## Pressure

| Level | macOS | Linux | Windows |
| --- | --- | --- | --- |
| Constrained | The kernel says warning | Some task waited for memory for 10% of half a second, or all tasks for 30% | Neither low nor high memory is reported |
| Critical | The kernel says critical | All tasks waited for 30%, twice in a row | Low memory is reported |

Every system also uses three marks on available memory: constrained below **15%**, critical below **8%**, normal again from **20%**. These marks, and the levels for Linux and Windows, are starting values. Nobody has measured them. The final test measures them, see below, and [ADR 0019](adr/0019-gate-g3-and-pressure-marks.md) says what happens with the result.

## Known limits

**All systems**

- One GPU at most, and the whole model must fit on it. A model on two devices is not supported.
- A computer whose automatic budget is below 1,024 MiB is refused.
- After changing the GPU, run `engine calibrate ALIAS --fresh`. A stored measurement does not name the GPU.

**NVIDIA GPU, on Linux and Windows**

- A plain `--budget N` does not work beside a GPU yet, also for `engine calibrate`. The automatic budget works by design. WP-20 changes this.
- A lost GPU probably ends the worker process. The gateway then restarts it.
- Where NVML gives no size per process, as on most Windows computers and in containers, GPU memory is the library's own buffers plus what the driver took while the model loaded. Another program that changes its GPU memory in those seconds makes this wrong.

**macOS**

- Available memory leaves out inactive memory of other programs, so it is lower than in some other tools.
- llama.cpp runs on the CPU here. Its Metal support is not used, because MLX serves the Mac.

**Linux**

- In a container with control groups version 2, limits above its own namespace are not visible, such as a lower limit on a whole pod. The pool is then too large.
- With version 1, pressure is that of the whole system or the version 2 group, so a neighbor can cause it.
- MLX on the CPU is used for tests. MLX with CUDA is not supported, see [ADR 0016](adr/0016-llamacpp-backend.md).

**Windows**

- The notifications describe RAM only. A shortage of commit shows only in available memory.
- A gateway without a console cannot ask the worker to stop with Ctrl+Break. It sends a message first and ends the worker after the grace time.
- MLX is not installed on Windows, because it has no GPU build there.

## What was tested

| | macOS | Linux | Windows |
| --- | --- | --- | --- |
| Platform conformance | CI, macOS 15 | CI, Ubuntu 24.04, and one virtual machine | CI, Windows Server 2025 |
| Inside a 4 GiB container | Does not apply | CI and one virtual machine, Docker | No |
| llama.cpp conformance, tiny model, CPU | CI | CI and one virtual machine | CI |
| MLX conformance, tiny model, CPU | CI | CI | Does not apply |
| Demonstration, real platform, tiny model, CPU | **No, waits for the first CI run** | One virtual machine | **No, waits for the first CI run** |
| Demonstration with a real model | **No** | **No** | **No** |
| Any GPU | **No** | **No** | **No** |
| Real warning or critical pressure | **No** | A constrained level once, by hand | **No** |
| Another user cannot read the key file | Not with a second account | Not with a second account | CI, with a second account |

A tiny model has random weights and a size of less than 1 MB. It shows that the parts fit together, and nothing about speed or quality.

Not tested at all: Windows 11, 64-bit Arm on Linux, Podman, Kubernetes, LXC, WSL, network drives, domain accounts.

## The demonstration on this computer

```bash
uv run --no-sync pytest tests/e2e/platforms
```

It runs the six steps of PRD section 13 through real processes and HTTP, on the real platform, with a tiny model for llama.cpp on the CPU. It downloads nothing and uses its own folders and keys. Only the pressure level is simulated. The computer needs 20% of its memory available, because below that the service rightly waits.

## Closing gate G3

On each of the three computers, with the same commit, after the installation above with `--extra mlx` added on macOS and Linux, and `--extra llamacpp` added on macOS:

```bash
uv run --no-sync python -m bench.final --parts g3_platforms
```

Close other programs first. It downloads the model `coder-1.5b` if it is missing (1.1 GB, 0.9 GB for MLX).

| Step | Needed for the gate |
| --- | --- |
| The policy names no operating system | Yes |
| Platform conformance on this system | Yes |
| llama.cpp conformance and, except on Windows, MLX conformance | Yes |
| All backend tests on the GPU, also with the real model | Yes. Without a GPU, this stays open |
| The demonstration with the real model | Yes |
| All other platform tests, such as the container on Linux | No, but none may fail |
| Pressure marks | No, but the measurement may not break |

Then copy the three files `bench-results/final/g3_platforms.json` to one computer and combine them:

```bash
uv run --no-sync python -m bench.final.g3_platforms macos.json linux.json windows.json
```

Only this command can say "passed". One computer alone always reports which systems are still open. A skipped test counts as not tested. On Windows, making links needs Developer Mode, or one conformance test is skipped.

Two things stay with a person: what happens when the GPU fails or runs out of memory, and the installation on a clean computer.

### How the pressure marks are measured

A child process takes memory in steps of at most 256 MiB, waits after each step, and records available memory, the pressure level, swap, and on Linux the stall counters or on Windows the commit figures. It does this twice. The samples are in `g3_platforms/pressure_marks/samples.jsonl`.

It cannot take the computer down, for these reasons:

- It never goes below 1 GiB or 6% of available memory, whichever is more. A step takes at most half of what is left above that.
- It also stops at critical pressure, when 512 MiB were moved to disk, when the computer reacts late, and after 5 minutes.
- Ending the child gives all memory back. The child ends by itself if the test dies.
- It does not start if less than 1 GiB is free above the floor.

On a computer with less than about 13 GB, the floor of 1 GiB is above the critical mark of 8%, so that mark cannot be seen there.

The proposal is the level of available memory at which the system first reacted, plus 2 percentage points. A mark without data stays as it is. The proposal is only reported.
