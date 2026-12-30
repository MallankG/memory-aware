# Setup

| System | State |
| --- | --- |
| macOS 15 or newer, Apple silicon | Works from a source checkout. Tested as a whole with the 7B model on one MacBook Air M4 |
| Linux x86_64 | The same, with llama.cpp. Never run on a GPU |
| Windows 11 x86_64 | The same, with llama.cpp. Never run on a GPU |
| Installers | None to download yet. [WP-24](../handoff/WP-24.md) says how to build one |

## macOS

### 1. Install the tools

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then get the code and open a terminal in its folder.

```bash
uv sync --extra mlx
```

This installs the right Python version, the service and the MLX model library.

### 2. Build the pressure helper

This small program tells the service when macOS is short of memory. It needs Apple's command line tools (`xcode-select --install`).

```bash
native/macos/build.sh
```

You can skip this step. The service then estimates pressure from free memory, and the status page says so.

### 3. Check the Mac

```bash
uv run engine doctor
```

Every line that is not `ok` comes with advice. Before the first setup it also reports the missing model and the missing key, which come next.

### 4. Download a model

```bash
uv run engine catalog
uv run engine pull coder
```

`coder` is Qwen2.5-Coder 7B, the default, with about 4 GiB. Every file is checked. If the download stops, run the command again and it continues. After this step nothing needs the internet.

### 5. Measure its memory

Close other programs first.

```bash
uv run engine calibrate coder
```

The service needs these numbers to work out what fits. You do this once for each model. The 7B model took about 30 minutes on a MacBook Air M4 and reached the time limit. The service could then already be used. If the time limit of 30 minutes is reached, run the command again and it continues.

### 6. Create keys

```bash
uv run engine key create editor --class interactive
uv run engine key create reviews --class background
uv run engine key show-admin
```

Each key is shown once. Store it in a safe place. Give every program its own key.

| Class | For | Waits at most |
| --- | --- | --- |
| `interactive` | Short questions that somebody is waiting for | 30 seconds |
| `normal` | Chat | 2 minutes |
| `background` | Long jobs | 30 minutes |

The last command creates the operator key for the status page. If you lose it, use `engine key reset-admin`. `engine key revoke NAME` ends a key and all its work.

### 7. Start

```bash
uv run engine serve coder
```

Loading takes a moment. The service is ready when this prints `200`:

```bash
curl -s -o /dev/null -w "%{http_code}\n" http://127.0.0.1:9000/readyz
```

Open `http://127.0.0.1:9000` for the status page, and enter the operator key. For a first answer, use its playground with a client key, or go to [Clients](clients.md).

Ctrl-C stops the service. Running replies get 15 seconds to finish. A second Ctrl-C stops at once.

## Settings

Settings are optional. The file is `~/Library/Application Support/memory-aware-engine/config/settings.toml`, or any file given with `--config`.

```toml
port = 9000
budget = "auto"     # or whole MiB, such as 6144

[limits]
max_active = 8
queue_requests = 32

[queue_timeout_s]
interactive = 30
normal = 120
background = 1800
```

- The automatic budget is half of the memory. You can choose from 1,024 MiB up to 75%.
- `engine serve` also takes `--port` and `--budget`. They win over the file.
- An unknown setting is an error. Keys never belong in this file.

### Several models

List them in the settings, the most important first. Measure each one, then start the service without a name.

```toml
budget = 12000

[[models]]
alias = "coder-7b"
weight = 3

[[models]]
alias = "coder-1.5b"
weight = 1
```

Every model gets the memory it needs at least. `weight` divides the rest.

```bash
uv run engine serve
```

This serves every model in the list. `uv run engine serve ALIAS` serves only that one.

## Linux and Windows

These steps have not been tried on a computer with an NVIDIA GPU yet. The steps for macOS count here too, except for these points.

| Step | Difference |
| --- | --- |
| 1. Tools | The model library is llama.cpp, which is compiled during the installation. That takes several minutes and needs a C++ compiler: gcc and g++ on Linux, Visual Studio with C++ on Windows |
| 2. Pressure helper | Not needed |
| 4. Model | `coder` is a GGUF file here, with about 4.4 GiB |
| Settings | On Linux in `~/.config/memory-aware-engine/settings.toml`. On Windows in `%LOCALAPPDATA%\memory-aware-engine\config\settings.toml` |

For an NVIDIA GPU, install the CUDA toolkit first. On Linux:

```bash
CMAKE_ARGS=-DGGML_CUDA=on uv sync --extra llamacpp
```

On Windows, in PowerShell:

```powershell
$env:CMAKE_ARGS = "-DGGML_CUDA=on"; uv sync --extra llamacpp
```

Without a GPU, leave out the setting. The model then runs on the processor, which is slow. `uv run engine doctor` says which one is used.

If llama.cpp was already installed without CUDA, add `--reinstall-package llama-cpp-python --no-cache`.

Beside a GPU, `budget` is the memory of the GPU. The automatic value is 80% of it, less what other programs use.

## Remove

```bash
uv run engine remove coder
```

This deletes the model. To remove everything, also delete the checkout and these folders with keys, settings and measurements:

| System | Folder |
| --- | --- |
| macOS | `~/Library/Application Support/memory-aware-engine` |
| Linux | `~/.config/memory-aware-engine` and `~/.local/share/memory-aware-engine` |
| Windows | `%LOCALAPPDATA%\memory-aware-engine` |
