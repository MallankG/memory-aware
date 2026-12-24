# Setup

| System | State |
| --- | --- |
| macOS 15 or newer, Apple silicon | Supported from a source checkout. Not yet run as a whole with a real model |
| Linux x86_64 | In progress. `engine serve` refuses to start. Useful for development and simulated tests |
| Windows 11 x86_64 | In progress. The same |
| Installers for any system | In progress. For now you need a source checkout |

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

The service needs these numbers to work out what fits. You do this once for each model. The 7B model is *estimated* to take about 24 minutes. If the time limit of 30 minutes is reached, run the command again and it continues.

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

## Linux and Windows

You can work on the code and run the simulated tests:

```bash
uv sync --extra mlx
uv run pytest tests/e2e
```

On Linux, this installs MLX for the CPU. On Windows, MLX is not available and its tests are skipped. The simulated model invents its times and its memory, so its numbers say nothing about real speed.

## Remove

```bash
uv run engine remove coder
```

This deletes the model. On macOS, keys, settings and measurements are in `~/Library/Application Support/memory-aware-engine`. Delete that folder and the checkout to remove everything.
