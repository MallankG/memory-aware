# memory-aware

**A local model server that answers your short question while a long job is still running, and always says why something waits.**

[![License: Apache 2.0](https://img.shields.io/badge/license-Apache_2.0-blue)](LICENSE.md)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![Systems: macOS, Linux, Windows](https://img.shields.io/badge/systems-macOS_%7C_Linux_%7C_Windows-lightgrey)
![Status: in development](https://img.shields.io/badge/status-in_development-orange)

memory-aware runs a language model on your own computer and shares it between several programs, such as an editor, a chat app and a review script. It works out how much memory each request needs before it starts it, and keeps room for short questions. It speaks the OpenAI chat API, so programs that let you set their address and key can use it.

> [!IMPORTANT]
> **In development.** The whole service has run with a real model on one Mac, a MacBook Air M4 with 16 GB. It has never run with a real model on Linux or Windows, or on an NVIDIA GPU. The only speed result is one benchmark on that Mac. See [Status](#status).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/status-page-dark.png">
  <img alt="Status page. A review, two chats and two editor questions run in three groups. A second review waits for memory, and a long chat waits because its length differs too much from the running ones." src="docs/images/status-page-light.png">
</picture>

*The status page with a simulated model. Two editor questions are answered while a review of 8,000 tokens runs. Two other requests wait, and the page says why.*

## Contents

- [Why](#why)
- [Features](#features)
- [Quick start on a Mac](#quick-start-on-a-mac)
- [Use it from your programs](#use-it-from-your-programs)
- [How it works](#how-it-works)
- [Models and systems](#models-and-systems)
- [Commands](#commands)
- [API](#api)
- [Status](#status)
- [What I learned](#what-i-learned)
- [Development](#development)
- [License](#license)

## Why

A developer starts a long code review, then asks the editor a short question. The question should not have to wait until the review is done. If something does have to wait, the reason should be visible.

| Problem | What this service does |
| --- | --- |
| A long job blocks short ones | Every key has a class: interactive, normal or background. Classes take turns, and some memory and one group stay free for interactive work |
| Memory runs out in the middle of a reply | The full memory of a request, reply included, is reserved before it starts. A request that can never fit is refused at once |
| Nobody knows why nothing happens | Every wait has a reason, in the API and on the status page |
| Other programs need memory | The service slows down under memory pressure, says so, and recovers |
| Plans change while work is running | An operator can change the memory budget, pause a group or change the class of a waiting request. A change that is not safe is refused, and running work stays as it is |

Other local servers already group requests and limit memory. Whether this one serves short questions better was measured for one workload on one Mac, see [Status](#status).

## Features

- **Fair turns.** Interactive work gets four of seven turns, normal work two and background work one. A class with nothing to do gives its turns away.
- **A memory budget.** The automatic budget is half of the memory on a Mac. You can set your own.
- **Protection from starvation.** A request that was passed eight times gets its turn, if it can run beside the memory kept for interactive work.
- **Several models** in one service, with one shared budget.
- **Recovery.** The model runs in a process of its own. If it dies, the service reports the lost replies and starts it again.
- **Local and private.** Only programs on the same computer can connect. Prompts and replies are never written to logs, metrics or files. After the download of a model, nothing needs the internet.
- **One key for each program,** with its own class. A program sees only its own requests.
- **A status page** with live controls and a small playground, and metrics for Prometheus.

## Quick start on a Mac

You need macOS 15 or newer, Apple silicon with 16 GB of memory, about 4 GiB of disk space and [uv](https://docs.astral.sh/uv/). For Linux and Windows, see [Setup](docs/guide/setup.md#linux-and-windows).

1. Get the code and install it:

   ```bash
   git clone https://github.com/MallankG/memory-aware.git
   cd memory-aware
   uv sync --extra mlx
   ```

2. Download the default model, and measure once how much memory it needs. Measuring takes about 24 minutes, which is an estimate:

   ```bash
   uv run engine pull coder
   uv run engine calibrate coder
   ```

3. Create a key for your program and one for the status page. Each is shown once:

   ```bash
   uv run engine key create editor --class interactive
   uv run engine key show-admin
   ```

4. Start the service:

   ```bash
   uv run engine serve coder
   ```

Then open `http://127.0.0.1:9000` and enter the second key. `uv run engine doctor` checks the installation and says what to fix.

## Use it from your programs

Set the address `http://127.0.0.1:9000/v1`, a key, and the model name `coder`. With the OpenAI Python client:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:9000/v1", api_key="YOUR_KEY")
reply = client.chat.completions.create(
    model="coder",
    messages=[{"role": "user", "content": "Explain git rebase in two sentences."}],
)
print(reply.choices[0].message.content)
```

To see why a request waits, stream the reply and ask for queue events:

```bash
curl -N http://127.0.0.1:9000/v1/chat/completions \
  -H "Authorization: Bearer YOUR_KEY" \
  -H "Content-Type: application/json" \
  -H "X-Queue-Events: 1" \
  -d '{"model": "coder", "stream": true, "messages": [{"role": "user", "content": "Say hello."}]}'
```

The service does not support tools, so some programs need a setting first: Chat mode in Continue, and Function Calling set to Legacy in Open WebUI. While a request waits, lines such as `: queued reason=wait_memory` arrive. [Clients](docs/guide/clients.md) has more examples, all supported fields and every error.

## How it works

```mermaid
flowchart TD
    P[Editor, chat app, scripts] -->|HTTP and a key| G
    B[Status page] -->|operator key| G
    G[<b>Gateway</b><br>keys, checks, streaming] <-->|local messages| W
    subgraph W["Worker: one process for each model"]
        E[<b>Engine</b><br>one step at a time] --> D[<b>Policy</b><br>who starts, who is next]
        E --> L[<b>Ledger</b><br>reserved memory]
        E --> M[<b>Model library</b><br>MLX or llama.cpp]
    end
```

After every model step, the engine does this:

1. It ends canceled and expired requests, and reads the memory use and the memory pressure.
2. It starts waiting requests that fit. Requests of the same class can share a group, which the model advances together.
3. It chooses the next group by turn, and runs one step. A long prompt is read in small pieces, so others get a turn in between.

A request starts only if the highest expected memory use stays within the budget. That includes the full reply limit, temporary memory and a safety margin.

| Reason to wait | Meaning |
| --- | --- |
| `wait_memory` | Not enough memory is free yet |
| `wait_interactive_reserve` | The rest is kept for interactive work |
| `wait_group_slot`, `wait_row_slot` | Too much is running at the same time |
| `wait_padding` | Its length differs too much from the running requests, so sharing a group would waste memory |
| `wait_pressure` | The computer is short of memory |
| `wait_protected_request` | An older request was passed too often and goes first |
| `wait_exclusive` | It is so large that it can only run alone |

The policy is a pure function: the same state always gives the same decision. Everything that depends on the operating system or the model library sits behind two interfaces. The [design document](docs/PRD.md) has all rules and formulas, and the [decision records](docs/adr) say why.

## Models and systems

| Name | Model, 4-bit | Download for MLX | Download for llama.cpp |
| --- | --- | ---: | ---: |
| `coder-1.5b` | Qwen2.5-Coder 1.5B Instruct | 0.8 GiB | 1.0 GiB |
| `coder` or `coder-7b` | Qwen2.5-Coder 7B Instruct | 4.0 GiB | 4.4 GiB |
| `coder-14b` | Qwen2.5-Coder 14B Instruct, for 24 GB of memory or more | 7.7 GiB | 8.4 GiB |

| System | Model library | Runs on |
| --- | --- | --- |
| macOS 15 or newer, Apple silicon | MLX | The GPU of the chip |
| Linux x86_64 | llama.cpp | One NVIDIA GPU, or the processor, which is slow |
| Windows 11 x86_64 | llama.cpp | Same as Linux |

Text only: no images, no tools. [Hardware and limits](docs/guide/limits.md) lists everything that does not work.

## Commands

All start with `uv run`.

| Command | Does |
| --- | --- |
| `engine doctor` | Checks the system, the model library, memory, disk, settings, keys and models |
| `engine catalog`, `engine list` | Lists the models you can download, or have installed |
| `engine pull NAME`, `engine remove NAME` | Downloads and checks a model, or deletes it |
| `engine calibrate NAME` | Measures the temporary memory of a model. Needed once |
| `engine key create NAME --class CLASS` | Creates a key: `interactive`, `normal` or `background` |
| `engine key revoke NAME` | Ends a key and all its work |
| `engine key show-admin`, `engine key reset-admin` | Creates the operator key, or replaces it |
| `engine serve [NAME]` | Runs the service. Without a name, it serves the models in the settings |
| `engine bench` | Replays recorded work and writes a report |

## API

| Route | For |
| --- | --- |
| `POST /v1/chat/completions` | Chat, complete or streamed |
| `GET /v1/models` | The models that are served |
| `GET`, `DELETE /api/requests/{id}` | Look up or cancel a request |
| `GET /api/status` | Memory, groups and queue. Operator key |
| `PUT /api/settings` | Preview or change the memory budget. Operator key |
| `PATCH /api/requests/{id}` | Change the class of a waiting request. Operator key |
| `POST /api/groups/{group}/pause`, `/resume` | Pause or resume a group. Operator key |
| `GET /metrics`, `GET /api/diagnostics` | Metrics for Prometheus, and a report without prompts or keys. Operator key |
| `GET /healthz`, `GET /readyz` | Is it running, and is it ready? |

## Status

| | State |
| --- | --- |
| All 25 work packages | Built and merged |
| Automatic tests | Pass on macOS, Linux and Windows, with a simulated and a tiny random model |
| **G1:** faster first replies than a simple queue and plain MLX-LM | Passed on 2026-12-26 on a MacBook Air M4, at the second attempt. See below |
| **G2:** the whole service with real clients | Passed on 2026-12-30 on the same Mac, with Continue and Open WebUI. Both needed a setting. See below |
| **G3:** all three systems, with a real model and NVIDIA GPUs | Open. No such computer has run it |
| **G4:** decisions within 5 ms under heavy load, and an 8-hour run | Passed on 2026-12-30 on the same Mac: 99 of 100 decisions took at most 2.3 ms, and memory changed by 0.14% in 8 hours |

A gate passes only with a measurement on real hardware. `uv run python -m bench.final` lists the tests for the reference Mac and starts them one by one. The [final test guide](docs/guide/final-test.md) explains it.

**What G1 showed.** With 100 short questions beside a review every minute, 95 of 100 questions got their first text within 3.5 seconds. With a simple queue it was 7.6 seconds, and with plain MLX-LM 51.4. The limits:

- The first attempt failed. The workload was then replaced by one with shorter questions and reviews, so this pass is weaker evidence.
- The slowest review took 108 seconds, against 49 with the simple queue.
- The engine is not faster overall. With many equal jobs it wrote 4.9% fewer tokens per second than the simple queue, just inside the limit of 5%.
- MLX-LM became slower during the test, by more than the protocol proposes to accept. The difference was too large for that to change the result.

[ADR 0010](docs/adr/0010-g1-decision.md) has both results.

**What G2 and G4 showed.** The limits:

- With its default settings, Open WebUI was refused, because it sends tools.
- Seven of nine requests from Continue waited longer than 30 seconds and expired. The 7B model and VS Code left about 2.4 GB of 16 GB free.
- Memory pressure was simulated in the 8-hour run. Offline use was tested by blocking downloads, not with the network switched off.

There is no installer to download yet. [Packaging](docs/handoff/WP-24.md) says how to build one.

## What I learned

These points come from the decision records and the notes of each work package.

- **Writing the interfaces as code found gaps that the design document hid.** Two parts were both going to work out memory prices, and preallocated cache would have been counted twice. ([ADR 0001](docs/adr/0001-contract-refinements.md))
- **A library's cache can be larger than its arithmetic says.** In a random test of 720 steps on a tiny model, the batch cache of MLX-LM was above the calculated reservation in 425 steps, by up to 1.67 times. The backend now uses its own cache class that keeps to whole blocks. ([WP-04](docs/handoff/WP-04.md))
- **Reusable buffers are memory too.** Leaving out the buffers that a library keeps for later could break the budget. Counting them can make work wait for memory that only the engine can give back, so it also has to know when to release them. ([WP-07](docs/handoff/WP-07.md))
- **Fair turns have a price.** In simulated time, a long review beside many questions takes longer than in a simple queue, because the questions get four of five turns. Simulation says nothing about the size of this effect on a real Mac. ([WP-07](docs/handoff/WP-07.md))
- **A benchmark can be impossible to win or lose.** With questions too close together, every system is overloaded. With questions too far apart, the review is over before most arrive. The useful range is narrow and depends on the machine. ([Protocol](bench/results/m1/README.md))
- **Fix the rules before the first result.** The limits, the readings of unclear rules and the reference Mac were written down before any engine run. ([ADR 0010](docs/adr/0010-g1-decision.md))
- **Some failures cannot be caught.** On a Linux CPU, a refused allocation ends the process instead of raising an error. That is a good reason for a separate worker process. ([WP-04](docs/handoff/WP-04.md))

## Development

```bash
uv sync --extra mlx
uv run pytest tests/policy        # or the folder you changed
uv run ruff check . && uv run mypy && uv run lint-imports
```

| Folder | Holds |
| --- | --- |
| `src/engine_app/contracts` | Shared types and interfaces. Imports nothing else of the project |
| `src/engine_app/policy`, `memory`, `engine` | Decisions, memory prices and the loop that runs the model |
| `src/engine_app/backends`, `platforms` | MLX and llama.cpp, macOS, Linux and Windows |
| `src/engine_app/gateway`, `worker`, `ui`, `cli` | The API, the model process, the status page and the commands |
| `bench` | Benchmarks and the final test |
| `packaging`, `native` | Installers, and the pressure helper for macOS |
| `docs` | [Guides](docs/guide), [design](docs/PRD.md), [decisions](docs/adr) and [notes for each package](docs/handoff) |

The rules for working on this project are in [CLAUDE.md](CLAUDE.md). To add an operating system or a model library, write an adapter that passes the tests in `tests/conformance`.

## License

Copyright 2026 Mallank Gogri. Licensed under the [Apache License 2.0](LICENSE.md): you may use, change and share this code, also in commercial products, if you keep the license and the notices.

The models are not part of this repository. Their publishers list the ones in the catalog under Apache 2.0 as well, and `engine catalog` shows it. Other libraries keep their own licenses.
