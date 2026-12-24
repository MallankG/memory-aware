# memory-aware

A local service that shares one language model between several programs. It works out how much memory each request needs before it starts it, keeps room for short questions, and tells every client why it is waiting.

**Status: in development.** The service works from end to end with a simulated model. It uses MLX on a Mac, and llama.cpp on Linux and Windows. It has not yet run as a whole with a real model or on any GPU. See [tested hardware and known limits](docs/guide/limits.md).

**No speed claim.** The test that compares this engine with a simple queue and with MLX-LM (gate G1) has not passed. It has not been run yet.

## Why

A developer starts a long code review, then asks the editor a short question. The question should not have to wait until the review is done. If something does have to wait, the reason should be visible.

| Problem | What this service does |
| --- | --- |
| A long job blocks short ones | Every key has a class: interactive, normal or background. Classes take turns, and some memory and one group stay free for interactive work |
| Memory runs out in the middle of a reply | The full memory of a request, reply included, is reserved before it starts. A request that can never fit is refused at once |
| Nobody knows why nothing happens | Every wait has a reason, in the API and on the status page |
| Other programs need memory | The service slows down under memory pressure, says so, and recovers |
| Plans change while work is running | An operator can change the memory budget, pause a group or change the class of a request. A change that is not safe is refused, and running work stays as it is |

Other local servers already group requests and limit memory. Whether this one serves short questions better is what gate G1 has to show.

## Start on a Mac

You need macOS 15 or newer, Apple silicon and [uv](https://docs.astral.sh/uv/). The default model needs about 4 GiB of disk space and a Mac with 16 GB of memory.

```bash
uv sync --extra mlx
uv run engine pull coder
uv run engine calibrate coder
uv run engine key create editor --class interactive
uv run engine serve coder
```

Then open `http://127.0.0.1:9000` or connect a program. The guide explains each step.

| Guide | About |
| --- | --- |
| [Setup](docs/guide/setup.md) | macOS step by step, and what is different on Linux and Windows |
| [Clients](docs/guide/clients.md) | OpenAI Python client, curl, waiting, canceling, errors |
| [Hardware and limits](docs/guide/limits.md) | What was tested where, and what does not work |
| [Final test](docs/guide/final-test.md) | One command for all heavy tests |

## How it works

```text
programs, status page
        |
    Gateway    HTTP, keys, checks, streaming. Restarts the worker if it dies
        |
    Worker     owns the model
        |
    Engine     queue -> policy -> reservation -> one model step -> events
```

The policy is a pure function: the same state always gives the same decision. Everything that depends on the operating system or the model library sits behind two interfaces. [docs/PRD.md](docs/PRD.md) has the whole design, and [docs/adr](docs/adr) the decisions.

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

The rules for working on this project are in [CLAUDE.md](CLAUDE.md).

## License

No license has been chosen for this project yet. The models in the catalog are listed under Apache 2.0 by their publishers. `engine catalog` shows it.
