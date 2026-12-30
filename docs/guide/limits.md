# Tested hardware and known limits

## Tested hardware

| Machine | What ran there | Result |
| --- | --- | --- |
| MacBook Air M4, 16 GB (reference Mac) | One 512-token question, three times, on unmodified MLX-LM with the 7B model, on battery | [Raw data](../../bench/results/m1/raw/speed-check). It measures the Mac, not this engine |
| The same Mac | The whole service with the 7B model: gates G1, G2 and G4, correctness, memory and simulated pressure | Passed. See [the gates](../PRD.md#gates) |
| Test machines of GitHub for macOS 15, Ubuntu 24.04 and Windows Server 2025 | The automatic tests, with a simulated or a tiny random model | They must pass before every merge. No GPU result |
| Linux machine without a GPU | Part of the backend tests with the 1.5B model | Correct replies. See [WP-04](../handoff/WP-04.md) |

**Not tested yet:** any NVIDIA GPU, a real model on Linux or Windows with the whole service, Windows 11 itself, real memory pressure on purpose, and the 14B model.

## Known limits

**Systems**

- macOS 15 or newer on Apple silicon, Linux on x86_64, and Windows 11 on x86_64.
- On Linux and Windows, one NVIDIA GPU that holds the whole model. Without one, llama.cpp uses the processor and is slow.
- There is no installer to download. The scripts in `packaging/` build one. Only the Linux package without GPU support was ever built and tried.

**Requests**

- Text only. No images, tools, `seed` or reuse of earlier prompts. A program that always sends tools is refused, see [Clients](clients.md).
- Several models can run at the same time and share one budget. They are fixed when the service starts, and all use the same model library.
- Queue limits count for each model, so one client can have 8 waiting requests in each.
- Only programs on the same machine can connect.
- A prompt and its reply together can have up to 32,768 tokens, if the budget allows it. The service never shortens them.
- The memory for the whole reply limit is reserved from the start. A lower `max_tokens` lets more requests run together.

**Memory**

- On a Mac with 16 GB, the 7B model leaves little room for other large programs. Next to VS Code, seven of nine requests of an editor waited longer than 30 seconds and expired. Close other programs, or try `coder-1.5b`.

**Behavior**

- A long background job can take longer than alone, because interactive and normal requests get more turns.
- Under critical memory pressure, the service cancels one request at a time, lowest class first. That reply is incomplete and says so.
- A reply can differ slightly between runs with other requests, because the group size can change rounding on a GPU. How often is not measured yet.
- Replies above temperature 0 are not repeatable.
- `engine calibrate` does not notice a running service. Stop the service first.
- A budget that was changed on the status page lasts until the service stops. The settings file stays as it is.
- The page's playground sends single questions without a history.

**Speed**

- Gate G1 passed for one workload on one Mac, at the second attempt. Short questions beside reviews got their first text sooner than with a simple queue or MLX-LM, but reviews took about twice as long as with the simple queue. The engine is not faster in general. See [ADR 0010](../adr/0010-g1-decision.md).

Every work package lists its own gaps in [docs/handoff](../handoff).
