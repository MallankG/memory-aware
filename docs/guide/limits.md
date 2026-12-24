# Tested hardware and known limits

## Tested hardware

| Machine | What ran there | Result |
| --- | --- | --- |
| MacBook Air M4, 16 GB (reference Mac) | One 512-token question, three times, on unmodified MLX-LM with the 7B model, on battery | [Raw data](../../bench/results/m1/raw/speed-check). It measures the Mac, not this engine |
| Test machines of GitHub for macOS 15, Ubuntu 24.04 and Windows Server 2025 | The automatic tests, with a simulated or a tiny random model | They must pass before every merge. No GPU result |
| Linux machine without a GPU | Part of the backend tests with the 1.5B model | Correct replies. See [WP-04](../handoff/WP-04.md) |

**Not tested yet:** this engine with a real model on Metal, the whole service with a real model, any NVIDIA GPU, and the 14B model. The [final test](final-test.md) covers the first two on the reference Mac.

## Known limits

**Systems**

- Only macOS on Apple silicon can run the service. Linux, Windows and llama.cpp are in progress.
- There are no installers yet.

**Requests**

- Text only. No images, tools, `seed` or reuse of earlier prompts.
- One model at a time.
- Only programs on the same machine can connect.
- A prompt and its reply together can have up to 32,768 tokens, if the budget allows it. The service never shortens them.
- The memory for the whole reply limit is reserved from the start. A lower `max_tokens` lets more requests run together.

**Behavior**

- A long background job can take longer than alone, because interactive and normal requests get more turns.
- Under critical memory pressure, the service cancels one request at a time, lowest class first. That reply is incomplete and says so.
- A reply can differ slightly between runs with other requests, because the group size can change rounding on a GPU. How often is not measured yet.
- Replies above temperature 0 are not repeatable.
- `engine calibrate` does not notice a running service. Stop the service first.
- The page's playground sends single questions without a history.

**Speed**

- Gate G1 is open, so there is no claim that this engine is faster than a simple queue or than MLX-LM.

Every work package lists its own gaps in [docs/handoff](../handoff).
