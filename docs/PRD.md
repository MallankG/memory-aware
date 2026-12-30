# Memory-aware adaptive inference engine

Product requirements, version 2. Status: proposed.

A developer starts a long code review, then asks the editor a short question. The answer should start while the review is still running, and every client should be able to see whether its work is running, waiting or impossible to fit.

**Product decision.** Build a local service that shares one language model between several clients. It predicts the memory each request needs, groups work that fits well together, and keeps room for interactive requests. It runs on macOS, Linux and Windows behind one API.

## Contents

1. [Goals and boundaries](#1-goals-and-boundaries)
2. [Key terms](#2-key-terms)
3. [Architecture](#3-architecture)
4. [Platform support](#4-platform-support)
5. [Shared contracts](#5-shared-contracts)
6. [Requirements](#6-requirements)
7. [Memory model](#7-memory-model)
8. [Scheduling rules](#8-scheduling-rules)
9. [API](#9-api)
10. [Configuration and commands](#10-configuration-and-commands)
11. [Order of execution](#11-order-of-execution)
12. [Work packages](#12-work-packages)
13. [Verification and gates](#13-verification-and-gates)
14. [Risks and open decisions](#14-risks-and-open-decisions)
15. [Changes from version 1](#15-changes-from-version-1)

## 1. Goals and boundaries

| User | Need | Outcome we can observe |
| --- | --- | --- |
| Developer | Ask a short question during a long review | The reply starts before the review ends, even with a chat also open |
| Local AI user | Keep chatting while other apps need memory | The service slows new work and says why |
| Integration author | Connect a client without a custom runner | A documented chat API streams text and returns useful errors |

**Why this and not an existing server.** Other local servers already batch requests and limit memory. This product must win on two things: decisions the user can understand, and fair service when short and long work compete. Gate G1 tests the second claim before the rest is built.

**In scope.** Text chat, memory budgets, priority classes, continuous batching, streaming, cancellation, a local status page, three operating systems, and a path to several models.

**Out of scope.** Training, serving other machines, tool execution, images, file indexing, reuse of prompts between requests, saving cache to disk, and changing cache precision. The engine never silently shortens a prompt or a reply limit.

**Design principles**

1. **Policy is pure.** Scheduling is a function from a snapshot to a plan. It does no I/O and never knows the operating system or the model library.
2. **Differences live in adapters.** Model libraries and operating systems sit behind two interfaces. New support means a new adapter, not edits to the core.
3. **Limits come from capacity.** Group, row and queue limits are configuration with derived defaults. No constant assumes one machine or one model.
4. **Every decision has a reason code.** The same code appears in the API, the status page and the tests.
5. **Fail visibly.** Partial output is never presented as complete.

## 2. Key terms

| Term | Meaning |
| --- | --- |
| Token | A small piece of text the model reads or writes |
| KV cache | Memory the model keeps for every token of an active request |
| Prefill | Reading the prompt, done in chunks |
| Decode | Writing the reply, one token per step |
| Row | One active request inside a group |
| Group | Rows the model advances together in one step |
| Padding | Cache positions reserved but unused because rows differ in length |
| Pool | One separately limited memory area, such as GPU memory or system RAM |
| Class | Service priority: interactive, normal or background |
| Gateway | The process that handles HTTP, keys and queues |
| Worker | The process that owns one loaded model and its device memory |

## 3. Architecture

```text
clients, status page, CLI
          |
      [Gateway]  HTTP, keys, validation, streaming, worker supervision
          |  versioned local messages
      [Worker]   one per loaded model
          |
      [Engine]   queue -> policy -> ledger -> execute one step -> events
        |     \
 [ModelBackend] [Platform]
  MLX, llama.cpp  macOS, Linux, Windows
```

| Module | Responsibility | Must never |
| --- | --- | --- |
| `contracts` | Shared types, interfaces, reason and error codes | Import any other project module |
| `policy` | Decide admissions, placement, next group and victims | Do I/O, read a clock, or import a backend |
| `memory` | Price layouts, keep the reservation ledger | Touch the device |
| `engine` | Run the decision loop and be the only owner of device state | Handle HTTP |
| `backends/*` | Load and step a model, report its cache geometry | Make scheduling choices |
| `platforms/*` | Memory readings, pressure, paths, file safety, process control | Contain product rules |
| `worker` | Host the engine in its own process | Read client keys |
| `gateway` | API, authentication, streaming, worker supervision | Import a model library |

**Why a separate worker process.** A device failure cannot take down the API. The gateway can report it and restart the worker. It also makes several models or devices possible later without changing the engine. Version 1 of the service runs one worker.

**Dependency rule.** Every module may import `contracts`. `engine` may also import `policy` and `memory`. Only `worker` selects a backend, and only `worker`, `gateway` and `cli` select a platform. CI rejects other imports.

### Request states

| State | Moves to | Notes |
| --- | --- | --- |
| validating | queued, rejected | Counting tokens and checking limits |
| queued | prefill, canceled, expired, failed | Holds no device cache |
| prefill | decode, paused, canceled, failed | Cache is reserved in full |
| decode | completed, paused, canceled, failed | One reply per request |
| paused | prefill, decode, canceled, failed | Keeps its reservation |
| completed, canceled, failed, expired, rejected | none | Final. The first final event wins |

### Repository layout

```text
src/engine_app/
  contracts/  policy/  memory/  engine/
  backends/{fake,mlx,llamacpp}/
  platforms/{fake,common,macos,linux,windows}/
  worker/  gateway/{app,chat,operator,auth}/  catalog/  config/  cli/  ui/
native/macos/        pressure helper
bench/               traces, replay, reports
packaging/           per-OS packaging
tests/<module>/      tests for that module only
tests/conformance/   shared adapter suites
tests/e2e/           whole-service tests
docs/adr/            decision records
docs/handoff/        one note per work package
```

## 4. Platform support

| Tier | Target | Backend | Promise |
| --- | --- | --- | --- |
| 1 | macOS 15 or newer, Apple silicon | MLX on Metal | All gates pass, including performance |
| 2 | Linux x86_64, NVIDIA GPU | llama.cpp on CUDA. MLX on CUDA is a candidate | Functional and safety gates pass. Performance is reported |
| 2 | Windows 11 x86_64, NVIDIA GPU | llama.cpp on CUDA | Same as Linux |
| 3 | Any of the above without a supported GPU | llama.cpp or MLX on CPU | Works for development. No speed promise |

Reasons for this choice:

- MLX 0.33.0 publishes CUDA packages for Linux only. Its Windows wheel has no published GPU extra, so Windows needs a second backend.
- llama.cpp covers all three systems and stores its cache differently. Supporting both proves the backend interface is general.
- MLX-LM runs on Linux CPU, so most MLX adapter tests can run in ordinary CI without a Mac.

### What changes by operating system

| Concern | macOS | Linux | Windows |
| --- | --- | --- | --- |
| Memory pools | One unified pool | GPU pool and host pool | GPU pool and host pool |
| Process memory | Physical footprint | Proportional or resident set, plus cgroup usage | Private bytes |
| Available memory | System estimate | `MemAvailable`, capped by the cgroup limit | Available physical memory and commit limit |
| GPU memory | MLX counters | NVML plus backend counters | NVML plus backend counters |
| Pressure signal | Dispatch memory pressure source | Pressure stall information | Low-memory resource notification |
| Private files | Mode 0600 and 0700 | Mode 0600 and 0700 | Access list limited to the current user |
| Stop signal | SIGTERM | SIGTERM | Console control event |
| Directories | From `platformdirs` | From `platformdirs` | From `platformdirs` |

A missing optional signal lowers confidence. It never causes a crash. Without a pressure signal, the platform uses available memory alone and reports `pressure_source: estimated`.

### Adding a platform or backend

A new adapter is complete when it passes the shared conformance suite, publishes its capabilities, and has a calibration profile. No change to `policy`, `memory`, `engine` or `gateway` should be necessary. If one is, the contract is wrong and needs a decision record.

## 5. Shared contracts

These definitions are built first and then frozen. Everything else depends on them. Names may gain fields, but the meaning here is binding.

The code in `src/engine_app/contracts/` is the source of truth. This table says where to look.

| File | Defines |
| --- | --- |
| `enums.py` | Classes, states and their legal moves, pressure levels, finish reasons, reason codes |
| `errors.py` | Public error codes with HTTP status, and the exceptions a backend may raise |
| `memory.py` | `Pool`, `RowShape`, `GroupShape`, `Operation`, `CacheGeometry`, and `MemoryModel`, which prices layouts |
| `requests.py` | Messages, sampling, `ModelRef`, `Limits`, `Settings`, `Catalog` |
| `backend.py` | `ModelBackend`, `Tokenizer`, `Capabilities`, `StepResult` |
| `platform.py` | `Platform`, `Clock`, readings, pressure events and marks |
| `policy.py` | `Snapshot`, `Plan` and the three policy functions |
| `messages.py` | Gateway and worker messages, and their framing |
| `status.py` | The status report used by the worker, the status route and the status page |
| `gateway.py` | `Authenticator`, `WorkerClient`, `RequestRegistry`, `GatewayContext` |

The policy has three pure functions, exported from `engine_app.policy`:

```python
def decide(snapshot: Snapshot, limits: Limits, memory: MemoryModel) -> Plan: ...
def check_alone(shape, facts, limits, memory) -> Bytes | None: ...
def update_pressure(state, reading, marks) -> PressureState: ...
```

- `Snapshot` holds the time, waiting requests, groups, memory facts, pressure, class-cycle position and configuration generation. It holds no text and no token IDs. It can be saved as JSON and replayed.
- `Plan` holds expirations, at most one victim, admissions with placement, the next group and chunk size, and one reason code per considered request.
- `StepResult` lists, per row, prompt tokens consumed, token IDs produced and the finish reason. It says exactly which rows advanced.
- A backend reports its `CacheGeometry`. It does not price plans. `memory` turns the geometry and calibration data into prices, so there is one pricing implementation.
- The platform reports system memory. The backend reports memory on a separate GPU, because only it can see that.
- The backend stops a row on end tokens and on the reply limit. The engine handles stop strings, because they are text.

### Messages between gateway and worker

Messages are length-prefixed JSON over the worker's standard input and output. Library output goes to standard error. Every message has `protocol_version`, `type` and `request_id` where relevant.

| Direction | Types |
| --- | --- |
| Gateway to worker | `hello`, `load`, `submit`, `cancel`, `set_class`, `pause_group`, `resume_group`, `preview_budget`, `apply_budget`, `get_status`, `drain` |
| Worker to gateway | `ready`, `state`, `queued`, `admitted`, `delta`, `finished`, `failed`, `status`, `reply`, `heartbeat` |

The worker applies the chat template and counts tokens on a separate thread, because only it holds the tokenizer. The gateway checks everything that does not need the tokenizer.

A version mismatch stops startup with a clear message. Unknown fields are ignored. Unknown types are an error.

### Reason codes

`admitted_join`, `admitted_new_group`, `wait_memory`, `wait_interactive_reserve`, `wait_group_slot`, `wait_row_slot`, `wait_padding`, `wait_pressure`, `wait_protected_request`, `wait_exclusive`, `reject_context`, `reject_budget`, `reject_queue_full`, `expired`, `canceled_client`, `canceled_operator`, `canceled_pressure`, `canceled_slow_consumer`, `canceled_shutdown`, `failed_device`, `failed_worker`.

### Test doubles delivered with the contracts

- **Fake backend.** Produces scripted tokens, uses simulated memory pools, supports both cache layouts, and can inject failures and memory spikes.
- **Fake platform.** Replays memory readings and pressure events on a fake clock.
- **Fake worker.** Speaks the message protocol from a script, so the gateway can be built without an engine.
- **Fake memory model and gateway parts.** Let the policy, chat routes and operator routes be built before their neighbours exist.

## 6. Requirements

Each requirement has one owner in section 12. "M" is the milestone that delivers it.

### Memory and admission

| ID | M | Requirement | Acceptance check |
| --- | --- | --- | --- |
| MEM-1 | 1 | Price a whole group layout before admitting. Include the full reply limit and padding | The worked example in section 7 matches to the byte |
| MEM-2 | 1 | Check every pool separately. A plan must fit in all of them | A plan that fits system RAM but not the GPU is refused |
| MEM-3 | 1 | Reserve before device work. Release exactly once, after cleanup | Randomized races of finish, cancel and failure always return the ledger to baseline |
| MEM-4 | 1 | Compare predicted and measured peaks. Raise a low estimate at once | After an injected spike, the next similar plan reserves at least that much |
| MEM-5 | 1 | Classify a request that cannot fit even alone as impossible, not waiting | The rejection includes the estimated minimum budget |
| MEM-6 | 2 | Offer an automatic budget and validate overrides | Out-of-range values fail with the allowed range |
| MEM-7 | 2 | Check the predicted load peak before opening weights, then measure the idle baseline | An oversized profile fails before any weight file is opened |

### Scheduling

| ID | M | Requirement | Acceptance check |
| --- | --- | --- | --- |
| SCH-1 | 1 | Keep first-come order within a class. Skip only what cannot start now | Equal arrival times give a repeatable order |
| SCH-2 | 1 | Keep a group, a row and memory available for interactive work | With a review and a normal chat active, an interactive request within the reserve size is admitted at the next step boundary |
| SCH-3 | 1 | Prefer joining when memory is comfortable. Minimize memory only when it is tight | A 512-position request joins a 768-position group while memory is comfortable |
| SCH-4 | 1 | Reject a join when padding is above 25% | Exactly 25% is accepted and the next value above is not |
| SCH-5 | 1 | Protect a request that has been skipped too often without blocking interactive work | A large background job eventually starts under a steady stream of small jobs. Interactive requests still use their reserve |
| SCH-6 | 1 | Share steps between classes by weight and rotate within a class | With interactive and background groups ready, five turns give four and one |
| SCH-7 | 1 | Yield after every prefill chunk | A long prompt gives a scheduling opportunity after each chunk |
| SCH-8 | 1 | Decide identically for identical input | Replaying a saved snapshot gives the same plan and reasons on every OS |

### Pressure and failure

| ID | M | Requirement | Acceptance check |
| --- | --- | --- | --- |
| PRS-1 | 1 | Under constrained pressure, stop admitting, shrink chunks and release unused memory | A warning reduces the next chunk and queued work stays queued |
| PRS-2 | 1 | Under critical pressure, cancel one victim, clean up, then measure again | One event cancels only the victims needed. Other replies are unchanged |
| PRS-3 | 1 | Recover without flapping and without getting stuck | Alternating readings do not reopen admission. A steady safe state always does |
| PRS-4 | 2 | Restart a failed worker with backoff and report interrupted requests | Killing the worker during a stream gives an error event, then the service becomes ready again |
| PRS-5 | 2 | Treat stale or missing sensors as reduced confidence | Stopping the pressure source shows the missing signal and applies the conservative rule |

### Service

| ID | M | Requirement | Acceptance check |
| --- | --- | --- | --- |
| API-1 | 2 | Serve the chat subset in section 9, streaming and complete | Both modes return the same text and token counts for the same tokens |
| API-2 | 2 | Let a waiting client identify, inspect and cancel its own request | A client cancels a queued request using the ID it supplied |
| API-3 | 2 | Return stable errors that say what to change | Every error code has a test and no message includes prompt text |
| API-4 | 2 | Stream only valid Unicode and never a success marker after an error | A character split across tokens is rebuilt correctly |
| API-5 | 2 | Limit body size, parsing work, queue length and slow readers | One stalled reader is canceled and other streams continue |
| API-6 | 2 | Cancel on disconnect, including during prefill | Prompt processing stops at the next step after a disconnect |
| SEC-1 | 2 | Listen on loopback only. Check Host and browser Origin | Unexpected values are refused. `localhost` and `127.0.0.1` both work |
| SEC-2 | 2 | Give each client its own key and class. Keep operator access separate | A client sees 404 for another client's request |
| SEC-3 | 2 | Store only key verifiers. Support revocation | Revoking a key ends its queued and active work |
| SEC-4 | 2 | Keep prompts and replies out of logs, metrics and files | Searching all output for a unique marker finds nothing |
| MOD-1 | 2 | Download only on request, verify every file, publish atomically and load offline | An interrupted or damaged download never becomes loadable |
| MOD-2 | 2 | Select the model file that suits the backend | The same alias resolves to MLX files on a Mac and GGUF files on Windows |
| UI-1 | 2 | Show capacity, active work, queue and the reason for each wait | A user can name the blocker without reading logs |
| UI-2 | 2 | Provide a small playground with Stop | Interrupted text is labeled Incomplete |
| UI-3 | 2 | Work by keyboard and at 200% zoom | Send, inspect and cancel are possible with the keyboard alone |
| OBS-1 | 2 | Record queue, prefill and first-text times and a limited history | A replay with a known delay reports that delay |

### Platforms, scale and operations

| ID | M | Requirement | Acceptance check |
| --- | --- | --- | --- |
| PLT-1 | 3 | Pass the platform conformance suite on all three systems | The suite is green on each OS in CI |
| PLT-2 | 3 | Pass the backend conformance suite with both backends | The same cases pass for MLX and llama.cpp |
| PLT-3 | 3 | Respect container memory limits on Linux | Inside a 4 GiB container, the budget derives from 4 GiB |
| PLT-4 | 3 | Install, run and remove cleanly on each OS | A clean machine reaches a first answer using the written steps |
| SCL-1 | 4 | Run several workers and route by model alias | Two models answer at once within one shared budget per pool |
| SCL-2 | 4 | Keep decisions fast at larger limits | See gate G4 |
| OPS-1 | 4 | Preview and apply a new budget while running | An unsafe reduction returns 409 and changes nothing |
| OPS-2 | 4 | Change a queued request's class. Pause and resume a group | A paused group produces no tokens and resumes without a repeat |
| OPS-3 | 4 | Export Prometheus metrics and a sanitized diagnostic file | Labels stay bounded and the export contains no secrets or text |

## 7. Memory model

Use whole bytes in decisions. Show MiB to people.

### Dense layout, used by MLX

```text
Bytes per token = 2 x layers x KV heads x head width x bytes per value
Row capacity    = 256 x ceil((prompt + reply limit) / 256)
Group bytes     = rows x largest row capacity x bytes per token
Padding share   = 1 - sum(row capacities) / (rows x largest row capacity)
```

The block size of 256 comes from the MLX-LM 0.32.2 cache code. Each adapter supplies its own value.

### Cell layout, used by llama.cpp

The cache is reserved when the model loads, so it belongs to the baseline. Rows use cells from that fixed supply. Padding is zero. The cost model treats free cells as the limit and maps them to bytes for display. The llama.cpp package confirms this accounting against the pinned release.

### Does a plan fit?

The cache cells of a llama.cpp model form their own pool of kind `cells`, with no margin and no temporary memory. They are already part of W in the GPU pool, so counting K there as well would count them twice.

Evaluate this for every other pool:

```text
Projected peak = max(W + K, A + max(0, K - L)) + T + H
```

| Symbol | Meaning |
| --- | --- |
| W | Idle memory after loading and warm-up |
| K | All reserved cache, including the proposed plan |
| A | Memory in use now |
| L | Live cache bytes known to be inside both A and K. Use 0 if unsure |
| T | Largest temporary memory of the next operation |
| H | Safety margin: the larger of 384 MiB or 10% of the pool budget, rounded up |

T is the larger of 256 MiB or the calibrated peak plus 20%. Calibrate prefill, decode, join, row removal and the change from prefill to decode. If a shape has no data, use the next larger calibrated shape. If none exists, do not run it.

### Worked example

A 1.5B reference model has 28 layers, 2 KV heads, head width 128 and 2-byte values. That is 28,672 bytes, or 28 KiB, per token. One review has 8,192 prompt tokens and three questions have 512 each. All allow 256 reply tokens.

| Plan | Positions per row | Reserved cache |
| --- | ---: | ---: |
| One group of four | 8,448 | 924 MiB |
| Review alone | 8,448 | 231 MiB |
| Three questions together | 768 | 63 MiB |
| Two groups in total | varies | 294 MiB |

One group wastes 68.2% of its positions, so SCH-4 rejects it. With a 3,072 MiB budget, W and A of 1,792, L of 0, T of 384 and H of 384, one group needs 3,484 MiB and two groups need 2,854 MiB.

### Automatic budget

| Pool | Default | Allowed range |
| --- | --- | --- |
| Unified | 50% of RAM | 1,024 MiB to 75% of RAM |
| GPU | 80% of GPU memory, less what other programs use at startup | 1,024 MiB to 95% |
| Host, beside a GPU | 25% of RAM | 1,024 MiB to 75% |

On Linux, "RAM" means the smaller of physical memory and the container limit.

### Models

| Role | Model, 4-bit | Cache per token | One full 32,768-token row | MLX weights | GGUF weights |
| --- | --- | ---: | ---: | ---: | ---: |
| Development and CI | Qwen2.5-Coder 1.5B | 28 KiB | 896 MiB | 828 MiB | 1,066 MiB |
| Default | Qwen2.5-Coder 7B | 56 KiB | 1,792 MiB | 4,086 MiB | 4,466 MiB |
| Memory stress | Qwen2.5-Coder 14B | 192 KiB | 6,144 MiB | 7,925 MiB | 8,572 MiB |

Sizes and shapes come from the published model files. The MLX files are in `mlx-community` and the GGUF files (Q4_K_M) are in `Qwen`. All six repositories list the Apache 2.0 license. The two formats use different 4-bit methods, so the same alias can give slightly different answers on different systems. The catalog must say so.

Starting revisions for WP-12 to pin:

| Model | MLX | GGUF |
| --- | --- | --- |
| 1.5B | `b3252a2f97102b1fb1571fec2c9b27219a8536be` | `f86cb2c1fa58255f8052cc32aeede1b7482d4361` |
| 7B | `019cc73c45c770444708a6dd8690c66243cc5c80` | `13fb94bfda8c8cf22497dc57b78f391a9acb426a` |
| 14B | `29efdbab55a161237ab1e432a3abaf6c7ae2b477` | `d0a692ef765eefbf2fabb130b3cb2e8917e3d225` |

The smallest model cannot prove this product. Using the worked example's figures, four full rows need about 6,580 MiB on a 16 GB Mac, below its 8,192 MiB automatic budget. Memory benchmarks must use the 14B model on a machine with at least 24 GB, or the 7B model with 16 GB, or a deliberately low budget.

## 8. Scheduling rules

### Limits and reserves

| Setting | Default | Rule |
| --- | --- | --- |
| `max_active` | 8, or less if the backend requires it | Rows across all groups |
| `max_groups` | 3, or less if the backend requires it | One possible group per class |
| Reserved interactive groups | 1 when `max_groups` is 2 or more | Other classes cannot use it |
| Reserved interactive rows | `ceil(max_active / 8)` when `max_active` is 2 or more | Other classes cannot use them |
| Background groups | At most `max(1, max_groups - 2)` | Leaves room for normal chat |
| Interactive memory reserve | One request of 2,048 prompt and 512 reply tokens | Must still fit after admitting other classes |

A non-interactive request that fits only without the interactive memory reserve is marked `wait_exclusive`. It starts only when the engine is idle. It may expire, because it has no promise of service while interactive work continues. The status view says so.

### Decision order

Run this after each completed model step and whenever a new event arrives while idle.

1. Apply cancellations, finish safe cleanup and expire old requests.
2. Read memory and pressure. Critical pressure is handled before anything else.
3. Consider the protected request, then classes in cycle order, then arrival order. Admit one at a time and update the ledger after each.
4. Choose placement using the rule below.
5. Choose the next group and check that its next step fits.
6. Run one step, synchronize as the backend requires, compare measurements and send events.

### Placement

1. Rows may join only with the same model, cache type and class. Sampling settings and stop text are handled per row and do not need to match.
2. Discard joins above 25% padding and plans that do not fit.
3. If a join keeps the projected peak at or below 85% of every pool budget, choose the join with the least padding.
4. Otherwise choose the feasible plan with the lowest projected peak, whether it is a join or a new group.
5. Break ties by lowest group ID.

For two requests of 768 and 512 positions, a join reserves 1,536 positions and separate groups reserve 1,280. Padding is 16.7%. Join while memory is comfortable and keep the other group free. Separate them when memory is tight.

### Turns

Cycle through interactive, normal, interactive, background, interactive, normal, interactive. Skip classes with nothing ready. Within a class, run the group that has waited longest since its last step. Shares count turns, not seconds.

### Protection from starvation

Count each younger request admitted ahead of a waiting one. At eight, protect the oldest such request. Until it starts or leaves, younger normal and background work must wait. Interactive work may continue, but only within its reserve. Protection does not apply to `wait_exclusive` requests.

### Queue limits

At most 32 waiting requests, 8 per client and 131,072 waiting prompt tokens by default. All are configurable. Waiting time depends on class: 30 seconds for interactive, 120 for normal and 1,800 for background.

### Pressure

| State | Enter when any is true | Action |
| --- | --- | --- |
| Constrained | Native warning, available memory below the platform's low mark, use above budget, or a sensor older than 2 seconds | Keep accepting into the queue. Admit nothing. Use 64-token chunks. Release unused memory |
| Critical | Native critical signal, available memory below the critical mark, or an allocation failure | Return 503 to new requests. Release memory, then cancel one victim at a time |
| Unknown | Core readings missing | Do not run steps. Keep status and cancellation working |

- Starting marks are 15% and 8% available. Each platform profile sets its own after measurement.
- Choose the victim from the lowest active class, then by most memory actually recovered, then newest.
- Normal recovery needs five healthy readings in a row at 250 ms spacing, with 20% available. Then admit one request and check again.
- To avoid getting stuck, after 60 seconds with no native warning, own use within budget and available memory above the low mark, admit one request as a trial even if 20% is not reached.
- Normal prefill chunks are 256 tokens.

## 9. API

Base address: `http://127.0.0.1:9000`. Authenticate with a bearer key. Routes under `/v1` follow the OpenAI Chat Completions shape.

### POST /v1/chat/completions

| Field | Accepted | Default |
| --- | --- | --- |
| `model` | A loaded alias | Required |
| `messages` | 1 to 128 text messages. An optional first system message, then user and assistant turns, ending with user | Required |
| `messages[].content` | Text, or a list of text parts, which are joined in order | Required |
| `max_tokens`, `max_completion_tokens` | 1 up to the catalog limit. Not both | 1,024 |
| `temperature`, `top_p` | 0 to 2, and above 0 up to 1 | Set in the model catalog |
| `stop` | Up to 4 strings | None |
| `stream`, `stream_options.include_usage` | Boolean | False |

Some clients always send fields that have no effect at their neutral value. Accept these only at that value: `n` = 1, `presence_penalty` = 0, `frequency_penalty` = 0, `logprobs` = false, empty or null `tools`, `response_format` of type text. Accept and ignore `user`. Any other field returns 400 and names the field.

### Knowing that a request is waiting

- A client may send `X-Request-ID`: 1 to 64 letters, digits, dots, dashes or underscores. Reusing an ID that the same key still has on record returns 409.
- The service returns the ID on every response. It creates one if the client did not.
- By default, HTTP success headers wait for admission, so an expired request gets a real error status.
- A streaming client may send `X-Queue-Events: 1`. Headers are then sent at once, and server-sent event comments such as `: queued reason=wait_memory` keep the connection alive. Later failures arrive as an error event.
- `X-Request-Priority` may lower a key's class but never raise it.

### Other routes

| Route | Access | M | Purpose |
| --- | --- | --- | --- |
| `GET /v1/models` | Client | 2 | Loaded aliases |
| `GET /healthz` | Public | 2 | The gateway process is alive |
| `GET /readyz` | Public | 2 | 200 when requests can be accepted, including into the queue |
| `GET /api/requests` | Client or operator | 2 | Own requests, or all for the operator |
| `GET /api/requests/{id}` | Owner or operator | 2 | State, reason, counts and times |
| `DELETE /api/requests/{id}` | Owner or operator | 2 | Cancel. 202 while stopping, 200 if already finished |
| `GET /api/status` | Operator | 2 | Pools, groups, queue, sensors, last decisions |
| `PATCH /api/requests/{id}` | Operator | 4 | Change a queued request's class |
| `POST /api/groups/{id}/pause`, `/resume` | Operator | 4 | Pause or resume. Needs the group version in `If-Match` |
| `PUT /api/settings` | Operator | 4 | Preview or apply a budget. Needs the current generation |
| `GET /metrics`, `GET /api/diagnostics` | Operator | 4 | Metrics and sanitized export |

IDs are unique per client. Operator routes use the internal ID shown in the status response.

### Errors

```json
{
  "error": {
    "type": "invalid_request_error",
    "code": "budget_exceeded",
    "message": "This request needs about 5,200 MiB. The budget is 4,096 MiB.",
    "param": "max_tokens"
  },
  "request_id": "req_example",
  "retryable": false
}
```

| Status | Codes |
| --- | --- |
| 400 | `invalid_request`, `unsupported_field` |
| 401, 403 | `invalid_key`, `insufficient_scope` |
| 404 | `model_not_found`, `request_not_found` |
| 409 | `duplicate_request_id`, `request_canceled`, `stale_version`, `unsafe_budget`, `invalid_state` |
| 413 | `body_too_large` |
| 422 | `context_exceeded`, `budget_exceeded` |
| 429 | `queue_full`, `queue_expired`, `intake_full`. Includes `Retry-After` |
| 500 | `engine_error` |
| 503 | `loading`, `critical_pressure`, `draining`, `device_unavailable` |

After streaming starts, a failure is sent as a final data frame with the same envelope, and the stream closes without `[DONE]`.

### Intake limits

Body size is 4 MiB, large enough for a full context of text. Allow two tokenization jobs and eight waiting bodies. Each stream may hold 64 unsent events or 256 KiB. All are configurable.

## 10. Configuration and commands

```toml
model = "coder"
port = 9000
budget = "auto"          # or whole MiB

[limits]
max_active = 8
max_groups = 3
queue_requests = 32

[queue_timeout_s]
interactive = 30
normal = 120
background = 1800
```

Order of precedence: defaults, file, environment, command line. Unknown keys are errors. Secrets are never stored in this file. On machines with more than one pool, `budget` may be a table keyed by pool ID.

| Command | Purpose | M |
| --- | --- | --- |
| `engine doctor` | Check OS, backend, GPU, disk and permissions | 2 |
| `engine catalog`, `engine list` | Available models, installed models | 2 |
| `engine pull ALIAS`, `engine remove ALIAS` | Download and verify, or delete | 2 |
| `engine serve ALIAS` | Run in the foreground | 2 |
| `engine key create NAME --class CLASS`, `key revoke`, `key show-admin`, `key reset-admin` | Manage access | 2 |
| `engine bench TRACE` | Replay a trace and write a report | 1 |
| `engine calibrate ALIAS` | Measure temporary memory on this machine | 2 |

## 11. Order of execution

Work moves through five milestones. Packages in the same wave do not depend on each other and may proceed at the same time. A wave starts when everything it depends on has merged.

| Milestone | Wave | Packages | Outcome |
| --- | --- | --- | --- |
| **M0 Foundation** | 0 | WP-01 | Contracts, fakes and CI are ready and frozen |
| **M1 Prove it** | 1 | WP-02, WP-03, WP-04, WP-05, WP-06 | Policy, memory, MLX, benchmark and macOS parts work alone |
| | 2 | WP-07 | The engine loop joins them |
| | 3 | WP-08 | **Gate G1.** Continue, adjust or stop. Postponed to the final tests, see section 13 |
| **M2 Usable service** | 4 | WP-09, WP-10, WP-11, WP-12, WP-13, WP-14 | Service parts work against fakes |
| | 5 | WP-15 | **Gate G2.** Whole service on macOS |
| **M3 Every OS** | 6 | WP-16, WP-17, WP-18 | Second backend, Linux and Windows |
| | 7 | WP-19 | **Gate G3.** Three operating systems |
| **M4 Scale and operate** | 8 | WP-20, WP-21, WP-22 | Several models, live controls, diagnostics |
| | 9 | WP-23 | **Gate G4.** Load and endurance |
| **M5 Release** | 10 | WP-24, then WP-25 | Installers, documentation and final acceptance |

```text
WP-01 -+- WP-02 -+
       +- WP-03 -+
       +- WP-04 -+- WP-07 - WP-08 [G1] -+- WP-09..14 - WP-15 [G2] -+
       +- WP-05 -+                                                 |
       +- WP-06 -+                                                 |
  +----------------------------------------------------------------+
  +- WP-16, 17, 18 - WP-19 [G3] - WP-20, 21, 22 - WP-23 [G4] - WP-24 - WP-25
```

### Working agreement

1. **One package, one branch, one pull request.** Merge only when its checks pass.
2. **Edit only owned paths.** Section 12 lists them. No path has two owners in one wave.
3. **Contracts are frozen after WP-01.** A change is its own small pull request with a decision record in `docs/adr/`. Affected packages rebase after it merges.
4. **Depend on contracts, not on unfinished work.** Use the supplied fakes until integration.
5. **No shared registration files.** Commands, routes, backends and platforms are discovered from their folders. `discovery.py` describes the file names. WP-01 declares all planned dependencies, so later packages should not edit the lockfile. A new dependency follows rule 3.
6. **Integration packages fix wiring, not design.** WP-07, WP-15 and WP-19 may fix defects in earlier modules. Each fix needs a test in that module.
7. **Leave a handoff note.** Each package adds `docs/handoff/WP-NN.md` with what works, how to run it, known gaps and any difference from this document.
8. **State what was not tested.** Hardware results name the machine. A check skipped for lack of hardware is reported as skipped, never as passed.

## 12. Work packages

Every package also owns `tests/<its module>/` and its handoff note. "Needs" lists special hardware. All others run on any development machine. The common check for every package is formatting, type checking, import rules and its own tests on all three systems, unless the module is specific to one.

### M0 Foundation

**WP-01 Contracts and skeleton**
- Depends on: nothing
- Owns: `src/engine_app/contracts/`, `backends/fake/`, `platforms/fake/`, `worker/fake.py`, `gateway/{factory,deps,fake}.py`, `gateway/health/`, `cli/{main,version}.py`, `discovery.py`, `pyproject.toml`, lockfile, CI, `tests/conformance/`
- Deliver: every type and message in section 5, three fakes, folder discovery, both conformance suites, import rules, CI on macOS, Linux and Windows
- Done when: the fakes pass the conformance suites on all three systems, and a sample command and route are discovered without editing a shared file

### M1 Prove it

**WP-02 Scheduling policy**
- Depends on: WP-01
- Owns: `policy/`
- Covers: SCH-1 to SCH-8, PRS-1 to PRS-3 as decisions
- Deliver: the pure `decide` function from section 8
- Done when: each rule has a named test, and randomized tests show no plan exceeds a budget, breaks a reserve or changes on replay

**WP-03 Memory model and ledger**
- Depends on: WP-01
- Owns: `memory/`
- Covers: MEM-1 to MEM-5
- Deliver: dense and cell cost models, projected peak per pool, ledger, calibration tables and correction of low estimates
- Done when: section 7 matches exactly, and randomized release races return to baseline

**WP-04 MLX backend**
- Depends on: WP-01
- Owns: `backends/mlx/`
- Needs: Apple silicon for Metal results. Ordinary tests use Linux CPU
- Deliver: the `ModelBackend` and `Tokenizer` for MLX-LM, one `BatchGenerator` per group with shared weights
- Watch for: `next()` can advance decode and prefill together. The next token is computed ahead, so synchronize before measuring or removing. Each `BatchGenerator` changes the process wired-memory limit when created and restores it when closed, so the adapter must own that limit once for all groups
- Done when: the conformance suite passes, removing the middle of three rows leaves the others unchanged, and any difference between grouped and separate output is measured and explained

**WP-05 Traces and benchmark**
- Depends on: WP-01
- Owns: `bench/`, `cli/bench.py`
- Deliver: seeded traces (mixed, padding-heavy, uniform, three-class, overload), replay with fixed arrival times, a first-in-first-out control, a runner for unmodified MLX-LM, and a report with raw values
- Done when: two replays on the fake backend give the same report, and failed requests are never counted as fast ones

**WP-06 macOS platform**
- Depends on: WP-01
- Owns: `platforms/macos/`, `platforms/common/`, `native/macos/`
- Needs: a Mac
- Deliver: physical footprint, available memory, pressure helper with heartbeat, private files, paths and process stop
- Done when: the platform suite passes and stopping the helper is reported within 2 seconds

**WP-07 Engine loop**
- Depends on: WP-02 to WP-06
- Owns: `engine/`
- Deliver: the decision loop, single device owner, state machine, cancellation, victim handling and events
- Done when: the overload trace passes on the fake backend with injected failures, and the mixed trace completes on MLX

**WP-08 Proof benchmark**
- Depends on: WP-07
- Owns: `bench/results/m1/`, `docs/adr/0010-g1-decision.md`
- Needs: the reference Mac
- Deliver: gate G1 results and a written decision
- Done when: the decision is recorded with raw data, including any failed run

### M2 Usable service

**WP-09 Worker and supervisor**
- Depends on: WP-07, G1
- Owns: `worker/` except `fake.py`, `gateway/app/`
- Covers: PRS-4, PRS-5, MEM-7
- Deliver: worker process, tokenization thread, message transport, load states, restart with backoff, drain and gateway startup
- Done when: a killed worker produces failed requests and then recovers, on all three systems with the fake backend

**WP-10 Chat API**
- Depends on: WP-01, G1
- Owns: `gateway/chat/`
- Covers: API-1 to API-6
- Deliver: validation, streaming, request IDs, queue events, errors and intake limits, tested against the fake worker
- Done when: the OpenAI Python client works, every error code is tested, and streams survive splitting at every byte

**WP-11 Keys, configuration and local security**
- Depends on: WP-01, G1
- Owns: `gateway/auth/`, `config/`, `cli/key.py`
- Covers: SEC-1 to SEC-4, MEM-6
- Deliver: keys, revocation, Host and Origin checks, settings with atomic saves and a file lock
- Done when: a marker placed in prompts and keys appears in no log or file, and private-file checks pass on each OS

**WP-12 Model catalog**
- Depends on: WP-01, G1
- Owns: `catalog/`, `cli/{pull,remove,list,catalog}.py`
- Covers: MOD-1, MOD-2
- Deliver: catalog with pinned revisions, digests, licenses and one artifact per backend, plus verified download
- Done when: interrupted, damaged, oversized and simultaneous downloads never expose a partial model

**WP-13 Operator views and timings**
- Depends on: WP-01, G1
- Owns: `gateway/operator/`
- Covers: OBS-1, status and request routes
- Deliver: status, own-request listing, cancellation, timings and a limited history
- Done when: every reason code has a plain-language explanation, and clients cannot see each other's work

**WP-14 Status page**
- Depends on: WP-01, G1
- Owns: `ui/`
- Covers: UI-1 to UI-3
- Deliver: a static page with no external assets, built against recorded responses from section 9
- Done when: the keyboard and accessibility checks pass, and stale data is clearly marked

**WP-15 Service integration**
- Depends on: WP-09 to WP-14
- Owns: `cli/{serve,doctor,calibrate}.py`, `tests/e2e/`
- Needs: a Mac for the final run
- Deliver: the complete service, two real clients working without modification, and gate G2
- Done when: the demonstration in section 13 passes from a clean checkout

### M3 Every OS

**WP-16 llama.cpp backend**
- Depends on: G2
- Owns: `backends/llamacpp/`
- Covers: PLT-2
- Needs: an NVIDIA GPU for performance results
- Deliver: the second backend with the cell cost model, plus a decision record on MLX CUDA for Linux
- Watch for: the current header marks `llama_decode` and `llama_batch` as deprecated, so pin a release and isolate those calls. The Python package publishes source only, so builds are needed for each target. Reading GPU memory belongs here, not in the platform
- Done when: the same conformance suite passes on CPU for all three systems and on one GPU

**WP-17 Linux platform**
- Depends on: G2
- Owns: `platforms/linux/`
- Covers: PLT-1, PLT-3
- Deliver: memory, cgroup and pressure readings, private files and process control
- Done when: the suite passes on a host and inside a memory-limited container

**WP-18 Windows platform**
- Depends on: G2
- Owns: `platforms/windows/`
- Covers: PLT-1
- Deliver: memory and commit readings, low-memory notification, access lists and process control
- Done when: the suite passes, and another local user cannot read the key file

**WP-19 Cross-platform integration**
- Depends on: WP-16 to WP-18
- Owns: `docs/platforms.md`, `tests/e2e/platforms/`
- Needs: Linux and Windows machines with NVIDIA GPUs
- Deliver: gate G3, calibrated pressure marks and profiles for each system
- Done when: the same demonstration passes on all three systems

### M4 Scale and operate

**WP-20 Several workers**
- Depends on: G3
- Owns: `gateway/routing/`, `worker/registry.py`
- Covers: SCL-1
- Deliver: routing by alias, a shared budget divided between workers in each pool, and separate failure handling
- Done when: two models run together, and stopping one does not interrupt the other

**WP-21 Live controls**
- Depends on: G3
- Owns: `gateway/controls/`, `engine/controls.py`, `ui/controls/`
- Covers: OPS-1, OPS-2
- Deliver: budget preview and apply, class changes, pause and resume
- Done when: stale edits return 409, and an unsafe change leaves running work untouched

**WP-22 Metrics and diagnostics**
- Depends on: G3
- Owns: `gateway/metrics/`, `gateway/diagnostics/`
- Covers: OPS-3
- Deliver: Prometheus metrics and a sanitized export
- Done when: thousands of client names add no metric series, and seeded secrets never appear

**WP-23 Load and endurance**
- Depends on: WP-20 to WP-22
- Owns: `bench/load/`, `bench/results/m4/`
- Covers: SCL-2
- Deliver: gate G4
- Done when: the results and any raised default limits are recorded

### M5 Release

**WP-24 Packaging**
- Depends on: G4
- Owns: `packaging/`
- Covers: PLT-4
- Needs: signing accounts for macOS and Windows
- Deliver: signed macOS and Windows installers and a Linux package, each with its backend, plus a dependency inventory
- Done when: install, offline start, upgrade and removal pass on clean machines. Removal keeps downloaded models unless the user asks

**WP-25 Documentation and acceptance**
- Depends on: WP-24
- Owns: `README.md`, `docs/guide/`
- Deliver: setup for each OS, client guides, tested hardware, known limits, and "Why" and "What I learned" sections
- Done when: someone new reaches a first answer on each OS using only the guide

## 13. Verification and gates

### Test levels

| Level | Runs on | Covers |
| --- | --- | --- |
| Unit and randomized | Every change, three systems | Policy, memory, validation |
| Conformance | Every change with fakes and CPU | Each backend and platform behaves the same way |
| End to end | Every change with the fake backend | Whole service, failures and security |
| Hardware | Before each gate | Real memory, speed and output correctness |

Name tests after requirements, such as `test_sch_02_interactive_reserve`.

### Demonstration

1. Start an 8,192-token review in the background class and a normal chat.
2. After the review's first chunk, send three interactive questions of 512 tokens.
3. All three classes make progress. The first answer starts before the review ends.
4. Fill the queue, show a waiting reason, and cancel a waiting request by its own ID.
5. Simulate memory pressure. The service slows, explains itself and recovers.
6. The review finishes with the same text as when run alone, or any difference is explained.

### Gates

Thresholds are proposed, except the absolute time limit of G1. The owner confirmed it on 2026-12-23, before any result existed. See `docs/adr/0010-g1-decision.md`.

| Gate | Must pass |
| --- | --- |
| **G1 Proof** | On the mixed trace, p95 time to first text is at least 25% lower than the first-in-first-out control **and** at least 10% lower than unmodified MLX-LM. It is also at most 5 seconds with the default model on the reference Mac. Review completion takes at most 1.3 times as long as on unmodified MLX-LM. Uniform short jobs lose at most 5% throughput. On the padding-heavy trace, peak GPU memory is at least 15% lower than the control. No allocation failure |
| **G2 Service** | The demonstration passes on macOS. Two unmodified clients work. All M2 checks pass. Everything works offline after the download |
| **G3 Platforms** | The demonstration and both conformance suites pass on macOS, Linux and Windows. No change to `policy` was needed for a specific OS |
| **G4 Scale** | With 64 active rows and 1,000 waiting requests simulated, p99 decision time is at most 5 ms. An 8-hour mixed run ends with memory within 2% of its starting baseline and an empty ledger |

**G1 passed on 2026-12-26, at the second attempt.** On 2026-12-23 the owner decided to build M2 first and to run G1 with the other heavy tests when the project is built. Where a package depends on G1, that is waived.

**First result: failed on 2026-12-25.** The first text came 12.5% earlier than with the control, not 25%, and p95 was 16.6 seconds, not 5. Everything else passed. The owner approved the one allowed change: the mixed trace now has shorter questions, further apart, and a 4,096-token review every minute. The limits did not change. See `docs/adr/0010-g1-decision.md`.

**Second result: passed on 2026-12-26.** With the new trace, p95 of the first text was 3.5 seconds, 54% lower than the control and 93% lower than MLX-LM. The evidence is weaker than a pass of the first trace, because the trace was chosen after a failure. The slowest review took 2.2 times as long as with the control, uniform throughput passed at 0.951 with a limit of 0.95, and MLX-LM drifted by more than the proposed 10%. The owner accepted the result without a repeat.

**G2 passed on 2026-12-30** on the reference Mac, with commit `d45d718`. All automatic checks passed with the 7B model. The owner recorded Continue 2.0.0 and Open WebUI 0.14.3 as working. Both programs are unmodified, but Open WebUI was refused with its default settings, because it sends tools. It worked with Function Calling set to Legacy, and the owner accepted that. Claude ran the trial of Open WebUI for the owner. Continue was tried in Chat mode: one reply finished, one was stopped halfway, and seven requests expired in the queue while the Mac was short of memory. In an earlier start, four tests of the demonstration failed, most likely also for lack of memory. They passed later with more memory free and the same code. Offline use was tested by blocking downloads, not with the network switched off.

**G4 passed on 2026-12-30** on the same Mac and commit. p99 decision time was 2.3 ms, the longest decision took 25.5 ms. After 8 hours with the 7B model, memory had changed by 0.14% and the ledger was empty. Memory pressure was simulated. No default limit was raised. See `bench/results/m4/`.

**G3 is open.** It needs a Linux and a Windows computer with an NVIDIA GPU.

A claim about speed must name the trace, what it was compared with, the first failure and the slower reviews. The engine is not faster in general.

**If G1 fails.** Find out whether policy, chunk size or the backend is the cause, and allow one round of changes. If it still fails, stop, or continue only as a decision-explanation tool with a rewritten goal. Do not start M2 on hope.

**Benchmark rules.** Use at least five paired runs with 100 interactive requests each. Alternate the order. Record the machine, OS, power mode and versions. Publish raw data and failed runs. A rejected request is never counted as a fast one.

## 14. Risks and open decisions

| Risk | Response |
| --- | --- |
| Unmodified MLX-LM is already fast enough | G1 tests this before the service is built |
| Hidden memory spikes | Calibrate each operation, correct low estimates and keep the safety margin |
| Model library interfaces change | Pin versions, isolate calls in adapters and rerun conformance on upgrades |
| Grouped output differs slightly from separate output | Compare on fixed prompts, record differences and investigate any that are unexplained |
| Pressure marks do not suit real machines | Measure for each platform and provide the timed recovery rule |
| Separate GPU and host memory behave unlike a Mac | Pools are part of the contract from WP-01 |
| No access to Windows or NVIDIA hardware | G3 stays open. CPU results do not replace it |

| Open decision | Needed by | Recommendation |
| --- | --- | --- |
| Reference Mac model and memory size | WP-08 | Decided 2026-12-23: MacBook Air M4 with 16 GB, using the default 7B model. The 14B model is not tested |
| Linux and Windows test machines | WP-16 | One NVIDIA GPU with 12 GB or more on each |
| The two real clients | WP-10 | One editor extension and one chat app. Record their actual requests first |
| MLX CUDA as a second Linux option | WP-16 | Add it only if it passes conformance and is clearly faster |
| Project license | WP-25 | Decided 2026-12-24: Apache 2.0. The models in the catalog use it too, it includes a patent grant, and the licenses of the Python dependencies allow it. The texts for bundled libraries are still missing, see ADR 0029 |

### Starting versions

Python 3.12, MLX 0.33.0, MLX-LM 0.32.2, Transformers 5.27.1, FastAPI 0.168.4, Uvicorn 0.58.0, Pydantic 2.14.4, Typer 0.29.5, psutil 7.2.2, platformdirs 4.16.0, filelock 4.7.0, nvidia-ml-py 13.620.70, llama-cpp-python 0.3.38. These exist on PyPI. WP-01 confirms that they work together on each OS and records exact hashes.

## 15. Changes from version 1

| Version 1 | Now | Reason |
| --- | --- | --- |
| Two groups, shared by all classes | Three, with an interactive reserve | A review, chat and editor could not all run |
| Always choose the lowest peak | Join while memory is comfortable | Groups were used up without need |
| A protected job blocks everyone younger | Interactive work keeps its reserve | A background job could block the editor |
| Waiting clients had no request ID | Client-supplied IDs and queue events | Waiting work could not be seen or canceled |
| Only temperature 0 and strict fields | Common sampling fields and neutral values | Ordinary clients would fail |
| One 1.5B model | 1.5B, 7B and 14B | The small model rarely runs out of memory |
| macOS and MLX only | Three systems and two backends | Portability |
| One process | Gateway and worker | Failure isolation and several models |
| 60-second wait for all | By class | Background work expired too soon |
| All requirements at once | Five milestones with four gates | Prove the value first |
