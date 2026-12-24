# 0020 Several workers and one budget

Status: proposed with WP-20.

## Decision

- `worker/registry.py` owns the list of workers and their shares. It runs in the gateway process, because PRD section 3 puts supervision there. It may live in `worker/`, because the gateway may import `worker`. It must import contracts only: the gateway may not reach `engine`, `memory`, `policy` or `backends` through it either, and `lint-imports` checks that.
- `gateway/routing/` offers one `WorkerClient` for all of them.
- Each pool budget is divided once: every model gets its minimum, and the rest is split by weight, rounded down. Shares change only when an operator changes the budget.
- Automatic budgets are worked out before the division. Two workers that each chose 50% of RAM would take all of it.

## What the contract means with several workers

| Member | Meaning |
| --- | --- |
| `submit` | `Submit` has no model. The request was opened in `RequestRegistry` with its model, so the router looks it up there by internal ID. No contract change |
| `cancel`, `SetClass` | Go to the worker that has the request |
| `state` | The best state of all workers, because readiness asks whether requests can be accepted |
| `models` | Every alias of the service, also while its worker loads or is stopped |
| Drain | Not in `WorkerClient`. `WorkerRegistry.stop` drains one worker, `stop_all` all at the same time |
| Status, pools | Total and available are the same memory, so the lowest reading counts. Baseline, use and reservations are sums. Use is unknown if one worker did not answer. Cells belong to one worker, so they are sums |
| Status, pressure | The worst level of the loaded workers |
| Status, group IDs | Every process gets its own block of 1,000,000,000 numbers, and a restart gets a new block. The first process keeps its own numbers. An ID of an ended process gives `stale_version` |
| Budget preview and apply | For the whole pool. The generation is that of the registry. The router uses each worker's own generation towards that worker |

| The model is | Error |
| --- | --- |
| Unknown | `model_not_found` |
| Starting or loading | `loading` |
| Stopping, or stopped by the operator | `draining` |
| Crashed, or could not start | `device_unavailable` |
| Under critical pressure | The worker answers, with `critical_pressure` |

## When a share is in use

A share counts from before the process starts until it is certain that no process is left.

| Moment | Share |
| --- | --- |
| Start | Taken first. If it does not fit, nothing starts |
| Crash, silence, state `failed` | Kept. A process that does not answer can still hold memory |
| Restart | Kept. The supervisor collects the old process before it starts the next |
| Stop | Freed when `stop()` returns. If `stop()` raises, it is kept and the model cannot start |
| Smaller budget | Every worker shrinks and confirms first. If one does not, all go back to their old shares |
| Larger budget | Counted first, then sent to the worker |
| Lost answer | The larger of the old and new share counts. So does an answer from a process that has been replaced since |

## Memory facts when workers share memory

- Baseline, use, live cache and reservations are measured per process and compared with that worker's share. They stay correct without knowing the other worker. This needs process figures: a backend that reported all used GPU memory would charge one worker for the other.
- Available memory and the native signal describe the whole machine. A worker sees the other one there and cannot tell it from any other program. Loading a second model can therefore slow the first.
- "Used by others" for a GPU includes a worker that already runs. This is one more reason to work out automatic budgets once, before any worker starts.

**Pressure can make both cancel work at once.** This was tried with two real engines on the fake backend, one with an interactive and one with a background request. One native critical signal ended both. So did one low reading of available memory. PRS-2 allows only the victims needed, and the lowest class first. Each engine follows the rule, but the service does not. Both engines can also admit their trial request at the same time during recovery.

The router cannot prevent this, because each engine decides alone. Options:

| Option | Effect |
| --- | --- |
| `Load.victim_order: int = 0`. An engine waits that many half seconds, with pressure still critical, before its first victim | Small. The second worker usually sees the memory that the first freed. The order is fixed, so it can still end interactive work before background work |
| The gateway grants each victim, after comparing class and size | Correct order. Needs two messages, and a time limit for a gateway that does not answer |

Recommended: the first option now, the second if both models regularly run close to the critical mark. Either one changes `engine/` and the contracts, so it is not part of WP-20.

## What a fixed division costs

Calculated, not measured, for the 7B and 1.5B models of PRD section 7. The budget is 8,192 MiB, the weights are the minimums, the rest is split equally, T is 384 MiB per worker and other idle memory is ignored.

| | Fixed division | One shared budget |
| --- | ---: | ---: |
| Share of the 7B model | 5,725 MiB | up to all |
| Cache for the 7B model alone | 682 MiB, 12,470 tokens | 1,690 MiB, 30,902 tokens |
| Cache for the 1.5B model alone | 871 MiB | 1,690 MiB |
| Cache of both together | 1,553 MiB | 1,690 MiB |

- The main cost is not the 137 MiB of extra safety margin. It is that an idle model cannot lend its cache, so the largest possible request becomes much smaller.
- The margin has a floor of 384 MiB per worker, so small budgets lose more.
- In return, admission needs no message between processes, one worker can never spend the memory of another, and a crash cannot leave a loan open.
- An operator can change the weights and restart, or stop a model and raise the budget. Lending between running workers would need a grant before each admission. That is left for later, if real use shows the need.

Processes also share the device without the turn weights of section 8. Background work in one worker can slow interactive work in another. A budget does not solve that.

## Proposed contract changes

Nothing here is needed for routing to work.

1. `WorkerClient.models`: change "Loaded aliases" to "Aliases this service runs, also while their worker loads, restarts or is stopped". Otherwise the chat API would answer `model_not_found` for a model that only restarts.
2. `StatusReport.workers: tuple[WorkerStatus, ...] = ()` with model, state, reason and share per pool. Today the report can only name several models in one text.
3. `Load.victim_order: int = 0`, see above.

All have defaults, so `PROTOCOL_VERSION` can stay 1.
