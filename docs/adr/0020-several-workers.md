# 0020 Several workers and one budget

Status: proposed with WP-20. Its contract changes were accepted in 0026 and 0028.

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
| Crash, silence, state `failed` | Kept while a process may be left or another will start |
| Given up after repeated failures | Freed, because the supervisor has collected the last process |
| Restart | Kept. The supervisor collects the old process before it starts the next |
| Stop | Freed when `stop()` returns. If `stop()` raises, it is kept and the model cannot start |
| Smaller budget | Every worker shrinks and confirms first. If one does not, all go back to their old shares |
| Larger budget | Counted first, then sent to the worker |
| Lost answer | The larger of the old and new share counts. So does an answer from a process that has been replaced since |

## What a budget change can leave behind

No message reaches two processes at once, so a change of several workers cannot be all or nothing. The order is therefore: preview in every worker, take from every worker that loses memory, commit, then give to every worker that gains. There is one generation for the whole pool.

| What fails | Result | Answer |
| --- | --- | --- |
| A preview | Nothing has changed | The error of that worker, with its blockers |
| Taking memory back, also if the preview was accepted | Every worker is sent its old share again, and the old budget and generation stay | The error of that worker, and that the old budget stays |
| Sending the old share again | That worker works with less than it may use | The same, and that a model may work with less |
| Giving more | The new budget applies. That worker works with less than it may use | `invalid_state`, with the name of the model |
| The gateway stops halfway | Its workers stop too. The next start uses the settings file | None |

A worker with too little gets its full share when it restarts, or when the operator applies the current budget again. That sends every share once more and does not raise the generation.

One effect cannot be undone. A smaller share can end waiting requests that would never fit. If another worker then refuses, those requests are gone although the old budget stays. The preview before the first change makes this rare.

In every case the shares together fit both the old and the new budget at that moment.

## Settings and startup

- `model = "coder"` stays valid and starts one worker as before. A service with several models has `[[models]]` with `alias` and `weight`, the most important first. The file may have one of the two. A stronger source, such as an alias on the command line, replaces either.
- `Settings` has one `model`, and it stays that way: it is the first. `load_models` returns the list, so the contract did not change.
- The order decides who gives way first, not the weight. A small model can be the important one. The last model gets `victim_order` 0. There are at most five models, because `victim_order` has five values.
- The minimum of a model is its weight files, the safety margin and 256 MiB for a step, and never below 1,024 MiB, which every worker requires. If the minimums do not fit, the service refuses to start.
- One model that cannot load does not stop the others. The service ends only if none can load.

## Budgets beside a separate GPU

`Load.budgets` must name the real pools, such as `gpu:0` and `host`, or be None. Only a backend knows its GPU, and the gateway must not create one.

- Before any worker starts, a short-lived process creates the backend, asks for its pools and ends. It loads no model. This happens if the user chose a budget, and always with several models.
- One number then means the pool that holds the model, as `config/budget.py` already says. A table names the pools itself.
- One model with an automatic budget starts as before, without that process. The worker gets None and works out its own budget.
- Not chosen: letting the first worker report its pools. Several models need their shares before the first worker starts, and a wrong budget would be refused only after a process had started. The price is the time of one more process, which loads the model library.

## One load at a time

Loading needs the most memory of a device at once. The workers of a service share one turn, held from before a process starts until its model is ready or the process has ended. It counts for every start, so two models that crash together also come back one after another. A model that waits shows as starting, and it can be stopped while it waits.

This also applies to shared memory, because the gateway cannot see which devices two models share. The price is a longer start: the times add up. A model that hangs while loading delays the others until its load time runs out.

## Group numbers

ADR 0028 starts process number `n` at `1 + ((n - 1) % 1000) * 1,000,000`. The highest range ends at exactly 1,000,000,000. A block of the router therefore holds the numbers from 1 to 1,000,000,000, not from 0, or the last group of the last range would be read as group 0 of the next block. Every process has its own block, so ranges that are used again after 1,000 restarts do not meet either.

## Memory facts when workers share memory

- Baseline, use, live cache and reservations are measured per process and compared with that worker's share. They stay correct without knowing the other worker. This needs process figures: a backend that reported all used GPU memory would charge one worker for the other.
- Available memory and the native signal describe the whole machine. A worker sees the other one there and cannot tell it from any other program. Loading a second model can therefore slow the first.
- "Used by others" for a GPU includes a worker that already runs. This is one more reason to work out automatic budgets once, before any worker starts.

**Pressure can make both cancel work at once.** This was tried with two real engines on the fake backend, one with an interactive and one with a background request. One native critical signal ended both. So did one low reading of available memory. PRS-2 allows only the victims needed, and the lowest class first. Each engine follows the rule, but the service does not. Both engines can also admit their trial request at the same time during recovery.

The router cannot prevent this, because each engine decides alone. ADR 0026 therefore added `Load.victim_order`: an engine waits that many half seconds, with pressure still critical, before its first victim. The gateway sends it. The order is fixed, so it can still end interactive work of one model before background work of another. A grant from the gateway for each victim would solve that, and needs two messages and a time limit.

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
