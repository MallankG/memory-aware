# 0023 Load and endurance

Status: accepted. Belongs to WP-23 and gate G4.

## How decisions became fast

Most steps change little: one row ends, one request comes, and all other prices stay. So the policy remembers prices and answers instead of finding cheaper rules. The plans are exactly those of WP-02.

| What is remembered | Dropped when |
| --- | --- |
| What a set of rows costs, alone and with one more row | The memory model, the limits, the chunk size or the pools change. A corrected price table is a new model |
| Whether a request fits an idle engine | Any baseline or budget changes as well |
| Projected peaks, reservations and answers to waiting requests | Any memory value that can change a peak, a group, or a budget changes |
| The answers of a plan that started nothing | The waiting requests or anything above changes |

- Everything has a fixed largest number of entries and belongs to one thread. A worker has one engine, so it has one such memory.
- Requests with the same price share one answer. The memory model says which ones those are, through methods that are not in the contract (`QuickMemoryModel` in `policy/pricing.py`). A model without them still works, but slower.
- A note about observed memory that does not change any price keeps the prices.
- The engine makes one description of the work per decision. Its up to three plans differ only in the memory values. A third plan with the same values as the second is not made.
- `tests/policy/reference/` is an unchanged copy of the old policy. The tests compare whole plans, also as JSON. Change it only when a rule changes on purpose, in the same commit.

## What the gate measures

| Question | Choice |
| --- | --- |
| What is one decision? | All work of the engine from the list of waiting requests to the final plan, with up to three plans. Not the model step and not the sending of messages |
| Which states? | At least 20 seeded engines, each for up to 300 steps, with real policy, memory model and ledger over a simulated model. Requests come, start, end and give up. A decision counts only with at least 64 running and 1,000 waiting requests |
| Is the first decision included? | Yes, that of every engine. Decisions with nothing remembered are also reported alone. They are several times slower, and happen after a start or a price correction |
| What about pauses of Python? | They are included |

## What the 8-hour run measures

Memory is read from an idle service, after 10 minutes of mixed work and again after 8 hours. It is what the service reports as in use over all byte pools, plus the resident memory of its other processes. A short simulated warning first makes the worker give back buffers it only keeps for reuse. Without that, the result would depend on the size of the last request. The value before the warning is recorded too.

- "Within 2%" holds in both directions.
- One worker is killed after 2 hours and 40 minutes, so the next one has to last 5 hours and 20 minutes. Kills up to the end would hide slow growth.
- **8 hours instead of 24.** The owner chose this on 2026-12-25, before any full run, so that it fits into one night. The limit of 2% did not change. The price: memory that grows so slowly that it stays below 2% in 8 hours is not found, although it might have shown in 24. So the result must be called an 8-hour run, never a 24-hour one.
- Pressure is simulated. Taking real memory for hours could harm the computer.
- Sleep, a clock jump, Ctrl-C or too little free memory ends the run. It then does not count and starts from zero.
- Where llama.cpp has reserved more memory than its process has touched, small growth can stay hidden, because the service reports the larger of both. The resident memory of the workers is recorded for that reason. On macOS the reported value covers the whole process.

## Status report and budget check

Both walk through all running rows and hold up the next step. At the sizes of the gate, a status report takes about 3 ms, in the slowest 1% about 7 ms, and a budget check up to about 20 ms on the shared Linux machine used for development. The first is asked about once a second. The second happens only when an operator changes the budget, and nearly all its time goes to asking for each waiting request whether it still fits. Neither was changed.

## Limits

The defaults stay at 8 rows, 3 groups and 32 waiting requests. Fast decisions alone do not justify more. To raise one, show on the reference Mac with the default model:

1. Gate G4 has passed, `g4_decisions` and `g4_endurance`.
2. The price table covers the new number of rows. Run `engine calibrate` with the new limits.
3. Gate G1 (`g1_mixed`, `g1_uniform`, `g1_padding`) with the new limits is at least as good as with the old ones: first text of interactive requests, total speed and peak memory.
4. `memory` and `pressure` pass with the new limits, and use stays inside the budget.

Raise one limit at a time, and put both results into `bench/results/m4/`.
