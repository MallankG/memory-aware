# G1 run protocol

How to produce and check the evidence for gate G1 (PRD section 13). There are no results here yet.

Commands marked **TBC** depend on WP-05 or WP-07 and must be confirmed when those merge.

## Before the first run

Do these in order. Do not look at any result before step 4 is done.

1. Choose the reference Mac. The PRD recommends at least 24 GB, so that the 14B model can be tested.
2. Read `docs/adr/0010-g1-decision.md`. Settle its open points.
3. Confirm the absolute limit. 2 seconds is only proposed.
4. Create `bench/results/m1/raw/<set>/manifest.json`, commit it, and note the commit in the decision record.
5. Merge WP-05 and WP-07. Run every check on the Mac.
6. Download the models in advance. Run `uv sync --extra mlx` from the committed lockfile.

A result set is one folder. Use a new one if the machine, OS, power mode, code or any version changes, and for the round of changes allowed after a failed gate. Never delete an old one.

## Conditions to record

| Item | Rule |
| --- | --- |
| Machine | Model, chip and memory. The same text in every run |
| OS | Version and build, from `sw_vers` |
| Power mode | Mains power, with the mode from `pmset -g`. Keep it for the whole set |
| Versions | Engine commit, Python, MLX and MLX-LM. Commit the code first, so that the hash means something |
| Model | Repository and exact revision. The mixed trace uses the default 7B model |
| Budget | The same for engine and control. `null` for unmodified MLX-LM |

Close other applications, turn off sleep, and leave the Mac alone during a pair. Warm up each system in the same way, and leave the warm-up out of the record.

## Traces

| Trace | Systems | Needs |
| --- | --- | --- |
| `mixed` | `engine`, `fifo`, `mlx_lm` | At least one request marked as a review |
| `uniform` | `engine`, `fifo`, `mlx_lm` | Arrivals fast enough to keep every system busy. Otherwise the trace measures its own arrival rate, and the evaluator cannot see that |
| `padding_heavy` | `engine`, `fifo` | A model and budget that fill memory. PRD section 7: the 14B model with at least 24 GB, the 7B model with 16 GB, or a deliberately low budget. Not the 1.5B model |

Every run needs at least 100 interactive requests. All systems in a pair replay exactly the same requests at the same times.

## Run order

One pair is one run of each listed system on one trace, in a fresh process each time. Do at least five pairs per trace, numbered from 1.

1. Run odd pairs in the order `fifo`, `engine`, `mlx_lm`.
2. Run even pairs in the reverse order. For `padding_heavy`, leave out `mlx_lm`.
3. If a run fails, still run the other systems in the pair.
4. If a pair cannot be finished, keep what ran, take the next number and repeat the same order. The alternation then continues across complete pairs.

Choose the number of pairs before starting. Do not add pairs because a result is close. Add one only to replace a pair that could not be used, and say so in the decision record.

```bash
uv run engine bench mixed   # TBC: system, model, budget, pair number and output folder
```

## When to stop

| Event | Action |
| --- | --- |
| A run crashes or hangs because of the system under test | Record it as `failed` with a reason. Continue |
| Power cut, sleep, other load, or you stop it | Record it as `aborted` with a reason. Continue |
| Allocation failure in the engine | Record it. The gate has failed. Finish the current pair, then look for the cause |
| Heavy swapping or critical memory pressure on the Mac | Stop. Record the run as `aborted`, or as `failed` if the system under test caused it |
| Machine, OS, power mode or a version changed | Stop. Start a new result set |
| All planned pairs are done | Stop. Do not run more |

Do not rerun something because its numbers look bad.

## Files

```text
bench/results/m1/raw/<set>/
  manifest.json
  runs/<trace>-<pair>-<system>.json
```

Commit every record, including failed and aborted runs. Only gate records belong in `runs/`. Prompt and reply text never goes in a record. Put the original WP-05 output beside `runs/`, for example in `original/`.

This is format 1. It is JSON in UTF-8. Every field must be present. Times are whole microseconds from the start of the run. Sizes are whole bytes. Extra fields are ignored.

`manifest.json`, fixed before the first run:

| Field | Meaning |
| --- | --- |
| `format` | `1` |
| `reference_machine` | Must equal `environment.machine` in the runs |
| `default_model` | Must equal `model` in the mixed runs |
| `first_text_limit_us` | The confirmed limit. The proposal is `2000000` |
| `limit_confirmed_by`, `limit_confirmed_at` | Who confirmed it and when (ISO 8601 with offset). Both `null` until then |

One run:

| Field | Meaning |
| --- | --- |
| `format` | `1` |
| `trace` | `mixed`, `uniform` or `padding_heavy` |
| `pair` | Number from 1 |
| `system` | `engine`, `fifo` or `mlx_lm` |
| `status` | `completed`: the replay reached its end. `failed`: the system under test stopped it. `aborted`: something else did |
| `status_reason` | Required text unless completed, otherwise `null` |
| `started_at` | ISO 8601 with offset |
| `environment` | `machine`, `memory_bytes`, `os`, `power_mode`, and `versions` with at least `engine`, `python`, `mlx`, `mlx_lm` |
| `model` | Repository and revision |
| `budget_bytes` | Memory budget, or `null` |
| `planned_requests` | Requests in the trace, to detect a cut-off record |
| `peak_gpu_bytes` | Highest GPU memory in use during the replay, or `null` if not measured |
| `allocation_failures` | Count, or `null` if unknown. `0` means it was watched and none happened |
| `requests` | List, see below |

One request:

| Field | Meaning |
| --- | --- |
| `id` | Unique in the run, the same in every system |
| `class` | `interactive`, `normal` or `background` |
| `review` | `true` for a long review whose completion time is compared |
| `arrival_us` | Time scheduled by the trace, not the time of acceptance |
| `prompt_tokens`, `max_output_tokens` | Size from the trace |
| `outcome` | `completed`, `failed`, `rejected`, `canceled` or `expired` |
| `first_text_us` | First non-empty text, or `null` |
| `end_us` | Final event |
| `output_tokens` | Tokens produced |

`records.py` holds these types and `reader.py` reads the files. To accept another report format, write an adapter that returns a `ResultSet`. `evaluate.py` stays the same.

## Check the results

```bash
uv run python -m bench.results.m1.evaluate bench/results/m1/raw/<set>
```

Exit code 0 is pass, 1 is fail and 2 is incomplete. The output supports the decision. It does not replace it.

### How values are computed

- **Time to first text** is `first_text_us - arrival_us`, for interactive requests on the mixed trace. It includes waiting. A request that did not complete, or gave no text, counts as infinitely slow.
- **p95** uses the nearest rank. Sort all *n* values ascending and take number `ceil(0.95 * n)`, counting from 1. With 100 requests this is the 95th, so five lost requests can be absorbed and six cannot. There is no interpolation.
- **Review completion** is `end_us - arrival_us`. With several reviews in a run, their mean is used.
- **Throughput** is output tokens of completed requests, divided by the time from first arrival to last end.
- **Pairs** are combined by computing one engine-to-baseline ratio in each pair, then taking the median of the ratios. With an even count, it is the mean of the two middle ratios. Requests from different pairs are never pooled. The absolute limit uses the median of the engine's p95 values.
- Comparisons are exact. A value equal to a threshold passes.

| Criterion | Value | Must be |
| --- | --- | --- |
| `first_text_vs_fifo` | engine p95 / control p95 | at most 0.75 |
| `first_text_vs_mlx_lm` | engine p95 / MLX-LM p95 | at most 0.90 |
| `first_text_absolute` | engine p95 | at most the confirmed limit |
| `review_completion` | engine / MLX-LM | at most 1.30 |
| `throughput_vs_fifo`, `throughput_vs_mlx_lm` | engine / baseline | at least 0.95 |
| `peak_memory` | engine / control | at most 0.85 |
| `allocation_failures` | count in all engine runs | 0 |

### Failures

- **Engine.** A failed run counts as the worst possible value for its pair. A lost review counts as infinitely slow. On `padding_heavy`, one lost request gives the worst memory value, because refusing work also saves memory.
- **Baseline.** A failed run makes the pair unusable. So does a lost review, or any lost request on `uniform` and `padding_heavy`. On `mixed`, lost interactive requests are allowed, but a pass must also hold when they are left out of the baseline p95. Otherwise the criterion is incomplete.
- An engine allocation failure fails the gate, even if other data is missing.
- Every failed run and lost request is listed in the output.

### Incomplete

A criterion is incomplete, never passed, when any of these is true:

- fewer than five usable pairs, or fewer than five in which the runs completed
- fewer than 100 interactive requests, or a cut-off record
- a missing pair number, a duplicate run or an unreadable file
- a missing or changed machine, OS, power mode or version
- runs of a pair did not replay the same requests, or a trace used different models or budgets
- the order did not alternate
- a missing measurement
- for the absolute limit: not confirmed before the first run, not the reference machine, or not the default model

The gate fails if any criterion fails, and is incomplete if none fails but any is incomplete. The evaluator cannot see a run that was never recorded at the end of a series, so report those yourself.
