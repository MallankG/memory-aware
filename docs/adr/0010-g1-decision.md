# 0010 Gate G1 decision

Status: **Pending: no results yet.** No benchmark has been run. This record fixes the rules in advance.

## Question

Does the engine serve short interactive work better than a simple queue and better than unmodified MLX-LM, at an acceptable cost? If not, the rest of the service should not be built.

## Criteria

From PRD section 13. `bench/results/m1/evaluate.py` checks them, and `bench/results/m1/README.md` defines each value.

| Trace | Criterion | Threshold | Result |
| --- | --- | --- | --- |
| Mixed | p95 time to first text against the first-in-first-out control | At least 25% lower | |
| Mixed | p95 time to first text against unmodified MLX-LM | At least 10% lower | |
| Mixed | p95 time to first text, default model, reference Mac | At most 2 seconds, **proposed** | |
| Mixed | Review completion against unmodified MLX-LM | At most 1.3 times | |
| Uniform | Throughput loss against the control | At most 5% | |
| Uniform | Throughput loss against unmodified MLX-LM | At most 5% | |
| Padding-heavy | Peak GPU memory against the control | At least 15% lower | |
| All three | Allocation failures in the engine | None | |

All must pass. Missing data means incomplete, not passed.

Benchmark rules: at least five paired runs with 100 interactive requests each, alternating order, with machine, OS, power mode and versions recorded. Raw data and failed runs are published. A rejected request is never counted as fast.

## Owner decisions needed before any result is viewed

| Decision | Proposal | Owner's answer | Date |
| --- | --- | --- | --- |
| Absolute limit for time to first text | 2 seconds | | |
| Reference Mac | At least 24 GB, so the 14B model can be tested | | |
| Model and budget for the padding-heavy trace | 14B with at least 24 GB, or another option in PRD section 7 | | |
| Number of pairs per trace | 5 | | |
| Readings of the PRD listed below | As listed | | |

## Readings of the PRD

The gate text leaves these open. The stricter reading was chosen where there was one.

| Open point | Reading used |
| --- | --- |
| Whose time to first text | Interactive requests only |
| Combining pairs | Median of the ratios within each pair |
| "Uniform short jobs lose at most 5%", against what | Both the control and unmodified MLX-LM |
| Throughput | Output tokens of completed requests per second |
| 100 interactive requests | In every run of every trace, not only the mixed one |
| "No allocation failure" | In any engine run on the three gate traces. Baseline failures are only listed |
| Failed engine runs | Kept, and counted as the worst value for the pair |

If an answer changes a reading, change the evaluator and this record together, before the first run.

## If G1 fails

1. Find out whether policy, chunk size or the backend is the cause.
2. Allow **one** round of changes. Then repeat the full protocol in a new result set. Keep the first one.
3. If it fails again, stop, or continue only as a decision-explanation tool with a rewritten goal.

M2 does not start until this record says that G1 passed, or that the owner accepted the rewritten goal. An incomplete result is not a pass.

## Results

| Field | Value |
| --- | --- |
| Manifest commit | |
| Result set | |
| Reference Mac, OS and power mode | |
| Engine commit and versions | |
| Models and budgets | |
| Pairs run per trace | |
| Failed and aborted runs, with reasons | |
| Evaluator output | |

## Decision

| Field | Value |
| --- | --- |
| Continue, adjust or stop | |
| Reason | |
| Decided by | |
| Date | |
