# 0010 Gate G1 decision

Status: **Postponed: no gate results yet.** On 2026-12-23 the owner decided to build M2 first and to run this gate with the other heavy tests when the project is built. G1 has not passed. This record fixes the rules in advance.

## Question

Does the engine serve short interactive work better than a simple queue and better than unmodified MLX-LM, at an acceptable cost? If not, the rest of the service should not be built.

## Criteria

From PRD section 13. `bench/gate.py` checks them. `bench/results/m1/README.md` is the run protocol.

| Trace | Criterion | Threshold | Result |
| --- | --- | --- | --- |
| Mixed | p95 time to first text against the first-in-first-out control | At least 25% lower | |
| Mixed | p95 time to first text against unmodified MLX-LM | At least 10% lower | |
| Mixed | p95 time to first text, default model, reference Mac | At most 5 seconds | |
| Mixed | Review completion against unmodified MLX-LM | At most 1.3 times | |
| Uniform | Throughput loss against the control | At most 5% | |
| Uniform | Throughput loss against unmodified MLX-LM | At most 5% | |
| Padding-heavy | Peak GPU memory against the control | At least 15% lower | |
| All three | Allocation failures in the engine | None | |

All must pass. Missing or invalid data means "not evaluable", which is not a pass. Simulated runs, other models and runs without an Apple silicon GPU can never satisfy the gate.

## Owner decisions made before any result

| Decision | Answer | Confirmed |
| --- | --- | --- |
| Absolute limit for p95 time to first text | 5 seconds, instead of the proposed 2 | 2026-12-23 22:48 UTC |
| Reference Mac | MacBook Air M4 with 16 GB, using the default 7B model | 2026-12-23 22:45 UTC |

The coordinating session passed both answers on from the owner.

**Why 5 seconds.** Reading a 512-token prompt alone is *estimated* at about 2.3 seconds on a base M4, so 2 seconds would probably fail even with no competing work. The estimate uses published llama.cpp figures of about 221 prompt tokens per second for a 7B Q4_0 model (ggml-org/llama.cpp discussion 4167). That is a different runtime and model. It was not measured on this Mac. The relative criteria did not change.

**What follows from the Mac.** All three traces use the 7B model with the automatic budget of 8,192 MiB, which PRD section 7 allows on 16 GB. The 14B model is not tested.

## Settings of the runs

Fixed on 2026-12-24, before the first engine run.

| Setting | Value | Decided by |
| --- | --- | --- |
| Mean gap of the mixed trace | 6 seconds. The trace itself did not change (option A of the protocol) | The owner, 2026-12-24 17:16 UTC |
| Number of pairs per trace | 5 | Used as proposed. The owner was not asked about it separately |
| Pause before every run | 120 seconds | Used as proposed, in the same way |
| Readings of the PRD listed below | As listed | Used as proposed, in the same way |

**Why 6 seconds.** One question took 5.07 seconds alone in the speed check, so questions alone do not overload the Mac. By the formula of the protocol, *an estimate*, about 10 to 40 of the 100 questions meet the review. The speed check ran on battery power. Repeat it on mains power before the final test. If one question then takes 6 seconds or more, choose the gap again before any engine run.

**The gap is a compromise.** With a short gap the questions alone overload it, at about gap < 512 / prompt tokens per second. With a long gap, most questions arrive after the single review has ended. The protocol gives the formulas and an estimate, and compares five options: a gap just above overload, several reviews in sequence, a longer review, shorter questions, or counting only the questions that meet the review.

## Readings of the PRD

The gate text leaves these open. `bench/gate.py` does the following.

| Open point | Reading used |
| --- | --- |
| Whose time to first text | Interactive requests only, from their scheduled arrival |
| Combining pairs | Median of the ratios within each pair. For the absolute limit, median of the p95 values |
| "Uniform short jobs lose at most 5%", against what | Both the control and unmodified MLX-LM |
| Throughput | Output tokens of finished requests per second |
| 100 interactive requests | In every mixed run. The uniform and padding-heavy traces have none by design, so the rule cannot apply to them |
| Review completion | The slowest background request |
| "No allocation failure" | In any engine run on the three traces |
| Requests that did not finish, and broken runs | The comparison is invalid, whichever system lost them |

One case is not in the PRD. If the engine itself keeps crashing or losing requests, the gate stays "not evaluable" and never says "fail". Proposal: repeat that trace once, and treat the same problem a second time as a failed gate.

If an answer changes a reading, change `bench/gate.py` and this record together, before the first engine run.

## If G1 fails

1. Find out whether policy, chunk size or the backend is the cause.
2. Allow **one** round of changes. Then repeat the full protocol into a new folder. Keep the first results.
3. If it fails again, stop, or continue only as a decision-explanation tool with a rewritten goal.

The owner waived the rule that M2 waits for G1. The risk is that later work is built before the main claim is tested. Until G1 passes, nothing may claim that the engine is faster than the control or MLX-LM.

## Results

| Field | Value |
| --- | --- |
| Speed check: T, C | 2.42 s and 5.07 s, median of 3 runs on battery power. Not a gate result. Repeat on mains power before the final test. See `bench/results/m1/raw/speed-check/` |
| Gap, pause and pairs used | Set to 6 s, 120 s and 5. Nothing has run yet |
| Commit | |
| Reports given to the gate | |
| Other reports, with the reason for each | |
| Failed and interrupted runs, with reasons | |
| Drift | |
| Gate output | |

## Decision

| Field | Value |
| --- | --- |
| Continue, adjust or stop | |
| Reason | |
| Decided by | |
| Date | |
