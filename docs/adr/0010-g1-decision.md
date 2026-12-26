# 0010 Gate G1 decision

Status: **Passed on 2026-12-26, at the second attempt.** The first result failed on 2026-12-25. The owner then approved the one allowed change, a new mixed trace, before any run of it. A pass on a trace that was chosen after a failure is weaker evidence than a pass of the first trace. Both results are on record below. See [The second result](#the-second-result).

On 2026-12-23 the owner decided to build M2 first and to run this gate with the other heavy tests when the project is built. The rules below were fixed before any result.

## Question

Does the engine serve short interactive work better than a simple queue and better than unmodified MLX-LM, at an acceptable cost? If not, the rest of the service should not be built.

## Criteria

From PRD section 13. `bench/gate.py` checks them. `bench/results/m1/README.md` is the run protocol.

| Trace | Criterion | Threshold | First result, trace `mixed` | Second result, trace `mixed-reviews` |
| --- | --- | --- | --- | --- |
| Mixed | p95 time to first text against the first-in-first-out control | At least 25% lower | **Failed**: 12.5% lower (0.875) | Passed: 53.9% lower (0.461) |
| Mixed | p95 time to first text against unmodified MLX-LM | At least 10% lower | Passed: 85% lower (0.146) | Passed: 93.1% lower (0.069) |
| Mixed | p95 time to first text, default model, reference Mac | At most 5 seconds | **Failed**: 16.61 seconds | Passed: 3.50 seconds |
| Mixed | Review completion against unmodified MLX-LM | At most 1.3 times | Passed: 0.385 times | Passed: 0.654 times |
| Uniform | Throughput loss against the control | At most 5% | Passed: 4.2% | Passed: 4.9% |
| Uniform | Throughput loss against unmodified MLX-LM | At most 5% | Passed: 3.4% | Passed: 4.3% |
| Padding-heavy | Peak GPU memory against the control | At least 15% lower | Passed: 22.4% lower | Passed: 22.4% lower |
| All three | Allocation failures in the engine | None | Passed: none | Passed: none |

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

Fixed on 2026-12-24, before the first engine run. They belong to the first result. [The one allowed change](#the-one-allowed-change) has the new ones.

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

## Results of the first run

| Field | Value |
| --- | --- |
| Speed check: T, C | 2.42 s and 5.07 s, median of 3 runs on battery power. Not a gate result. Repeat on mains power before the final test. See `bench/results/m1/raw/speed-check/` |
| Gap, pause and pairs used | 6 s, 120 s and 5. All 5 pairs of all traces finished |
| Commit | `8ec59eddf25d4324756d9641ef9539ab88e1f149` |
| Reports given to the gate | `measured-mixed-1`, `measured-uniform-1` and `measured-padding-heavy-1`, in `bench-results/final/g1_proof/` on the reference Mac. SHA-256 of the mixed JSON report: `738e92ee11fa9acd7d8cbdf21042257a79812d5574dcd3ef5ed614cf5375fc6d` |
| Other reports, with the reason for each | None known |
| Failed and interrupted runs, with reasons | None. No round was left out |
| Drift | p95 of the first text rose in later runs: 1.294 for the control and 1.227 for the engine on the mixed trace. Uniform, control: first text 1.126, completion 1.137, throughput 0.886. The protocol accepts 0.90 to 1.10, so by its proposed rule both traces should be repeated with a longer pause |
| Gate output | Fail: first text against the control 0.875, must be at most 0.75. First text 16.610 s, must be at most 5.0 |

## Decision after the first run

| Field | Value |
| --- | --- |
| Continue, adjust or stop | Adjust once, as described below. Approved by the owner on 2026-12-25 |
| Reason | The mixed trace mostly measured questions that queue behind each other, not questions that compete with a review |
| Decided by | The owner |
| Date | 2026-12-25 |

## Why it failed

From the 15 runs in the mixed report:

- **The questions queued behind each other.** 279 of the 318 engine waits above 5 seconds (88%) belong to questions that arrived after the review had ended, at 106 to 111 seconds. The control has the same queue then, and there is no other class to put them ahead of.
- **The Mac was not much slower.** Questions that met no other work had a median first text after 2.63 to 2.66 seconds in each engine run, about 10% above the speed check. Heat does not explain the result. It may explain part of the drift between runs.
- **Bursts cost more than expected.** All rows of a group read together, and MLX-LM gives out the first token of a prompt one step after it was read. In a burst, that step also reads a chunk of every other new question.
- **The 5-second limit was out of reach with these settings.** If the Mac only read the questions, one after another at the speed of the speed check, p95 would still be 5.7 seconds. The settings were chosen without this check.

During the review the engine was clearly better: the longest wait in every run of the control, 33 to 35 seconds, belongs to a question that arrived then.

## The one allowed change

**The mixed trace changes, not the engine.** The owner approved this on 2026-12-25, before any run of the new trace. It is called `mixed-reviews`. The limits, the 100 questions, the 5 pairs and seed 0 stay as they are.

| Setting | First run | New |
| --- | --- | --- |
| Question | 512 prompt and 64 reply tokens | 256 prompt and 64 reply tokens |
| Mean gap between questions | 6 seconds | 15 seconds |
| Reviews | One, at the start | One every 60 seconds until the last question |
| Review | 8,192 prompt and 256 reply tokens | 4,096 prompt and 256 reply tokens |
| Pause before every run | 120 seconds | 180 seconds, because the drift was too high. 180 is a guess |
| Review completion | The slowest background request | The same rule, now over all reviews |

### Simulation

**These are simulated values, not results.** The simulation runs the real policy and memory rules with the memory table of the first report. The step order copies MLX-LM. Step times were fitted to the first report: 5.2 ms for each prompt token, up to 30% more at 8,192 positions, 44 ms for a writing step and 5 ms for each further row.

With the arrival times of the first run it gives p95 values of 17.84 seconds for the control (measured: 17.62) and 15.59 for the engine (measured: 16.61). Its MLX-LM model gives 107 seconds (measured: 104 to 136).

| Trace | Seeds | Engine, p95 | Engine / control | Slowest review, engine / MLX-LM | Lost requests |
| --- | ---: | ---: | ---: | ---: | --- |
| **The new trace** | 10 | 4.0 to 5.3 s, 7 of 10 at most 5 s | 0.47 to 0.58 | 0.42 to 0.82 | None |
| The new trace, all steps 5% slower | 8 | 4.1 to 5.8 s, 6 of 8 at most 5.0 s after rounding | 0.44 to 0.59 | 0.29 to 0.91 | None |
| The new trace, but a gap of 18 s | 10 | 2.8 to 5.2 s, 9 of 10 at most 5 s | 0.41 to 0.62 | 0.46 to 1.45 | None |
| The new trace, but a gap of 12 s | 10 | 4.2 to 6.5 s | 0.46 to 0.70 | 0.30 to 0.99 | None |
| 256-token questions, gap 15 s, 8,192-token review every 150 s | 7 | 4.4 to 6.2 s | 0.30 to 0.67 | 0.23 to 0.44 | Control, in 3 of 7 |
| 512-token questions, gap 30 s, 8,192-token review every 120 s | 3 | 6.4 to 8.0 s | 0.56 to 0.64 | 0.34 to 0.77 | None |
| Old trace, only a longer gap of 12, 18 or 24 s | 4 each | 5.4 to 8.1 s | 0.66 to 1.00, 11 of 12 above 0.75 | Not simulated | Not recorded |

Other combinations with gaps of 10 to 30 seconds and a review every 90 to 150 seconds were also tried. They were worse for the engine, lost requests or took much longer.

A lost request makes a comparison invalid. That rules out the 8,192-token reviews beside a control that needs over 30 seconds for some questions. The gap of 18 seconds has a review ratio of 1.45 with seed 0, above the limit of 1.3.

With seed 0 the new trace gives 4.1 seconds, 0.56 and 0.72. With 5% slower steps it gives 4.3 seconds. About 70 of the 100 questions then arrive while a review is unfinished.

### What this change costs

- **The trace was chosen after a failure, with a simulation that includes the engine.** A pass is therefore weaker evidence than a pass of the first trace. Every report of a pass must say so and name the first result.
- **The questions and reviews are easier.** A pass says nothing about 512-token questions within 5 seconds, or about 8,192-token reviews.
- **The 5-second limit may still fail.** The simulation was 1 second too low for the engine in the first run.
- **It takes longer.** One run lasts at least 30 minutes instead of 10. Five pairs are about 8 hours with pauses, and one round of three systems is about 1 hour 40 minutes. A round is the smallest piece that is kept, so every start would run one round and go past the usual 60 minutes.

### Next steps

The trace is built under its new name, and the gate reads only that one. The old trace stays in the code. Simulated again with the built trace, 10 seeds gave the values in the table.

1. The test runs the baselines first. If either loses a request in the first round, it stops before any engine run.
2. Run **all three** traces again on one clean commit, into a new folder. The rule asks for the full protocol.
3. If G1 fails again, there is no second change: stop, or continue only as a decision-explanation tool with a rewritten goal.

## The second result

All three traces ran on one clean commit on the reference Mac, on mains power and without a heat warning. `bench/gate.py` read the three reports together and answered `G1: pass`.

| Field | Value |
| --- | --- |
| Gap, pause and pairs used | 15 s, 180 s and 5. All 5 pairs of all traces finished |
| Commit | `5eb08464d233924eaf2c470483aea37c37c01187` |
| When | Padding-heavy and uniform on 2026-12-25, mixed in the night to 2026-12-26 |
| Failed and interrupted runs | None. No round was left out and no request was lost |
| Reports given to the gate | In `bench-results/final/` on the reference Mac, with these SHA-256 values |
| `g1_mixed/measured-mixed-reviews-1.json` | `8685a28bafb25e916df6511421a6528f8e67fcd7440e947759dddf8fc6ee9dba` |
| `g1_uniform/measured-uniform-1.json` | `9da68cee18fe616747598b9cb1c7f8e12679f9c089acf0cf517bbbb85558c79f` |
| `g1_padding/measured-padding-heavy-1.json` | `7033cd15c15e57a64e9ac743f5fc0372f50e3ab6ed65c9d123076e16df15d047` |

Medians of the five mixed runs, in seconds:

| Value | Engine | Control | MLX-LM |
| --- | ---: | ---: | ---: |
| First text of a question, p50 | 2.09 | 2.13 | 15.85 |
| First text of a question, p95 | 3.50 | 7.55 | 51.40 |
| Slowest review | 108.1 | 49.0 | 167.0 |

In each engine run, 72 to 75 of the 100 questions arrived while a review was unfinished.

### Limits of this result

- **The first result failed.** The new trace was chosen afterwards, with a simulation that includes the engine. Its questions and reviews are shorter. The pass says nothing about 512-token questions within 5 seconds, or about 8,192-token reviews.
- **Reviews pay for it.** The slowest review took 2.2 times as long as with the control. The gate compares reviews only with MLX-LM.
- **Half of the questions gain nothing against the control.** The p50 is almost the same. The gain is in the long waits.
- **Uniform speed passed with almost no margin.** Throughput against the control was 0.951, and the limit is 0.95. The five pairs gave 0.920, 0.954, 0.990, 0.951 and 0.917.
- **Prompts of different lengths ran slower.** On the padding-heavy trace, the engine's median throughput was 11% below the control's. The gate checks only memory there.
- **MLX-LM drifted.** On the mixed trace its p95 of the first text rose to 1.196 in later runs, and its slowest review to 1.146. The engine (0.909 and 0.981) and the control (0.960 and 0.975) stayed within 0.90 to 1.10, as did all systems on the other two traces.
- **The speed check has no repeat on mains power on record.** The gap of 15 seconds came from the simulation above.
- **The raw reports are not published yet.** PRD section 13 asks for that. They are only on the reference Mac.

### Decision

| Field | Value |
| --- | --- |
| Continue, adjust or stop | Continue. G1 has passed |
| Drift | By the proposed rule of the protocol, the mixed trace would be repeated once with a longer pause. The owner accepted the result without a repeat |
| Reason | Only MLX-LM drifted. In its worst pair the engine still had 0.082 of the p95 of MLX-LM, with a limit of 0.90, and 0.699 of its review time, with a limit of 1.3 |
| Decided by | The owner |
| Date | 2026-12-26 |

Any claim from this result must name the trace, the control or MLX-LM, the first failure and the slower reviews.
