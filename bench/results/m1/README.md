# G1 run protocol

How to produce and check the evidence for gate G1 (PRD section 13). The first result failed on 2026-12-25. Its trace was `mixed`, and [ADR 0010](../../../docs/adr/0010-g1-decision.md) has the numbers. The one allowed change replaced it with `mixed-reviews`: 100 questions of 256 tokens, 15 seconds apart on average, and a review of 4,096 tokens every 60 seconds.

The reference Mac is a MacBook Air M4 with 16 GB. All three traces use the default 7B model and the automatic budget, which is 8,192 MiB on this Mac. The gate accepts only one model for all three traces, and each report names it.

**The final tests run steps 6 to 8 for you.** `uv run python -m bench.final g1_mixed`, `g1_uniform` and `g1_padding` take the gap, the pause and the number of pairs from `bench/final/settings.toml`. They keep every finished round after an interruption, and check power, sleep and the commit. Instead of the pilot in step 5, a test stops before the first engine run of a trace if a baseline loses a request. Steps 1 to 4 and the choice in step 5 stay yours. See `docs/guide/final-test.md`. The rest of this file explains the rules and the way by hand.

## Rules

- Never look at an engine result before step 5 is committed.
- Keep every report, also failed and repeated ones. Never edit one.
- Do not repeat a run because its numbers look bad.
- Do not commit, pull or change code between step 6 and the gate. The three reports must come from the same clean commit. New report files do not matter, because they are not tracked.
- An interrupted `engine bench` writes no report. Note the time and reason in the decision record, then start that trace again.

## 1. Set up

Start in the folder of the checkout, on mains power, with Low Power Mode off and other applications closed. Put the Air on a hard surface in a cool place, with the lid open.

Install `uv` if it is missing, then open a new terminal in the same folder:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

```bash
uv sync --extra mlx
uv run pytest
git status --short
sw_vers
pmset -g batt
pmset -g | grep -E 'lowpowermode|powermode'
```

- The tests must pass, and `git status` must print nothing.
- The last command must print a line ending in `0`. If it prints nothing, stop and report it. The gate refuses reports without a power mode, so the reader in `bench/environment.py` must be fixed first.

## 2. Get the default model

About 4.1 GiB.

```bash
export MODEL="$HOME/models/coder-7b"
uv run hf download mlx-community/Qwen2.5-Coder-7B-Instruct-4bit --revision 019cc73c45c770444708a6dd8690c66243cc5c80 --local-dir "$MODEL"
uv run python -c "import os, pathlib, bench.runner as r; print(r.model_revision(pathlib.Path(os.environ['MODEL'])))"
```

The last command must print `files-d0d28795e667bd3e`. The gate refuses any other model.

## 3. Speed check

One question of 512 tokens, alone, on unmodified MLX-LM. It is not a gate trace.

```bash
caffeinate -is uv run engine bench bench/results/m1/speed-check.json --backend mlx --target mlx_lm --model-path "$MODEL" --alias coder-7b --runs 3 --pause 60 --out bench/results/m1/raw/speed-check
```

Read these from "Values per run" and take the median:

| Symbol | Meaning | From the report |
| --- | --- | --- |
| T | Time to read one question | `ttft_p50_s.interactive` |
| C | Time to answer one question alone | `completion_s.interactive` |
| P | Prompt tokens per second | `512 / T` |
| D | Reply tokens per second | `63 / (C - T)` |

If T alone is above 5 seconds, the absolute limit cannot be met. Stop and tell the owner.

## 4. Choose the gap

`--gap` is the mean time between questions in `mixed`. The default of 1 second may be far too short for this Mac. See [the conflict](#the-gap-conflict) below. The owner chose 6 seconds on 2026-12-24 and kept the trace. After the first result, the owner approved `mixed-reviews` with 15 seconds. Do not choose again: the one allowed change is used up.

## 5. Fix the settings

Write the gap, the pause and the number of pairs in `docs/adr/0010-g1-decision.md`, and commit it. The pause lets the fanless Air cool down. It comes before every run of every system and is stored in the report. It is 180 seconds now, because the first result drifted at 120. That is a guess, not a measured need.

Run this in the same terminal and type the three numbers from the decision record. It works in the default shell of macOS.

```bash
read "GAP?Gap in seconds: "; read "RUNS?Pairs, at least 5: "; read "PAUSE?Pause in seconds: "
```

Then test the settings on the baselines only. This also measures how much temporary memory the model needs on this Mac, before any timed run. The control and the engine both plan with that table. How long it takes with the 7B model is not known yet. It uses up to the whole memory budget, so keep other applications closed.

```bash
caffeinate -is uv run engine bench mixed-reviews --backend mlx --target mlx_lm --target fifo --model-path "$MODEL" --alias coder-7b --runs 1 --gap "${GAP:?}" --pause "${PAUSE:?}" --calibration bench/results/m1/raw/calibration.json --out bench/results/m1/raw/pilot
```

The table is kept in `calibration.json` and later commands add only the sizes that are missing. Do not edit it, and do not commit it before step 8: a tracked file that changes makes the commit unclean. If the measurement stops, run the command again. It continues from the file.

Every request must be `finished`. The control refuses a question when 32 requests wait, and drops one that has waited 30 seconds. One lost request makes the whole comparison invalid. If that happens, stop and record it in the decision record. No further change is allowed.

## 6. Run the three traces

The baselines come first in the list. The first one also measures the arrival times. The runner alternates the order by itself and starts a new process for every run.

Every report stores the calibration table it used.

```bash
caffeinate -is uv run engine bench mixed-reviews --backend mlx --target mlx_lm --target fifo --target engine --model-path "$MODEL" --alias coder-7b --runs "${RUNS:?}" --gap "${GAP:?}" --pause "${PAUSE:?}" --calibration bench/results/m1/raw/calibration.json --out bench/results/m1/raw/gate
```

```bash
caffeinate -is uv run engine bench uniform --backend mlx --target mlx_lm --target fifo --target engine --model-path "$MODEL" --alias coder-7b --runs "${RUNS:?}" --pause "${PAUSE:?}" --calibration bench/results/m1/raw/calibration.json --out bench/results/m1/raw/gate
```

```bash
caffeinate -is uv run engine bench padding-heavy --backend mlx --target mlx_lm --target fifo --target engine --model-path "$MODEL" --alias coder-7b --runs "${RUNS:?}" --pause "${PAUSE:?}" --calibration bench/results/m1/raw/calibration.json --out bench/results/m1/raw/gate
```

One mixed run lasts at least 30 minutes, because the last question arrives then. The whole mixed trace takes about 8 hours.

Leave the Mac alone and on mains power. Stop when:

| Event | Action |
| --- | --- |
| Heavy swapping, or macOS warns about memory | Stop with Ctrl-C. Record it |
| The Mac slept, lost mains power or ran something else | Stop, record it, and run that trace again |
| A run crashes | Let it continue. The report keeps the failed run |
| All three reports are written | Stop. Do not run more |

## 7. Check for drift

Each report ends with a "Drift" table: the median of the later runs divided by the median of the earlier ones, for each system. 1.000 means no change. Without a fan, a slow rise in times suggests heat.

Alternating the order protects the ratios between systems, but not the absolute limit. Proposed rule: if `ttft_p95_s.interactive`, `completion_s` or `output_tokens_per_s` is outside 0.90 to 1.10 for any system, repeat that trace once with a longer pause. Use the new report whatever it says, keep both, and record it. The gate does not check this.

## 8. Run the gate

If a trace was repeated, use the highest number of that trace.

```bash
uv run python -m bench.gate --reference --first-text-limit 5 --limit-confirmed 2026-12-23T22:48:00Z bench/results/m1/raw/gate/measured-mixed-reviews-1.json bench/results/m1/raw/gate/measured-uniform-1.json bench/results/m1/raw/gate/measured-padding-heavy-1.json | tee bench/results/m1/raw/gate/gate.txt
```

Now fill in the results in the decision record, and commit everything:

```bash
git add bench/results/m1/raw docs/adr/0010-g1-decision.md
git commit -m "WP-08: G1 raw data and decision"
```

## How the gate decides

Values are defined in `docs/handoff/WP-05.md`. In short, p95 is the nearest rank: the value at position `ceil(0.95 x n)` of the sorted waits. A question that did not finish counts as infinitely slow. Runs are paired by number, and each ratio is the median over the pairs. The absolute limit uses the median of the p95 values. A value exactly at a limit passes.

Each criterion passes, fails or is `not evaluable`. G1 passes only if all of them pass. It is never evaluable when:

- a report is simulated, missing or given twice
- a system has fewer than 5 runs, a missing run number or a repeated one, or the order did not alternate
- the mixed trace has fewer than 100 interactive requests
- the machine, OS, versions, commit, power mode or power source differ, or the commit or power mode is unknown
- a run broke, or a request did not finish, in either system of a comparison
- engine and control did not report the same memory budget
- for the absolute limit: no `--reference`, no confirmation before the reports, not an Apple silicon Mac, or not the default model

One engine allocation failure fails the gate, even if other data is missing.

The gate cannot see a report that was never given to it, so list every extra report in the decision record.

## The gap conflict

This section is about the first trace, `mixed`. It explains why a single review could not work.

`mixed` has one review of 8,192 tokens, then 100 questions of 512 tokens at random times with a mean gap. The test should show questions competing with the review. Two things pull the gap in opposite directions.

**Too short: overload.** Questions alone need more prompt reading than the Mac can do when

> gap < 512 / P, which is the same as gap < T

Replies need time too, so the real limit, called c here, lies between T and C. Below it the queue grows until the control refuses or drops requests, and nothing can be compared.

**Too long: the review is over.** Questions start after the first review step, which is 2,048 tokens on MLX-LM. What is left of the review takes about W = 6,144 / P + 256 / D seconds alone. While questions take a share c / gap of the machine, the review lasts about W / (1 - c / gap). The number of questions that arrive during it is therefore about

> N = W / (gap - c)

At least 50 of 100 questions meet the review only if the gap is at most c + W / 50. That is a narrow window just above overload, where small changes in speed or heat decide the outcome.

p95 looks at the slowest five or six questions. With N below 6, it says almost nothing about the review. With N of 6 or more, it mostly describes the questions that met the review.

**Estimate for a base M4, not measured on this Mac.** Published llama.cpp figures give about 221 prompt tokens per second for a 7B Q4_0 model ([ggml-org/llama.cpp discussion 4167](https://github.com/ggml-org/llama.cpp/discussions/4167)). That is another runtime and another model. It gives T of about 2.3 s. The default gap of 1 second would then ask for more than twice what the Mac can read. Counting prompts only, a gap of 4.6 s would let about 12 questions meet the review. Use the speed check instead of these figures.

**Options.** The owner chose option A with a gap of 6 seconds.

| Option | What it changes |
| --- | --- |
| A. Keep the trace, with a gap between c and c + W / 20 | No code. About 20 or more questions meet the review. The rest arrive on a quiet Mac |
| B. Several reviews in sequence, at a gap well above c | Most questions meet a review. A new trace version, longer runs, and a decision on how to compare the completion of several reviews. The gate now uses the slowest one |
| C. One longer review, prompt or reply | More questions meet it. More memory per run on a 16 GB Mac, and no longer the 8,192-token review of the PRD demonstration |
| D. Shorter questions | Lowers T and c. Departs from the 512-token questions of the PRD, and makes the 5-second limit easier |
| E. Count only questions that arrive during the review | Measures the right thing. Fewer than the 100 requests the PRD asks for, unless more are added, and a change to the gate |

Any change to the trace or the gate must be made and recorded before the first engine run.
