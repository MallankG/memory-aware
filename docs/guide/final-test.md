# Final test

One command runs every heavy test on the reference Mac and writes one report. You start it when the project is built.

```bash
uv run python -m bench.final
```

The report is `bench-results/final/final-report.md`, with all values in `final-report.json`. It is written again after every part, so you can read it at any time.

## Before the first start

1. Install the model: `uv run engine pull coder-7b`. For the test with two models, also `uv run engine pull coder-1.5b`.
2. Repeat the speed check of [the G1 protocol](../../bench/results/m1/README.md) on mains power, but with `--out bench-results/speed-check`. Reports in another folder would count as a change of the code. The speed test asks one question every 6 seconds on average, as chosen in [ADR 0010](../adr/0010-g1-decision.md). If a question alone takes 6 seconds or more, first choose a longer time: set `gap_s` in `bench/final/settings.toml`, note it in the ADR, and commit both. This has to happen before the first engine run.
3. Connect the Mac to power, turn off Low Power Mode, close other programs, and leave the lid open.
4. Optional: `uv run python -m bench.final --quick` tries each part. It proves nothing, and its report is in a folder of its own. Its first run also measures the memory of the model, which can take half an hour.

The command checks all this itself. It says what to fix and starts nothing until it is fixed.

## Parts

They run in this order. Speed comes before the 24-hour run.

| Part | Answers |
| --- | --- |
| `correctness` | Does the engine write what the model says? Fixed prompts alone, in a group and with unmodified MLX-LM, and the backend tests on the real model |
| `g1_proof` | Gate G1: speed and peak memory against a simple queue and unmodified MLX-LM |
| `g2_service` | Gate G2: the demonstration, the OpenAI Python client and curl, a killed worker, a lost pressure signal, privacy, no outside connections. It also needs [two real clients](#two-real-clients) that you try yourself |
| `memory` | Does the service stay in its budget under mixed work, and give memory back? |
| `pressure` | Overload and simulated pressure on the real model, and the pressure signal of macOS |
| `g3_platforms` | Gate G3: the demonstration on each system. The gate also needs a Linux and a Windows computer with an NVIDIA GPU |
| `g4_load` | First half of gate G4: 99 of 100 decisions take at most 5 ms with 64 running and 1,000 waiting requests. Also two models with one budget, a lower budget during a review, a paused reply, and a scrape every second. Up to an hour |
| `g4_endurance` | Second half of gate G4: 24 hours of mixed work end with the memory of the start, within 2%, and an empty ledger |

A part that is not in the code yet is listed as not tested.

The mixed trace of `g1_proof` alone takes at least 3 x pairs x (99 x gap + pause) seconds. With 5 pairs, a pause of 120 seconds and a gap of 6 seconds, that is about 3 hours.

## Two real clients

Gate G2 needs one editor extension and one chat app that work without changes. Only you can try them. Until then the gate is "not tested", even if all automatic checks passed.

1. Run the final test. It writes `bench-results/final/clients.toml` with empty fields.
2. When it has finished, start the service from the same checkout, without changing the code: `uv run engine serve coder`. If you have not used it before, first follow [Setup](setup.md).
3. Connect the editor extension and the chat app. [Clients](clients.md) has the address, the key and the model name. Ask each of them a question, and stop one reply halfway.
4. Fill in name, version, date and `worked = "yes"` or `"no"` for both. A note is optional. Leave the lines `commit` and `machine` as they are.
5. Stop the service and start the final test again with the same command. It uses its finished service tests again and only judges the new record.

One client that did not work makes the gate "failed". You can change the record later, and the next start judges it again.

The record counts only for the commit and the machine in the file. After a change of the code, rename the file, start the final test for a new one, and try both clients again. The final test never overwrites the file. Do not add it to the repository, because a new commit makes every part start over.

## Interruptions

Press Ctrl-C at any time, and start the same command again to continue.

- Finished parts are kept if the commit, the machine and the settings are the same. Otherwise they start over, and the old data stays in a folder ending in `.old-1`, `.old-2` and so on.
- `g1_proof` also keeps every finished round. A round is one run of all three systems. An interrupted round starts again, because the systems of a pair must run under the same conditions. The report lists every round that was not used.
- If the Mac sleeps, loses power or changes its power mode during `g1_proof`, that part stops and the others go on. Start the command again for the rest.
- The 24-hour run in `g4_endurance` is one piece. After Ctrl-C, sleep or a change of the clock it starts from zero, and the report says how many runs were interrupted.

| Option | Effect |
| --- | --- |
| `--parts NAME ...` | Only these parts |
| `--skip NAME ...` | All but these |
| `--again NAME ...` | Repeat a finished part. Leave it out when you continue after an interruption |
| `--out FOLDER` | Another folder |
| `--list` | Show the parts |

## Results

| Result | Meaning |
| --- | --- |
| passed | Everything that this part checks was measured and is good |
| failed | Something was measured and is not good, or the part crashed |
| not tested | No answer. The reason is in the report. This is never a pass |

A gate that cannot be decided, for example because a request was lost, is "not tested". The report has a section "Not tested" with every gap, also those inside parts that passed.

A bad result is a result. Do not repeat a part because its numbers look bad. [ADR 0010](../adr/0010-g1-decision.md) says what happens if G1 fails. Reports hold no names, keys or prompts. The raw data can: `pytest.log` and `crash.txt` may contain folder names, so read them before you publish them.
