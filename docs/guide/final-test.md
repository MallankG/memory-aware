# Final tests

The heavy tests on the reference Mac. Each one is started by its name, and most of them pause after about an hour. Without a name, the command starts nothing. It shows every test, how long it takes and how far it is:

```bash
uv run python -m bench.final
```

Start one of them, for example:

```bash
uv run python -m bench.final g1_uniform
```

The report is `bench-results/final/final-report.md`, with all values in `final-report.json`. It covers all tests and is written again after each one.

## Before the first start

1. Install the model: `uv run engine pull coder-7b`. For the test with two models, also `uv run engine pull coder-1.5b`.
2. Repeat the speed check of [the G1 protocol](../../bench/results/m1/README.md) on mains power, but with `--out bench-results/speed-check`. Reports in another folder would count as a change of the code. The settings of the speed tests are fixed in [ADR 0010](../adr/0010-g1-decision.md). Do not change them.
3. Connect the Mac to power, turn off Low Power Mode, close other programs, and leave the lid open.

The command checks all this itself. It says what to fix and starts nothing until it is fixed.

## The tests

| Test | Answers | Time |
| --- | --- | --- |
| `g4_decisions` | First part of gate G4: 99 of 100 decisions take at most 5 ms with 64 running and 1,000 waiting requests | Minutes |
| `correctness` | Does the engine write what the model says? Fixed prompts alone, in a group and with unmodified MLX-LM, and the backend tests on the real model | About 2 minutes |
| `memory` | Does the service stay in its budget under mixed work, and give memory back? | About 2 minutes |
| `pressure` | Overload and simulated pressure on the real model, and the pressure signal of macOS | About 11 minutes |
| `g1_padding` | Gate G1: peak memory when long and short prompts share a group | About 1 hour 15 minutes. Can pause |
| `g1_uniform` | Gate G1: total speed with many equal jobs | About 1 hour 15 minutes. Can pause |
| `g1_mixed` | Gate G1: how long short questions wait while a review arrives every minute | About 1 hour 40 minutes a round, 5 rounds. Can pause |
| `g2_service` | Gate G2: the demonstration, the OpenAI Python client and curl, a killed worker, a lost pressure signal, privacy, no outside connections. It also needs [two real clients](#two-real-clients) that you try yourself | About 6 to 8 minutes. Can pause |
| `g3_platforms` | Gate G3: the demonstration on each system. The gate also needs a Linux and a Windows computer with an NVIDIA GPU | About 25 minutes on the Mac. Can pause |
| `g4_service` | Two models with one budget, a lower budget during a review, a paused reply, and a scrape every second. No gate needs it | About 2 minutes. Can pause |
| `g4_short_run` | Two hours of mixed work. It finds a leak early, but it does not close gate G4 | 2 hours and preparation, in one piece |
| `g4_endurance` | Last part of gate G4: 8 hours of mixed work end with the memory of the start, within 2%, and an empty ledger | 8 hours and preparation, in one piece. Starts only with `--long` |

Gate G1 passes only if all three of its tests pass. The first test that needs the model also measures its memory, which can take half an hour. The result is kept for the others.

The times are from the reference Mac, some with the memory of the model already measured. After a test has run, the list shows the time it really took.

`g4_endurance` fits into one night. Leave the Mac on power with the lid open.

## Progress

- Bars show the work that is done and, where it is known, the time that is left.
- `bench-results/final/progress.log` has every step with its time. To follow it from a second window: `tail -f bench-results/final/progress.log`
- The bars are drawn by the waiting program, not by the one that is measured.

## Two real clients

Gate G2 needs one editor extension and one chat app that work without changes. Only you can try them. Until then the gate is "not tested", even if all automatic checks passed.

1. Run `uv run python -m bench.final g2_service`. It writes `bench-results/final/clients.toml` with empty fields.
2. When it has finished, start the service from the same checkout, without changing the code: `uv run engine serve coder`. If you have not used it before, first follow [Setup](setup.md).
3. Connect the editor extension and the chat app. [Clients](clients.md) has the address, the key and the model name. Ask each of them a question, and stop one reply halfway.
4. Fill in name, version, date and `worked = "yes"` or `"no"` for both. A note is optional. Leave the lines `commit` and `machine` as they are.
5. Stop the service and start `g2_service` again. It uses its finished service tests again and only judges the new record.

One client that did not work makes the gate "failed". You can change the record later, and the next start judges it again.

The record counts only for the engine and the machine in the file. After a change of the engine, rename the file, start `g2_service` for a new one, and try both clients again. The command never overwrites the file.

## Pauses and interruptions

A test starts no new piece when that would probably take the whole start past 60 minutes. Start the same command again to continue. `--minutes 180` allows more, for example over night. At least one piece runs at each start, so a start can take longer if a single piece does. You can also press Ctrl-C at any time.

- A piece of gate G1 is a round, meaning one run of all three systems. An interrupted round starts again, because the systems of a pair must run under the same conditions. The report lists every round that was not used.
- A piece of the service tests is one file or one test.
- Results are kept as long as the engine, the baselines, the workloads, the machine and the settings are the same. A change of tests or documents does not matter. Otherwise a test starts over, and its old data stays in a folder ending in `.old-1`, `.old-2` and so on.
- A failed test stays failed, also when the test itself was corrected. Repeat it with `--again`.
- If the Mac sleeps, loses power or changes its power mode during a round, the test stops. Start the command again for the rest.
- `g4_short_run` and `g4_endurance` are one piece. After Ctrl-C, sleep or a change of the clock they start from zero, and the report says how many runs were interrupted.

Results from before the new speed trace of 2026-12-25 do not count any more, because the workloads and settings changed. They stay on disk, in `g1_proof` or in folders ending in `.old-1`. Keep them: they are the first result of gate G1.

| Option | Effect |
| --- | --- |
| `--minutes N` | Start nothing more after about this time. The default is 60 |
| `--again` | Repeat the named tests from the start. Leave it out when you continue |
| `--long` | Confirms the 8 hours of `g4_endurance` |
| `--quick` | Only tries the named tests. It proves nothing, and its report is in a folder of its own |
| `--out FOLDER` | Another folder |

## Results

| Result | Meaning |
| --- | --- |
| passed | Everything that this test checks was measured and is good |
| failed | Something was measured and is not good, or the test crashed |
| not tested | No answer. The reason is in the report. This is never a pass |

A gate that cannot be decided, for example because a request was lost, is "not tested". The report has a section "Not tested" with every gap, also those inside tests that passed.

A bad result is a result. Do not repeat a test because its numbers look bad. [ADR 0010](../adr/0010-g1-decision.md) says what happens if G1 fails. Reports hold no names, keys or prompts. The raw data can: `pytest.log` and `crash.txt` may contain folder names, so read them before you publish them.
