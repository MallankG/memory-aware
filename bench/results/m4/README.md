# Results of milestone M4

Gate G4 passed on 2026-12-30 on the reference Mac, a MacBook Air M4 with 16 GB. Both results belong to commit `d45d718`. Numbers of simulated engines, tiny models or other computers do not belong here.

| Test | Measured | Limit |
| --- | --- | --- |
| `g4_decisions`: p99 of 6,065 decisions with 64 running and 1,000 waiting requests | 2.3 ms | 5 ms |
| `g4_endurance`: change of memory after 8 hours of mixed work with the 7B model | +0.14% | 2% |
| `g4_endurance`: ledger at the end | Empty | Empty |

What the numbers also say:

- The longest decision took 25.5 ms. The first decision of each engine, with nothing remembered, took up to 11.9 ms. The gate asks only for p99 of all.
- In the 8 hours, 2,686 requests were sent. 1,852 were completed and 572 were refused because the queue was full. Others were canceled, or ended by simulated pressure or a killed worker. Memory use was never above the budget.
- Memory pressure was simulated.
- No default limit was raised. [ADR 0023](../../../docs/adr/0023-load-and-endurance.md) has the conditions for that.
- `g4_service` is not part of the gate. One of its four tests failed on this commit, because the test itself used an old status report.

| File | Holds |
| --- | --- |
| `g4_decisions.json`, `g4_endurance.json` | The results with machine and versions |
| `progress.jsonl` | One line per minute of the 8 hours |

To repeat it:

```bash
uv run --no-sync python -m bench.final --long g4_decisions g4_endurance
```
