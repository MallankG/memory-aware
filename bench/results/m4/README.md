# Results of milestone M4

There are none yet. Gate G4 needs the reference Mac, a MacBook Air M4 with 16 GB. Numbers of simulated engines, tiny models or other computers do not belong here.

```bash
uv run --no-sync python -m bench.final --long g4_decisions g4_endurance
```

After a real run, copy `g4_decisions.json`, `g4_endurance.json` and `g4_endurance/progress.jsonl` from `bench-results/final/` to this folder. Say here which commit they belong to and whether a default limit was raised. [ADR 0023](../../../docs/adr/0023-load-and-endurance.md) has the conditions for that.
