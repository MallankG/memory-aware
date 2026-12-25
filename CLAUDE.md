# Working rules

Read `docs/PRD.md` for the design. Section 11 has the order of packages and section 12 says which paths each one owns.

## Build in parallel, merge in sequence

This is the owner's standing decision. It replaces the PRD rule that a wave starts only when everything before it has merged.

- Start every work package that can begin, at the same time. Use one subagent and one worktree per package, and share packages between chats when more than one is open.
- Do not wait for a gate or for an earlier package to merge. Build against the contracts and the fakes.
- A package that joins others, such as WP-15, prepares early and finishes after they merge.
- Before starting, agree which chat owns which package. Never build the same package twice.
- One package, one branch, one pull request. Merge in package order, after a code review and green CI on the current head. Update a later branch from `main` before it merges.
- If a package needs a contract change, make that a small pull request of its own and tell the other chats.

## Gates

G1 is postponed, not passed. It runs with the other heavy tests when the project is built. Do not claim that the engine is faster than a simple queue or MLX-LM until it passes. Never report simulated, tiny-model or CPU results as real performance.

## Branch names

Name a package branch `wp-NN-target`, such as `wp-09-worker` or `wp-17-linux-platform`. Name other branches after what they change, such as `contracts-m2`. Never use a `claude/` prefix.

## Tests

- While building, run only the tests of the code you changed, plus the static checks below.
- Do not run the full suite, benchmarks, endurance runs or real-model tests between packages.
- CI runs the full automatic suite once per pull request update and on `main`. It must be green before a merge.
- The heavy tests are in `bench/final`, one file each, and the owner starts them by name. They cover the gates, real memory use, output correctness, pressure, recovery and the endurance run, and write one report. They must resume after an interruption and must state what they could not test.
- Keep each start short, about an hour. Show progress, say beforehand how long a test takes, and never start a longer one without a clear yes from the owner.

```bash
uv run ruff format --check . && uv run ruff check . && uv run mypy && uv run mypy --platform win32 && uv run mypy --platform darwin && uv run lint-imports
uv run pytest tests/<your module>
```

Do not mention subagents or chats in the PRD.
