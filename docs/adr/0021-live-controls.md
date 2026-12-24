# 0021 What live controls may change

Status: accepted. Applies to WP-21.

The PRD asks for safe budget changes, class changes in the queue and paused groups, but leaves the exact rules open.

## A safe budget

A lower budget is safe if, for every pool that gets smaller:

```text
max(W + K, A + max(0, K - L)) + T + H <= new budget
```

| Symbol | Here |
| --- | --- |
| K | Everything reserved now, including paused groups |
| T | Largest temporary memory of any step the reserved work may still need: prefill, its last chunk, decode and removing one row. At the normal chunk size |
| H | Margin of the new budget |
| A | Memory in use, without buffers the engine can release. If only that makes it fit, `apply` releases them and checks again |

- All pools of a request change together, or none does.
- A larger budget needs no check beyond the allowed range. It makes no running work less safe.
- The cells of a llama.cpp model have no budget to change, because they were allocated at load. They count in W of their device pool, as in section 7, so K is not added there.
- The gateway refuses a budget below 1,024 MiB, the lowest for a whole pool. The worker does not, because with several workers it holds only a share. It refuses more than the highest percentage of the pool.
- If no calibration covers the running work, a lower budget is refused.
- The interactive reserve is not part of the check. It holds no work.
- Waiting requests hold no memory, so they never block a change. Those that could never fit the new budget end at once with `budget_exceeded`, because MEM-5 does not let impossible work wait. A preview says how many.

`preview` and `apply` run the same check. `apply` runs it again at its own step boundary, and changes the budget in the same moment.

## Class of a waiting request

- Its arrival number stays, so it goes ahead of younger requests of the new class.
- It gets the later of its old deadline and a fresh one for the new class. With only the new limit, raising a request that has waited 30 seconds would end it.
- Raised to interactive, it may use the interactive reserve, even if it is large. Clients may never raise a class. An operator may.

## Paused groups

- They keep their reservation, their group slot and their rows. Nothing joins them.
- They can lose a row to critical pressure, by the same rules as running groups, because their memory is just as useful.
- During a drain they can be resumed, but not paused. If they stay paused, they end when the grace time is over.
