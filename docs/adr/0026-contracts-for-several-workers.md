# 0026 Contract additions for several workers

Status: accepted. Needed by WP-09, WP-10, WP-13, WP-14, WP-20 and WP-22.

| Change | Reason | Written by | Used by |
| --- | --- | --- | --- |
| `WorkerClient.models` holds every alias of the service, also while a worker loads, restarts or is stopped. It is empty only before the first configuration is known | A client would otherwise hear `model_not_found` during a restart, and would not try again | WP-09, WP-20 | WP-10 |
| `PoolStatus.projected_peak`. None means not known, never zero | An operator sees what is reserved, but not how high use can still go | The engine | WP-13, WP-14, WP-22 |
| `StatusReport.workers` with alias, state, reason and share | One report could not say which model is loading or how the budget is divided | WP-20 | WP-13, WP-14 |
| `Load.victim_order`, from 0 to 4 | Each engine decides alone, so one pressure event could cancel a request in every worker | WP-20 through WP-09 | The engine |

Every new field has a default, and an old worker ignores fields it does not know. `PROTOCOL_VERSION` stays 1. Only the meaning of `models` changes, and nothing has used the old one yet.

## What limits the wait for a victim

An engine with `victim_order` n waits up to n half seconds after pressure becomes critical, so never more than 2 seconds. With 0, nothing changes.

| Question | Rule |
| --- | --- |
| Can the wait cause an allocation failure in this worker? | No step runs and nothing is admitted at critical pressure, so a waiting worker does not ask for more cache. It releases unused memory before it waits |
| When does it not wait? | After a failed allocation of its own, or while its own use is above its share, because its own memory is then the problem. Also not while available memory is unknown or its reading is older than 2 seconds, because the early end below depends on it |
| When does the wait end early? | When available memory falls below half of the critical mark, or its reading becomes older than 2 seconds. Then every worker acts |
| When does it end without a victim? | When pressure is no longer critical, normally because an earlier worker gave memory back |
| What does it need after the wait? | A reading or native signal from after the wait began, as between two victims today. An old signal does not justify a second victim |

Half of the critical mark is chosen, not measured. The final load test records available memory at the start and end of every wait, so the value can be confirmed or changed.

What remains: another program can take memory during the wait. The wait makes that risk longer by at most 2 seconds. The order is also fixed, so an earlier worker can end interactive work while a later one runs background work. Give the least important model the number 0, so that it goes first.

The engine does not read `victim_order` yet. That change follows WP-21, because both edit the engine loop, and it needs a test for every rule above. Until then, one event can still cancel work in several workers.
