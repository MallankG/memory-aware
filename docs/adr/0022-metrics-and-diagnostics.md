# 0022 Where metrics come from

Status: accepted.

| Question | Decision | Reason |
| --- | --- | --- |
| Who counts | The gateway, in its own memory | A worker restart then resets nothing. After a gateway restart all counters start at zero, which Prometheus expects |
| How events reach the counters | `observe(app)` replaces `open` and `record` on the registry object itself | Every request event passes through `record`, so no other package has to call anything. A wrapper object hid the type of the registry, and the operator status then lost its last decisions |
| How often the worker is asked | At most one open question, and at most one per second, however many scrapers there are | The engine answers between two steps |
| Slow worker | A scrape waits 1 second. It then uses the last report if that is at most 10 seconds old and shows its age | An old value that looks new is worse than none |
| Loading or failed worker | It is not asked. The scrape is still 200 with counters and worker state, `engine_status_available` is 0, and gauges from the worker are absent | A zero would look like an empty queue |
| Label values | Fixed sets only. Everything else becomes `other` | Neither a client nor a broken worker can add a series |
| Pool label | The kind of pool, then `device_2` and so on, up to four per kind | Pool IDs are chosen by adapters |
| Diagnostics | Built field by field from numbers and closed sets | Removing secrets from a full dump misses the ones nobody thought of |
| Model alias | A label of `engine_model_state` only, for at most 8 aliases from `WorkerClient.models`, then `other`. Left out of the export | That list is fixed at startup, and clients already see it in `GET /v1/models`. An export goes to other people |
| How a request ended | The state and reason of the registry record, not the event | The registry decides, also when the last event contradicts the state |

The cost of replacing the two methods: a registry with fixed slots would refuse it, and the app would then fail at startup. Two apps on one registry would both count its requests.
