# 0022 Where metrics come from

Status: accepted.

| Question | Decision | Reason |
| --- | --- | --- |
| Who counts | The gateway, in its own memory | A worker restart then resets nothing. After a gateway restart all counters start at zero, which Prometheus expects |
| How events reach the counters | `observe(app)` wraps the request registry in the app's context | Every request event passes through `RequestRegistry.record` once, so no other package has to call anything |
| How often the worker is asked | At most one open question, and at most one per second, however many scrapers there are | The engine answers between two steps |
| Slow worker | A scrape waits 1 second. It then uses the last report if that is at most 10 seconds old and shows its age | An old value that looks new is worse than none |
| Loading or failed worker | It is not asked. The scrape is still 200 with counters and worker state, `engine_status_available` is 0, and gauges from the worker are absent | A zero would look like an empty queue |
| Label values | Fixed sets only. Everything else becomes `other` | Neither a client nor a broken worker can add a series |
| Pool label | The kind of pool, then `device_2` and so on, up to four per kind | Pool IDs are chosen by adapters |
| Diagnostics | Built field by field from numbers and closed sets | Removing secrets from a full dump misses the ones nobody thought of |
| Model alias | Left out | An alias is free text from the settings |

The cost of wrapping: code that keeps the registry it got before the app was built bypasses the counters. Routes must use the `Context` dependency, as they already do.
