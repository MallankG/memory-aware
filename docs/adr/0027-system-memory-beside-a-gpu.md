# 0027 Telling a platform about a separate GPU

Status: accepted. Needed by WP-09, WP-16, WP-17 and WP-18.

System memory is the pool `unified` when the model runs in it, and `host` beside a separate GPU. Only the backend knows which, and a platform may not import one. An installed GPU proves nothing, because the backend may not use it.

| Change | Effect |
| --- | --- |
| `PlatformPlugin.create` takes `separate_gpu`, false by default | The worker passes `bool(backend.device_pools())`. Every existing call to `create()` keeps its meaning |

Whoever works out an automatic budget needs the same answer: 50% of RAM for `unified`, but 25% for `host` (PRD section 7). A platform made with plain `create()` always reports `unified`, so do not derive a budget from it on a machine with a GPU.

macOS accepts the argument and ignores it, because Apple silicon has one shared memory. The messages between gateway and worker are unchanged.
