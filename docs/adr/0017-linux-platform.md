# 0017 Memory and pressure on Linux

Status: accepted for `platforms/linux/`. The contract change at the end is only proposed.

## File cache inside a container

A control group is charged for every file its processes read. The kernel keeps that cache until the limit is reached. If it counted as used, reading a model file would make a healthy worker look short of memory for good.

Available memory is the limit, less usage, plus active and inactive file pages, less mapped file pages.

- Active pages are included. A model file that was read twice, for its checksum and for loading, is active but no longer needed.
- Mapped files count as used. A model that runs from a mapped file needs those pages at every step, so dropping them would only cause reading.
- If the cache figures are missing, all usage counts.

This is worked out for each visible group, because a group above can have a lower limit and is shared with neighbors. The smallest result counts, and never more than `MemAvailable`.

## Limits

The pool is the smallest of physical memory and all limits seen from the process. On version 2, `memory.high` counts as a limit too, because the kernel slows a group down hard above it. On version 1, `hierarchical_memory_limit` also shows limits above what a container can see.

## Process memory

The proportional set needs a walk over all pages. Measured on this 4-core virtual machine with 4 KiB pages: 9 ms for 1 GiB, 25 ms for 4 GiB. The resident set takes about 0.01 ms at any size. The engine reads four times a second between steps.

So the slow file is read at most every 10 seconds, and never for more than 1% of the time. It gives the part that belongs to other processes. That part is subtracted from the resident set, which is read every time. If the slow file cannot be read, the resident set counts in full.

## Pressure

- **Polling, not a trigger.** A trigger must write to the pressure file, which is read-only in an ordinary container.
- **Counters, not averages.** The cumulative counters were current at every read on kernel 6.18. The averages next to them changed only every two seconds and faded slowly after the cause was gone.
- **Every 0.5 seconds**, from the process's own version 2 group, or from the whole system if that is not readable.

| Level | When, in one interval |
| --- | --- |
| Constrained | Some task waited for at least 10% of the time, or all tasks for at least 30% |
| Critical | All tasks waited for at least 30%, in two intervals in a row |

These are starting values, not calibrated. WP-19 replaces them. Critical needs two intervals because it cancels requests.

An event is dated at the start of its interval. The engine cancels a second request only for a critical signal newer than the last cancellation. Dating it at the end would let stalls from before a cancellation justify the next one.

## Proposed contract change: which pool a platform reports

A pool is `unified` when the model runs in system memory, and `host` beside a separate GPU. Only the backend knows which, and a platform may not import one. `PlatformPlugin.create` takes no argument, so nobody can tell the platform. An installed GPU proves nothing: MLX on the CPU keeps its cache in `unified` even on a machine with one, and the engine refuses a model whose pool has no budget.

```python
class PlatformFactory(Protocol):
    def __call__(self, *, separate_gpu: bool = False) -> Platform: ...


@dataclass(frozen=True, slots=True)
class PlatformPlugin:
    name: str
    probe: Callable[[], Availability]
    create: PlatformFactory
```

The worker would call `plugin.create(separate_gpu=bool(backend.device_pools()))`. The gateway and the CLI keep calling `create()`.

- Affected: `create` in the fake, macOS and Windows plugins has to accept the argument. macOS can ignore it.
- The Linux `create` accepts it already, and its default satisfies the present contract.
- Until then a machine with a GPU reports its system memory as `unified`. The engine still works, but the status shows the wrong name, and the automatic budget would be 50% of RAM instead of 25%.
