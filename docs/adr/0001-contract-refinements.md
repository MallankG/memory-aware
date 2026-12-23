# 0001 Contract refinements made while building WP-01

Status: accepted. Applies before the contracts were frozen.

Writing the interfaces as code exposed gaps in the first sketch in the PRD.

| Change | Reason |
| --- | --- |
| A backend reports `CacheGeometry`. Pricing lives only in `memory` | Two modules were both going to price layouts |
| `decide` also takes the memory model | The policy may not import `memory`, but needs prices |
| `check_alone` and `update_pressure` are policy functions | Impossible requests and pressure recovery are decisions, and need replayable tests |
| Preallocated cache cells are a separate pool | They are already in the idle baseline, so the peak formula would count them twice |
| GPU memory comes from the backend, system memory from the platform | The operating system layer cannot see GPU memory in a uniform way |
| The policy chooses group IDs. Request IDs are row IDs | One plan can create a group and join it, and no ID mapping can go wrong |
| Interfaces between gateway parts were added | Keys, chat, operator routes and worker supervision are built at the same time |
| Pressure marks are whole percentages | Exact comparisons on every system |

## Changing a contract later

Make a separate change with a new record here. Say what breaks, and update the fakes and the conformance suites in the same change. Raise `PROTOCOL_VERSION` if an old worker could misread a message.
