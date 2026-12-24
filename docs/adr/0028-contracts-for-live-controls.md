# 0028 Contract additions for live controls

Status: accepted. Needed by WP-09, WP-13, WP-21 and WP-22.

| Change | Reason | Written by | Used by |
| --- | --- | --- | --- |
| `RequestRegistry.set_class` | After an operator changes a class, `GET /api/requests` would keep showing the old one | WP-13 | WP-21 |
| `Load.first_generation`, `Load.first_group_id`, both 1 by default | A restarted worker counted from 1 again, so an edit made before the restart could match a new group or new settings by accident | WP-09 | The engine |

## Class

The route calls `set_class` only after the engine has accepted the change. If the request has ended meanwhile, nothing changes, because the record keeps the class it ended with. Every wrapper around the registry must pass the call on.

## Numbers after a restart

The supervisor does not use the last number it saw plus one. Its last report can be seconds old, so the lost worker may have gone further. It gives every start its own range:

```text
first = 1 + ((starts - 1) % 1000) * 1,000,000
```

- One process would need a million groups or budget changes to reach the next range.
- The remainder keeps group IDs below 1,000,000,000, the size of the block that the router gives each process (0020). A range is used again only after 1,000 restarts.
- Group versions still start at 1. The group ID already tells old groups from new ones.

Both fields have defaults and an old worker ignores them, so `PROTOCOL_VERSION` stays 1. The engine and the supervisor do not use them yet. That is part of the WP-21 wiring, with a test for an edit that arrives after a restart.
