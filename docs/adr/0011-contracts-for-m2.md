# 0011 Contract additions for M2

Status: accepted. Applies before WP-09 to WP-14 start.

Those packages are built at the same time, and each of these gaps involves two of them.

| Addition | Reason | Written by | Used by |
| --- | --- | --- | --- |
| `ModelProfile`, `Catalog.profile`, `GatewayContext.profiles` | Reply limits and sampling defaults come from the catalog, and the chat API could not see them | WP-12 | WP-10 |
| `IntakeLimits` in `Settings` and `GatewayContext` | Section 9 makes the intake limits configurable, but no type held them | WP-11 | WP-09, WP-10 |
| `Authenticator.is_active` | Revoking a key must end its queued and active work, also when another process revoked it | WP-11 | WP-09 |
| `PromptRejected` | A chat template that refuses the messages is the client's mistake, but looked like a backend failure | WP-04 | WP-09 |

`Detokenizer.finish()` may drop a character cut off by the reply limit or return U+FFFD for it. Both are valid Unicode, so both are allowed.

Nothing existing changes meaning, except that the MLX tokenizer now raises `PromptRejected`, which is still a `BackendError`. Every new field has a default. The messages between gateway and worker are unchanged, so `PROTOCOL_VERSION` stays 1.
