# RFC-0012: AI-Generated Value State Model

- Status: Accepted; metadata foundation implemented (pre-V1)
- Authors: Coheryn Contributors
- Created: 2026-08-28
- Architecture: sections 27, 28, 29, 33, and 67
- Depends on: RFC-0014, RFC-0015, RFC-0028
- Supersedes: none

## Summary

Coheryn represents a generated value as application-owned output plus durable
database-owned control metadata. The metadata binds one output row/column to
exact source versions and hashes, immutable model and prompt identities,
canonical parameter and output hashes, generation time, lifecycle state, and
validation outcome. Generated state is therefore not inferred from whether a
plain `TEXT`, `BLOB`, or `VECTOR` happens to be non-NULL.

## Motivation

AI output can become invalid when source data, model selection, prompt
selection, parameters, or validation policy changes. Treating it as an
unqualified scalar loses this dependency information and makes stale output
indistinguishable from current output. Coheryn needs a durable, deterministic
state model before it can define asynchronous obligations or query consistency.

## Decision

### Identity and payload ownership

Each generated-value record receives a never-reused `ObjectId`. The record
identifies one output by stable table, logical row, and column IDs. The actual
application value remains in its ordinary authoritative heap/vector storage;
catalog metadata stores only its SHA-256 identity. This avoids duplicating
potentially large or sensitive payloads in copy-on-write catalog snapshots.

At most one non-`SUPERSEDED` record may own an output location. Historical
records retain their exact dependencies after supersession. Consequently,
referenced tables, models, and prompts cannot be dropped while retained
generated-value metadata depends on them. A later retention RFC may define
safe archival and deletion.

### Source and execution identity

A record MUST contain one to 1,024 source entries, canonically ordered and
unique by `(table_id, row_id, column_id)`. Each entry binds a nonzero source
version and SHA-256 source hash. A record also binds an exact immutable model
object, an optional exact prompt object, and a SHA-256 hash of canonical
inference parameters.

Completed output binds a nonzero UTC Unix timestamp in microseconds, output
hash, and final validation outcome. Hash and timestamp MUST be present or
absent together. Catalog state records identity evidence; RFC-0013 will define
the transaction that atomically writes payload and obligation/result state.

### State machine

The durable states are `PENDING`, `RUNNING`, `CURRENT`, `STALE_SOURCE`,
`STALE_MODEL`, `STALE_PROMPT`, `FAILED_RETRYABLE`, `FAILED`, `QUARANTINED`, and
`SUPERSEDED`.

| Operation | Legal source | Destination |
|---|---|---|
| Begin | `PENDING`, `FAILED_RETRYABLE` | `RUNNING` |
| Complete, valid/no validator | `RUNNING` | `CURRENT` |
| Complete, invalid | `RUNNING` | `QUARANTINED` |
| Fail, retryable | `RUNNING` | `FAILED_RETRYABLE` |
| Fail, permanent | `RUNNING` | `FAILED` |
| Source invalidation | materialized active state | `STALE_SOURCE` |
| Model invalidation | `CURRENT`, `STALE_PROMPT` | `STALE_MODEL` |
| Prompt invalidation | `CURRENT` | `STALE_PROMPT` |
| Obsolete nonmaterialized work | active nonmaterialized state | `SUPERSEDED` |
| Explicit replacement | any non-`SUPERSEDED` state | `SUPERSEDED` |

`CURRENT` requires materialized output and `VALID` or `NOT_REQUIRED` validation.
`QUARANTINED` requires materialized output and `INVALID` validation. Pending and
running work cannot claim output identity or final validation.

### Dependency graph and invalidation

An active generated output may be the source of another generated value. The
active graph MUST be acyclic. Invalidation begins at exactly matching direct
dependencies and propagates transitively through generated output locations.
The directly affected value records the most specific cause; downstream values
become `STALE_SOURCE`. Cause priority is source over model over prompt, so later
invalidation cannot hide a stronger stale reason.

## Invariants

1. Generated identities never collide with physical or other AI object IDs.
2. Every table, column, model, and prompt reference resolves exactly.
3. Active output locations and source locations are canonical and unambiguous.
4. The active dependency graph is acyclic.
5. `CURRENT` is always materialized and valid or explicitly unvalidated.
6. `QUARANTINED` output is materialized, invalid, and not normally serveable.
7. Invalidation reaches every active downstream generated value.
8. Application payload bytes are not duplicated in catalog metadata.

## Compatibility and migration

System catalog version 8 adds generated-value tag 4 to the version-7 AI-object
stream. Version-8 readers retain versions 2 through 7. Version 7 can encode
providers, models, and prompts but MUST refuse generated values. Unknown tags,
states, validation tags, flags, hashes, references, or malformed source entries
fail closed. This remains a pre-V1 additive format.

## Security and failure analysis

Hashes may reveal equality and therefore inherit the classification of their
source/output metadata. The future security-policy layer must authorize reading
generated metadata as strictly as reading its target value. No source or output
payload and no provider credential is stored in these records.

Every mutation publishes a complete validated copy-on-write catalog at a clean
transaction boundary. Failed validation or publication leaves the prior root
authoritative. M5C does not claim atomicity between an application row update
and generated metadata; RFC-0013 owns that transaction boundary.

## Alternatives considered

- Storing generated payload bytes in the catalog was rejected because catalog
  rewrites are inappropriate for large, high-cardinality application values.
- Inferring freshness from NULL/non-NULL output was rejected because it loses
  source, model, prompt, parameter, and validation identity.
- Allowing dependency cycles was rejected because invalidation and scheduling
  would have no deterministic terminal order.

## Verification

- Version-8 round trips complete generated metadata; version 7 refuses it.
- Malformed flags, hashes, references, source ordering, duplicate locations,
  materialization/state combinations, and dependency cycles fail closed.
- Runtime fixtures cover legal and illegal transitions, retry, completion,
  transitive invalidation, stale-cause priority, dependency-protected drops,
  superseded replacement, and exact reopen.

## Follow-up work

RFC-0013 defines atomic source-change obligations, durable job leasing,
idempotency, retries, and query consistency. RFC-0016 defines append-oriented
provenance and retention. Generated-column SQL syntax is deferred until those
transaction semantics are executable.
