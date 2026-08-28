# AI-generated value metadata format v0.1

This specification records the M5C implementation of RFC-0012. It extends the
system catalog to version 8 without adding an owned payload page format.

## Logical record

`GeneratedValueDescriptor` is AI-object tag 4. It binds a never-reused identity,
one output `(table, row, column)`, one to 1,024 canonical source bindings, exact
model and optional prompt IDs, a parameter hash, lifecycle and validation state,
and optional materialization evidence. All content identities are SHA-256.

Application output remains authoritative in its ordinary table/vector storage.
The catalog stores only `value_hash` and generation time. One active record may
target an output location; superseded records remain as dependency-preserving
history until a later retention contract exists.

## Binary encoding

The common 128-byte AI header is used as follows:

| Offset | Size | Field |
|---:|---:|---|
| 0 | 8 | generated-value `ObjectId` |
| 8 | 1 | AI tag `4` |
| 9 | 1 | lifecycle-state tag |
| 10 | 1 | validation-state tag |
| 11 | 1 | prompt-present and materialized flags |
| 12 | 4 | source count |
| 16 | 8 | output table ID |
| 24 | 8 | output row ID |
| 32 | 8 | output column ID |
| 40 | 8 | model ID |
| 48 | 8 | optional prompt ID or zero |
| 56 | 8 | optional generation timestamp or zero |
| 64 | 32 | optional output hash or zero |
| 96 | 32 | parameter hash |

Each source immediately following the header is 64 bytes: table ID, row ID,
column ID, source version, and 32-byte source hash. Source locations are
strictly increasing. Flags must agree with zero/nonzero optional fields.

Catalog version 7 retains tag 1–3 provider/model/prompt encoding and refuses tag
4 on write. Versions 2–7 remain readable by version 8.

## Validation and publication

Validation resolves output/source table and column identities, exact model and
prompt identities, state/materialization coherence, source bounds/order, active
output uniqueness, and an acyclic active generated dependency graph. Kahn
topological validation avoids recursive traversal of hostile catalogs.

Runtime registration begins in `PENDING`. Governed begin, complete, fail, and
supersede operations enforce RFC-0012 transitions through clean copy-on-write
publication. Direct source/model/prompt invalidation propagates transitively;
downstream generated outputs become `STALE_SOURCE`. Table/model/prompt removal
fails while any retained generated record references it.

## Current boundary

M5C does not make source updates and generated metadata atomic, lease work,
execute retries, expose generated-column SQL, or enforce `CURRENT_ONLY` and
`BOUNDED_STALE` reads. Those are RFC-0013 responsibilities.
