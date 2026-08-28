# RFC-0007: Core and AI-Native Type System

- Status: Accepted; foundation partially implemented (pre-V1)
- Authors: Coheryn Contributors
- Created: 2026-08-25
- Architecture: section 10
- Normative implementation today: [`coheryn-types`](../../crates/coheryn-types/src/lib.rs) and [Heap and Row Format 0.1](../architecture/heap-and-row-format-v0.1.md)
- Supersedes: none

## Summary

Coheryn exposes a conventional SQL-capable logical type system plus first-class AI-native types. Logical meaning is separated from physical row encoding so catalogs, vectors, provenance, and model objects can use specialized storage without disappearing behind opaque blobs.

## Motivation

SQL binding, comparison, indexes, expression evaluation, schema migration, language bindings, and AI-state governance require stable type identities and coercion rules. Treating model, prompt, vector, or provenance state as undifferentiated JSON would prevent the database from validating dependencies and choosing specialized execution/storage.

## Decision

- The conventional logical set MUST include `NULL`, `BOOLEAN`, signed integers (`INT8` through `INT64`), useful unsigned variants, `FLOAT32`, `FLOAT64`, `DECIMAL`, `TEXT`, `BLOB`, `DATE`, `TIME`, `TIMESTAMP`, `UUID`, and `JSON` for V1.
- AI-native logical types MUST include `VECTOR`, future-compatible `SPARSE_VECTOR`, `MODEL`, `PROMPT`, `AI_VALUE`, `MEMORY`, `PROVENANCE`, and `EVALUATION`.
- A logical type MAY use catalog-owned or specialized physical storage rather than one inline scalar tag. That representation MUST remain visible to binding, validation, planning, introspection, and migration.
- SQL `NULL` is represented independently of scalar payload bytes and follows three-valued SQL logic. It is not a special numeric/string value.
- Integer encodings are two's-complement signed or ordinary unsigned fixed width. Floating values persist IEEE-754 bits; query ordering/equality, including NaN and signed zero, MUST be specified before ordered indexing is enabled for those values.
- `TEXT` is valid UTF-8. `BLOB` is uninterpreted bytes. Collation is explicit metadata; bytewise ordering is the initial deterministic collation and locale collation requires its own compatibility/version policy.
- `DECIMAL` MUST have declared precision/scale and deterministic overflow/rounding policy. It MUST NOT silently use binary floating point.
- `TIMESTAMP` MUST distinguish instant semantics from local civil date/time semantics. Time-zone database version dependencies require explicit metadata.
- `UUID` has a canonical 16-byte logical representation and canonical textual formatting.
- `JSON` retains a validated logical document. Canonical comparison/index rules must be explicit; source-text preservation MAY be a separate option.
- `VECTOR` declares element type and dimension. Large vector elements use native aligned segments rather than B+Tree leaf payloads. RFC-0008 fixes their metadata, record, validation, and compact-reference contracts.
- Model, prompt, AI value, memory, provenance, and evaluation objects are governed catalog identities with typed references, not magic string/blob conventions.
- Type IDs and persistent row tags MUST never be silently reassigned. Unknown mandatory tags fail decoding.

## Current implementation boundary

The implemented foundation exposes `NULL`, Boolean, signed/unsigned 64-bit integer, `FLOAT64`, UTF-8 text, and blob logical values. Row format 0.1 assigns physical tags 1–7 to Boolean, `INT64`, `UINT64`, `FLOAT64`, text, blob, and overflow reference; null uses the tuple null bitmap. Remaining accepted V1 types will receive stable catalog/type IDs and physical codecs before relational or AI features rely on them.

## Invariants

1. Logical types have stable identities independent of host-language layout.
2. Persistent decoding never guesses an unknown type tag.
3. Nullability is schema/value metadata, not an overloaded scalar encoding.
4. Index key encoding preserves the type's declared total order or rejects indexing.
5. AI-native references preserve dependency identity and cannot degrade silently into opaque values.

## Compatibility and migration

Adding a type is backward compatible only when old readers reject or safely ignore it through feature negotiation. Changing a tag, coercion, collation, decimal policy, timestamp meaning, vector element layout, or comparison order requires an RFC amendment/supersession and migration or index rebuild.

## Security and failure analysis

Text/JSON validation, decimal precision, vector dimension/byte multiplication, nested document depth, collection sizes, and conversion arithmetic require explicit bounds. Casts that lose range or precision fail unless SQL semantics explicitly request a documented lossy conversion.

## Alternatives considered

- **Store every value as JSON:** rejected because it loses compact fixed-width execution, index ordering, and schema guarantees.
- **Expose only physical row tags:** rejected because specialized/catalog-backed AI types need first-class logical identity.
- **Host-language enum layout as persistence:** rejected because compiler/platform changes are not a file-format contract.
- **Implicit locale/time-zone behavior:** rejected because results would change across machines and dependency versions.

## Verification

Each implemented type requires codec round trips, malformed-input tests, boundary arithmetic, comparison/order laws, cast matrices, null behavior, index-order equivalence, and cross-language conformance vectors. Decimal, timestamp, JSON, and vector types additionally require differential or reference-oracle testing.

## Follow-up work

M3 completes conventional SQL types and coercion rules. RFC-0008 defines vector storage, while RFC-0012 through RFC-0017 define governed AI catalog objects and memory semantics.
