# RFC-0008: Authoritative Vector Storage

- Status: Accepted; segment lifecycle and exact flat search implemented (pre-V1)
- Authors: Coheryn Contributors
- Created: 2026-08-27
- Architecture: sections 10, 12, 55, 65.2, and 67
- Normative implementation today: [`coheryn-vector`](../../crates/coheryn-vector/src/lib.rs)
- Supersedes: none

## Summary

Coheryn stores dense vectors as typed, checksummed records in dedicated
aligned segments. Heap rows and ordinary B+Tree+ entries retain only compact,
generation-qualified vector references. A vector type fixes its element
representation, dimension, distance metric, normalization policy, and semantic
space identity, preventing values from incompatible embedding spaces from
being compared or indexed together silently.

## Motivation

A 768-dimensional F32 embedding is 3,072 payload bytes. Repeating that payload
inside heap tuples or B+Tree+ leaves would reduce fan-out, amplify row-version
writes, and impede contiguous SIMD scans. Treating it as an untyped blob would
also lose dimension validation, distance semantics, model-space compatibility,
and safe index rebuilds. Vector truth therefore needs its own durable format
before exact or approximate search is implemented.

## Decision

### Logical vector type

Every vector column and physical segment MUST bind the following immutable
metadata:

- element representation: `F32`, IEEE binary16 `F16`, or signed `I8`;
- a nonzero dimension no greater than 1,048,576;
- distance metric: cosine distance, negative dot product, or squared Euclidean
  distance;
- normalization policy: unrestricted or required unit length;
- a 256-bit semantic-space identity.

The semantic-space identity is derived by a higher catalog layer from the
model identity, model version, artifact hash, preprocessing/normalization
contract, and any other input that changes vector meaning. Equal dimensions
alone never establish compatibility. A zero identity is reserved and rejected.

F32 and F16 values use canonical little-endian IEEE bit patterns. I8 values use
one two's-complement byte per component. Non-finite F32/F16 components are
rejected at ingestion and decoding. Signed zero remains representable. Payload
length is exactly `dimensions * element_width`, using checked arithmetic, and
is capped at 16 MiB per vector in format 0.1.

`RequiredUnit` declares that ingestion and maintenance MUST validate a finite,
nonzero unit vector using the element representation's documented tolerance.
The foundation codec preserves this policy; the exact-search ingestion layer
performs the norm validation before publication.

### Authoritative records and references

An immutable vector record contains:

- segment, vector, and generation identities;
- the complete logical vector metadata;
- a 256-bit source hash;
- canonical contiguous component bytes;
- zero padding to a 64-byte record boundary;
- CRC32C over the complete record with its checksum field zeroed.

The format-0.1 header is 128 bytes. All integers are little-endian, reserved
bytes and padding MUST be zero, and decoders MUST reject unknown versions,
tags, flags, malformed lengths, non-finite payloads, and checksum failures.
The first payload byte is therefore 64-byte aligned relative to the record
start. Segment writers MUST place every record at a 64-byte-aligned offset.

New M4E publications wrap one or more canonical records in a checksummed
immutable `COVM` segment container. Its 64-byte header fixes total bytes, record
count, segment identity, and CRC32C; records follow contiguously in strict
reference order. Every record in a container MUST share the container segment
identity and complete `VectorType`. Format 0.1 caps a container at 256 MiB and
65,536 retained generations. Legacy page chains containing one bare `COVR`
record remain readable without migration.

A heap tuple stores only `(segment_id, vector_id, generation)`, each an unsigned
64-bit integer. All three fields are nonzero. Generation qualification prevents
a stale row or index entry from resolving to a replacement vector accidentally.
The vector subsystem MUST resolve the reference and revalidate the record's
type and semantic-space metadata before returning a value.

Vector IDs are stable logical identities. Record replacement appends a new
generation; it never overwrites bytes that may remain visible to an older MVCC
snapshot. Segment ownership and publication use the existing catalog, WAL,
checkpoint, and reclamation boundaries. Orphan records may be reclaimed only
after no visible row or retained index generation can reference them.

Appending a logical vector or replacement generation constructs and
synchronizes a complete new container root, then atomically replaces the
catalog descriptor and ownership root. The prior root remains authoritative if
publication fails. A replacement is accepted only against the latest published
generation, preventing divergent generation branches and identity reuse.

Governed compaction runs only at a clean transaction-start boundary and scans
every retained physical heap tuple version without visibility filtering. It
MUST retain every referenced generation and the latest generation of every
logical vector. Only unreferenced non-latest generations may be omitted from a
new root. This deliberately over-retains aborted and deleted tuple references
until ordinary MVCC vacuum removes their physical versions.

### Search and derived indexes

Authoritative exact flat search scans vector records, not HNSW nodes. Exact
search accepts values only through a validated typed view. Query and candidate
types MUST be exactly equal, including element representation, dimensions,
metric, normalization policy, and semantic-space identity. A mismatch fails;
there is no implicit coercion between spaces or representations.

The scalar reference kernels widen every F32, F16, and I8 component to F64 and
accumulate in increasing component ordinal. They define the portable exact
oracle as follows:

- cosine distance is `1 - clamp(dot / (sqrt(left_squared) *
  sqrt(right_squared)), -1, 1)` and rejects either zero norm;
- negative dot product is `-sum(left[i] * right[i])`;
- squared Euclidean distance is `sum((left[i] - right[i])^2)` without a final
  square root.

An exact negative-zero result is canonicalized to positive zero. `RequiredUnit`
validates squared norm within absolute tolerance `1e-5` for F32, `5e-3` for
F16, and exactly for I8. Top-K selection uses bounded `O(k)` result memory and
orders lower distances first. Equal distances break ties lexicographically by
`(segment_id, vector_id, generation)`, making the selected result independent
of candidate input order.

The authoritative flat scanner receives catalog-selected record roots, decodes
and validates one complete chain at a time, and retains only the query, one
bounded record, and `O(k)` scored references. Catalog selection requires exact
`VectorType` equality before physical reads, while every decoded candidate is
rechecked at the typed distance boundary.

On little-endian `aarch64` and `x86_64`, F32 vectors with at least 32 components
dispatch to isolated NEON or SSE2 kernels. SIMD lanes widen to F64 before
multiplication and are extracted in component order before accumulation, so
results match the scalar oracle bit for bit. F16, I8, short vectors, unsupported
architectures, and malformed low-level inputs use or require the scalar path.
Unsafe intrinsics are confined to the dependency-free `coheryn-vector-simd`
leaf crate; the storage and search-policy crate retains the workspace's
unsafe-code prohibition.

HNSW and future IVF/PQ structures are derived acceleration indexes. They carry
the semantic-space identity, source segment generation, and applied commit
sequence. Missing, stale, or corrupt acceleration state falls back to an exact
authoritative path or fails explicitly; it never changes committed vector
truth.

## Invariants

1. A row reference resolves to exactly one type-compatible vector generation
   or fails closed.
2. Incompatible semantic spaces are never searched or indexed together
   implicitly.
3. Component count and payload byte length agree under checked arithmetic.
4. Every accepted persistent vector record has a valid checksum, finite float
   components, zero reserved bytes, and zero alignment padding.
5. ANN state is rebuildable and never becomes the only copy of vector truth.
6. Updating a vector preserves versions required by active snapshots.

## Compatibility and migration

The record version and element/metric/normalization tags are persistent
contracts. Unknown values fail decoding. New optional metadata requires a new
record version or a separately versioned extension; tag reassignment is
forbidden. Old catalogs remain readable because vector catalog metadata and
segment ownership arrive through a new catalog version rather than changing
the meaning of existing scalar tags.

Pre-V1 may revise format 0.1 only through an RFC amendment and explicit
migration. Changing semantic-space derivation, float acceptance, distance
meaning, normalization tolerance, or record identity requires rebuilding
affected vector segments and every derived index.

## Security and failure analysis

All dimension and length multiplication is checked before allocation. Decoders
validate the fixed header and declared total length before slicing payloads.
Checksums are verified before component interpretation. Malformed values never
panic, allocate beyond the declared limits, or reach SIMD kernels. Segment IDs,
vector IDs, generations, and space identities reserve zero so zero-filled or
partially initialized references fail closed.

Record publication must obey WAL-before-data and catalog-root durability.
Interrupted appends remain unreachable; interrupted reference publication
leaves the prior row version authoritative. Integrity checking traces heap
references to records and reports unreferenced generations separately from
corruption.

## Alternatives considered

- **Inline vectors in heap rows:** rejected because MVCC updates and scans would
  copy large payloads and produce poor alignment.
- **Vectors in B+Tree+ leaves:** rejected because large keys destroy fan-out and
  are unsuitable for distance search.
- **Opaque blobs plus application metadata:** rejected because the engine could
  not enforce dimensions, spaces, metrics, or index compatibility.
- **HNSW as authoritative storage:** rejected because approximate indexes must
  remain independently rebuildable.
- **Host-native float arrays:** rejected because layout, endianness, alignment,
  and validation would not be portable.

## Verification

- Golden records cover every element, metric, and normalization tag.
- Round trips cover boundary dimensions, signed zero, F16 bits, I8 extremes,
  references, padding, and source/space hashes.
- Mutation tests cover every header field, checksum, length, reserved byte,
  padding byte, non-finite encoding, and unknown tag.
- Property tests compare checked encoded lengths with produced records and
  assert decode never panics for arbitrary bytes.
- Later segment tests inject crashes before and after WAL, record, reference,
  catalog, checkpoint, and reclamation publication boundaries.
- Exact distance kernels use scalar reference oracles and cross-platform
  conformance vectors before SIMD dispatch is enabled.

## Implemented M4A–M4E boundary

M4A implements canonical vector records and heap references. M4B implements
dedicated aligned page chains, catalog version 4 vector-column and segment
metadata, first-class ownership, durable runtime publication/resolution,
maintenance survival, and deep integrity validation. The normative byte layout
is recorded in
[`vector-storage-v0.1.md`](../architecture/vector-storage-v0.1.md).
M4C implements typed exact scalar distance kernels, normalization enforcement,
semantic-space rejection, and deterministic bounded top-K selection. SIMD
dispatch MUST remain conformant with these scalar oracles. M4D implements the
catalog-selected authoritative flat scan, streaming top-K state, observable
kernel selection, and measured NEON/SSE2 F32 dispatch with scalar fallback.
M4E adds backward-readable checksummed multi-record containers, type-local
packing, stable vector IDs, immutable generation replacement, and conservative
snapshot-safe compaction through synchronized catalog root replacement.

## Follow-up work

RFC-0009 now governs the next HNSW derived-index milestone because exact
fallback and authoritative segment lifecycle are complete. RFC-0011, RFC-0021,
and RFC-0022 govern candidate sets, text search, and hybrid planning
respectively.
