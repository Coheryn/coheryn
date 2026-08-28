# Vector storage format v0.1

This specification records the M4A–M4E implementation of RFC-0008. Vector
payloads are authoritative catalog-owned data; heap tuples contain only compact
generation-qualified references.

## Canonical vector record

Each record begins with a 128-byte header and ends at a 64-byte boundary. The
complete record is CRC32C protected with bytes 16–19 zeroed during calculation.
All integer and floating component bytes are little-endian.

| Offset | Size | Field |
|---:|---:|---|
| 0 | 4 | `COVR` magic |
| 4 | 2 | record version (`1`) |
| 6 | 2 | header size (`128`) |
| 8 | 4 | padded total length |
| 12 | 4 | component payload length |
| 16 | 4 | CRC32C |
| 20 | 4 | reserved zero |
| 24 | 8 | segment object ID |
| 32 | 8 | stable vector ID |
| 40 | 8 | record generation |
| 48 | 4 | dimensions |
| 52 | 1 | element tag (`F32=1`, `F16=2`, `I8=3`) |
| 53 | 1 | metric tag |
| 54 | 1 | normalization tag |
| 55 | 1 | reserved zero |
| 56 | 32 | semantic-space identity |
| 88 | 32 | source hash |
| 120 | 8 | reserved zero |
| 128 | variable | canonical contiguous component bytes, then zero padding |

Dimensions are nonzero and at most 1,048,576. Component bytes are capped at
16 MiB. Float components must be finite; signed zero is retained. The exact
payload length is checked from the declared element width and dimensions.

## Multi-record segment container

New roots use a 64-byte `COVM` container followed by canonical `COVR` records.
Bare single-record `COVR` chains from M4B remain accepted.

| Offset | Size | Field |
|---:|---:|---|
| 0 | 4 | `COVM` magic |
| 4 | 2 | container version (`1`) |
| 6 | 2 | header size (`64`) |
| 8 | 4 | complete container length |
| 12 | 4 | record count |
| 16 | 4 | CRC32C with this field zeroed |
| 20 | 4 | reserved zero |
| 24 | 8 | stable segment object ID |
| 32 | 32 | reserved zero |
| 64 | variable | canonical records in strict reference order |

All records share the segment ID and complete `VectorType`. The format accepts
at most 65,536 records and 256 MiB per container. Because the container header
and every canonical record are multiples of 64 bytes, every record payload
retains its 64-byte alignment inside the page chain.

## Physical segment pages

Vector records use physical page type `VectorSegment` (`8`). Every page starts
with the common 48-byte Coheryn page header followed by an 80-byte `COVS`
envelope. Segment bytes therefore begin at physical offset 128. For every
supported page size, chunk capacity is a multiple of 64 bytes, so container,
record, and continuation offsets preserve record alignment.

The envelope stores version/first/last flags, segment ID, logical segment byte
offset, next page ID, and chunk length. Remaining bytes are zero. Readers reject
cycles, wrong page types, unknown flags, gaps/overlaps, changing segment IDs,
invalid last links, oversized chains, or a record whose internal segment ID
disagrees with the chain.

Publishing allocates the complete immutable chain, writes checksummed pages,
flushes them, and synchronizes the database before returning a reference.
Failure can leave only unreachable pages; it never returns a reference to an
incomplete chain.

## Catalog version 4

Catalog version 4 retains version-2 and version-3 decoding. New column records
are 64 bytes and encode vector dimensions, representation, metric,
normalization, and semantic-space identity when logical tag `7` is present.
Scalar metadata fields remain zero.

Each authoritative record chain also has a `VectorSegmentDescriptor` and an
`OwnedObject` of kind `VectorSegment`. The descriptor binds object ID, root,
and complete vector type; ownership names every reachable chain page. Governed
maintenance preserves these pages, and deep integrity checking reopens the
record and compares its reference, type, root, and page set with the catalog.

Versions 2 and 3 cannot encode vector columns or segment descriptors. They
remain readable and are upgraded only through a later catalog publication.

## Transaction ordering

The runtime creates or appends vector data at a clean catalog boundary:

1. select a compatible segment or reserve a never-reused segment object ID;
2. encode existing records plus the new record into a complete immutable root;
3. synchronize every replacement page;
4. publish replacement segment ownership and type metadata through the catalog
   root;
5. return the generation-qualified reference;
6. allow an ordinary MVCC transaction to store that reference in a row.

An aborted row transaction leaves the catalog-owned record valid and reusable;
it never exposes partial bytes. Committed references survive checkpoint,
maintenance, reopen, and integrity validation.

Replacement preserves the stable vector ID and increments its generation only
when the caller names the latest generation. Records are sorted canonically
before the new root is written. An interrupted build leaves unreachable pages;
an interrupted catalog publication leaves the complete prior segment root
authoritative.

Snapshot-safe compaction holds the clean transaction-start guard while visiting
all physical heap tuple versions. It retains every discovered vector reference
plus the latest generation for each vector ID. Deleted, aborted, and historical
tuple versions intentionally delay vector reclamation until MVCC vacuum removes
their physical slots. All compacted roots are synchronized before one catalog
publication changes ownership; old pages then become ordinary globally
reclaimable orphans.

## Exact search execution

Search values cross the public kernel boundary as typed views that have already
validated representation, dimensions, and required normalization. Query and
candidate `VectorType` values must be exactly equal; this comparison includes
metric and semantic-space identity. Incompatible values fail closed.

Components are widened to F64 and accumulated in component order. F16 uses its
exact IEEE binary16 value and I8 conversion is exact. The metric result is:

- cosine: `1 - clamp(dot / (sqrt(left_squared) * sqrt(right_squared)), -1, 1)`;
- negative dot product: `-dot`;
- squared Euclidean: the sum of squared component differences, without a square
  root.

Cosine rejects a zero norm. An exact negative-zero result becomes positive
zero. Required-unit validation compares squared norm with one using absolute
tolerances `1e-5` for F32, `5e-3` for F16, and zero for I8.

Top-K selection holds at most `k` results and therefore uses `O(k)` result
memory. Output is ascending by F64 total-order distance, then by
`(segment_id, vector_id, generation)`. This scalar contract is the reference
oracle for every optimized kernel.

The runtime's authoritative flat scan selects catalog descriptors by exact
`VectorType`, opens each record root directly, revalidates its complete chain
and record checksum, scores it, and discards its payload before opening the next
root. The scan report exposes records/pages examined and the selected kernel.
Only one bounded record plus `O(k)` result references are retained.

F32 inputs of at least 32 components select NEON on little-endian `aarch64` and
SSE2 on little-endian `x86_64`. SIMD converts lanes to F64 and extracts products
in ordinal order before summation, producing the scalar oracle's exact bits.
All other types, sizes, and architectures use scalar execution. Architecture
intrinsics and their safety contracts are isolated in the dependency-free
`coheryn-vector-simd` crate; Coheryn's main crates continue to forbid unsafe
code.

The non-gating release microbenchmark is reproducible with:

```bash
cargo run --release -p coheryn-vector-simd --example measure_exact_kernel
```

On the M4D arm64 development host, the warmed exact-dot ratio (dispatched time
divided by scalar time) was 0.63 at 32 dimensions, 0.95 at 64, 0.98 at 128 and
768, and approximately 1.00 at 4,096. The 32-component cutoff avoids dispatch
for short inputs; correctness tests, rather than timing, govern fallback and
kernel conformance.
