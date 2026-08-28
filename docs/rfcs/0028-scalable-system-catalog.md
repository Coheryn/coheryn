# RFC-0028: Scalable System Catalog and Table Lifecycle

- Status: Implemented (pre-V1)
- Target milestone: M3A
- Supersedes: the single-page size restriction in RFC-0026
- Compatibility: legacy ownership catalog version 1 remains readable

## Summary

Coheryn will store relational metadata and physical ownership in immutable,
checksummed catalog snapshots. A snapshot is a bounded linked chain of catalog
pages whose first page is selected by the redundant database superblock. It
contains stable table, column, index, type, and ownership descriptors.

`TransactionalRuntime` becomes the owner of table creation, lookup, opening,
drop, and maintenance discovery. Callers no longer assemble physical ownership
vectors for routine maintenance.

## Motivation

The M2 ownership catalog deliberately used one page while reclamation and clean
checkpoint ordering were established. That format cannot represent a useful
relational schema or a large database. It also requires callers to know storage
page graphs, which leaks an engine invariant through the public runtime API.

M3 needs a catalog that:

1. grows beyond a physical page without in-place updates;
2. gives tables and columns stable identities independent of names;
3. carries enough logical type information for binding and tuple validation;
4. keeps ownership publication and metadata publication in one root switch;
5. can reconstruct a table after recovery from its stable row-directory root;
6. makes dropped objects unreachable before any physical page is reused.

## Persistent envelope

New snapshots use catalog-chain envelope version 1. Every chain page has:

| Field | Width | Meaning |
|---|---:|---|
| magic | 4 | `COCC` |
| version | 2 | envelope version 1 |
| flags | 2 | bit 0 first, bit 1 last; all other bits rejected |
| next page | 8 | next catalog page, or zero on the last page |
| total length | 8 | logical snapshot byte length on the first page, zero otherwise |
| chunk length | 4 | bytes following the envelope header |
| reserved | 4 | zero |

The chain is rejected on a cycle, duplicate page, wrong page type, invalid
flag transition, length mismatch, unknown mandatory flag, nonzero reserved
field, or a page count exceeding the length-derived bound. The complete logical
snapshot is validated before any descriptor is exposed.

Publication allocates fresh catalog pages, writes the complete chain, flushes
and synchronizes those pages, and only then rotates the superblock catalog root.
An interrupted publication therefore leaves either the prior complete snapshot
authoritative or the new complete snapshot authoritative. Unpublished chain
pages are ordinary unreachable pages and can be reclaimed after a clean horizon.

Legacy `COHC` ownership version 1 pages remain readable. The next successful
metadata publication upgrades them to the chained system-catalog format.

## Logical snapshot

System-catalog logical format version 2 contains:

- a monotonically increasing catalog generation;
- the next never-issued object identity;
- ordered ownership descriptors from RFC-0026;
- ordered table descriptors;
- ordered index descriptors.

Counts and byte lengths are fixed-width little-endian integers. Variable text
is length-prefixed UTF-8. Readers reject duplicate IDs, duplicate names,
dangling references, type-tag mismatches, invalid ordinal positions, unknown
flags, trailing bytes, and arithmetic overflow.

### Identifiers

Object, column, and index IDs are nonzero unsigned 64-bit values and are never
reused within a database. Column ordinals are zero-based unsigned 32-bit values
and contiguous within a table. Schema versions start at one and increase on
every schema change.

Catalog names are 1 through 255 UTF-8 bytes, contain no NUL or control code
points, and are stored exactly as authored. A separate ASCII-lowercase lookup
key provides deterministic unquoted SQL lookup. Two live names whose lookup
keys collide are rejected. Quoted-name semantics remain the binder's concern.

### Logical types

The initial catalog type tags are `BOOLEAN`, `INT64`, `UINT64`, `FLOAT64`,
`TEXT`, and `BLOB`. A column descriptor records column ID, ordinal, authored
name, type tag, nullability, and default-expression bytes. Defaults are opaque
until RFC-0010 defines the expression encoding; M3A permits only no default.
Unknown type tags fail closed.

### Tables and indexes

A table descriptor records object ID, schema version, name, columns, and its
row-directory root. Its ownership descriptor has kind `Table` and the same
root. A table must have at least one uniquely named column.

An index descriptor records object ID, owning table ID, name, uniqueness,
ordered column IDs, and its stable B+Tree root. Its ownership descriptor has
kind `Index` and the same root. M3A persists and validates index descriptors;
SQL index DDL and maintenance arrive in later M3 work packages.

## Runtime lifecycle

### Open

Runtime open performs WAL recovery first, loads the superblock-selected catalog,
validates the full snapshot, and reconstructs every table from its stable
row-directory root. Heap pages are discovered from all physical directory
versions, including versions not visible to the opening transaction. This is
conservative: a page referenced by any retained version remains owned.

### Create table

Create table requires the clean-maintenance exclusion guard, validates the
schema and name, allocates a never-used object ID, creates the row directory and
initial heap storage, flushes their bootstrap pages, and publishes a new catalog
snapshot. Failure before the root switch leaves no visible table; allocated
pages remain safely reclaimable orphans. Success means reopen can discover the
table without caller state.

### Drop table

Drop table also requires the clean-maintenance exclusion guard. It publishes a
snapshot without the table and dependent indexes, then removes live runtime
handles. Physical pages are not synchronously reused. A later clean checkpoint
and bounded ownership sweep reclaims them once transaction and pin safety allow.

The initial API rejects create/drop while transactions are active. Transactional
DDL and schema-version leases are deferred rather than approximated.

### Maintenance

The runtime refreshes ownership from all live table and index objects while it
holds the maintenance guard. The catalog metadata and refreshed ownership sets
are encoded into one immutable snapshot and passed through the M2 maintenance
ordering:

1. exclude new transactions and wait for active transactions to finish;
2. flush WAL-protected data pages;
3. publish the new catalog snapshot;
4. checkpoint transaction outcomes and superblock state;
5. recycle the safe WAL prefix;
6. reclaim only pages absent from the published snapshot.

The caller-facing maintenance method takes policy options only. A low-level
ownership-vector entry point may remain temporarily for compatibility but is
deprecated and is not used by the relational runtime.

## Concurrency and failure semantics

Catalog reads use an immutable in-memory snapshot. Catalog mutation is
serialized by the runtime maintenance guard. A table handle is valid only while
its runtime registration remains live; drop fails if external table handles are
outstanding in M3A.

Catalog generation and next-object-ID advancement occur in the same root switch.
An object ID allocated by a failed, unpublished operation may be skipped but
must never identify two published objects.

## Validation and tests

M3A exit tests cover:

- snapshots spanning at least three catalog pages;
- reopen and legacy version-1 upgrade;
- corruption of every envelope field, cycles, truncation, and wrong page types;
- duplicate names/IDs and dangling table/index/column references;
- create, reopen, mutate, checkpoint, reopen, and drop/reclaim lifecycle;
- failure before and after every catalog-page write, sync, and root rotation;
- maintenance ownership refresh without caller-provided page vectors;
- concurrent transaction rejection for create/drop/maintenance.

## Deferred work

Catalog version 7, governed by RFC-0014 and RFC-0015, appends page-free
provider/model/prompt identity descriptors while preserving version-2-through-
version-6 decoding. AI identities share the never-reused object watermark but
do not appear in physical ownership descriptors until a future object owns
pages.

Catalog version 8, governed by RFC-0012, adds generated-value control metadata
as AI-object tag 4. Version 7 remains readable and writable for provider, model,
and prompt objects but refuses generated-value records. Generated metadata owns
no payload pages; application output remains in ordinary authoritative storage.

Catalog version 9, governed by RFC-0013, adds the singleton inference-job queue
as AI-object tag 5. The page-free queue identity names a distinct physical
ownership object whose pages are the reachable union of one transactional heap
and its idempotency B+Tree+. Version 8 remains readable but refuses queue
metadata.

RFC-0010 defines SQL syntax, binding, logical plans, expression/default
serialization, and DDL statements. Transactional schema changes, online index
builds and migration execution are later M3 packages. M3H's RFC-0027
administration amendment adds schema-bound optimizer statistics as catalog
format version 3 while retaining version-2 decoding.
