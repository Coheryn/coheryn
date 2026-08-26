# RFC-0030: Existing-Table Index Build and SQL DDL

- Status: Implemented (pre-V1)
- Authors: Coheryn Contributors
- Created: 2026-08-26
- Architecture: sections 11, 18, 19, 49, and 57
- Builds on: RFC-0004, RFC-0005, RFC-0006, RFC-0028, RFC-0029

## Summary

Coheryn supports `CREATE [UNIQUE] INDEX [IF NOT EXISTS] name ON table
(column)` and `DROP INDEX [IF EXISTS] name`. Existing-table construction uses
an unpublished B+Tree build transaction under a process-local DDL/DML barrier,
then publishes its descriptor only at a clean transaction boundary. A failed
or crashed build is unreachable and reclaimable; a published descriptor always
names a complete, durable, runtime-open index.

## Runtime barrier

Catalog DDL, SQL insert/update/delete execution, raw table-handle acquisition,
and index build share one runtime serialization capability. Index creation
first proves there are no active transactions, then releases that clean probe
while retaining the serialization capability. Existing raw table handles make
the operation fail. This establishes a stable table image and prevents new raw
handles or SQL mutations from bypassing the unpublished index.

A transaction may begin after the initial clean probe, but its modifying
statement blocks behind the barrier. If it remains active when publication is
attempted, the final clean-boundary acquisition fails and the unpublished tree
is not added to the catalog.

## Build and publication order

1. Resolve and validate the table, one key column, index name, and object ID.
2. Create an unpublished empty B+Tree.
3. Begin an internal snapshot transaction while the runtime barrier is held.
4. Scan the authoritative table image in stable row-ID order, encode every key,
   validate non-NULL uniqueness when requested, and insert `(key, RowId)`.
5. Commit and flush the build transaction and index pages.
6. Acquire a clean transaction boundary.
7. Publish the index descriptor and complete reachable-page ownership set in a
   new system-catalog generation.
8. Install the live runtime handle.

Any failure before step 7 leaves no catalog-visible access path. Build pages
are safe orphans reclaimed by later clean maintenance. Any error during the
internal transaction is followed by abort. Catalog publication retains the
existing copy-on-write/root-switch durability contract.

## Uniqueness

Unique build validation uses the RFC-0029 canonical encoded key. NULL and NaN
are stored but exempt from SQL equality uniqueness. A repeated equality-
matchable key fails the build before catalog publication. Subsequent mutations
use RFC-0029 transactional uniqueness enforcement.

## Drop

`DROP INDEX` requires a clean boundary and removes the descriptor, ownership
record, and runtime handle in one catalog publication. Its formerly owned pages
remain unavailable for reuse until clean maintenance proves them unowned.
Dropping a table continues to remove all dependent indexes atomically.

`IF NOT EXISTS` and `IF EXISTS` suppress only the named absence/duplicate
condition. They do not suppress malformed definitions, active work, storage
failures, uniqueness violations, or corruption.

## Current boundary

The grammar accepts exactly one ordinary table column. Multi-column,
expression, partial, covering, concurrent/online, and resumable builds remain
deferred. Schema-qualified names and `ALTER INDEX` are not accepted.

## Verification

Tests cover parser/binder/plan identity, empty and populated builds, unique
duplicate/NULL behavior, transactional maintenance after publication,
`IF EXISTS`/`IF NOT EXISTS`, live-handle and active-transaction rejection,
drop/reopen, stale prepared-plan behavior, and the full workspace quality gates.

## Alternatives rejected

- Publishing an empty descriptor before population: readers could observe
  false negatives and uniqueness enforcement could miss existing rows.
- Building without excluding DML/raw handles: the scan and index could diverge
  before publication.
- Holding a clean-maintenance guard while using a build transaction: the guard
  deliberately prevents transaction start and would violate its own protocol.
- Treating build failure as a partially usable index: catalog visibility is
  binary; incomplete derived state is never an access path.
