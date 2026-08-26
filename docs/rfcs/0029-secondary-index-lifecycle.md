# RFC-0029: Secondary-Index Encoding and Runtime Lifecycle

- Status: Implemented (pre-V1)
- Authors: Coheryn Contributors
- Created: 2026-08-26
- Architecture: sections 11, 18, 19, 49, and 57
- Builds on: RFC-0004, RFC-0006, RFC-0010, RFC-0028

## Summary

Coheryn's first catalog-backed secondary indexes are single-column B+Tree+
objects. They use a versioned, type-directed key encoding and big-endian logical
row IDs as leaf values. The runtime opens every catalog index, maintains it in
the same transaction as its table mutation, and exposes snapshot-visible point
lookup only after catalog identity and key shape are revalidated.

## Persistent encoding

Every key starts with encoding version `1`, followed by a NULL/value marker.
NULL is marker `0`. Non-NULL is marker `1` followed by the column's canonical
payload:

- Boolean: one byte, `0` or `1`.
- `INT64`: big-endian bits with the sign bit flipped.
- `UINT64`: unsigned big-endian bytes.
- `FLOAT64`: IEEE bits transformed into total-order bytes; both signed zeros
  canonicalize to positive zero. NaN payloads are canonicalized for storage but
  are never equality lookup keys.
- Text and blob: a big-endian 32-bit length followed by authored bytes.

The index descriptor supplies the logical type, so no redundant type tag is
stored. Leaf values are exactly one nonzero `RowId` encoded as unsigned
big-endian 64-bit bytes. Generated keys are canonical by construction. The
current point-lookup path does not decode stored keys; it rejects malformed
leaf row references and revalidates the resolved heap value. A future
range/index-scan decoder MUST reject unknown versions, invalid markers or
lengths, noncanonical payloads, and trailing bytes before planner enablement.

## Lifecycle and transaction semantics

The initial RFC-0029 runtime slice created single-column indexes only for
physically pristine tables. RFC-0030 now extends publication to populated
tables through an unpublished build transaction and a runtime DDL/DML barrier.
Index and catalog pages are flushed before catalog-root publication. Reopen
MUST deeply validate every catalog index root before the runtime becomes
available.

Insert adds `(key, RowId)`. Update deletes the old pair and inserts the new
pair. Delete removes the old pair. These mutations use the caller's transaction
and therefore share commit, abort, WAL, recovery, and snapshot visibility with
the heap mutation. Any failure makes the SQL statement fail; callers MUST abort
a failed transaction under the existing transaction contract.

The raw `RuntimeTable` capability is unavailable once a table has an index,
and index creation fails while any external raw table handle is live. This
prevents callers from bypassing maintenance; indexed DML goes through the
runtime's governed transactional execution context.

A unique index rejects an existing visible non-NULL key before insertion.
NULL-containing keys are exempt, allowing multiple SQL NULLs. Per-root writer
ownership serializes competing index mutations, so concurrent uniqueness
checks cannot both publish conflicting root histories.

Point lookup encodes a non-NULL typed value, reads visible row IDs from the
B+Tree at the caller's explicit snapshot, resolves each row through the owning
table's row directory at that same snapshot, and validates the decoded row key
before returning it. NULL and NaN equality lookup returns no rows. Results use
the B+Tree's stable duplicate order, which is row-ID order for equal keys.

## Ownership and maintenance

Catalog ownership for an index MUST include its stable root and every currently
reachable descendant/overflow page. Clean catalog maintenance refreshes this
page set from the live tree before reclamation; stale index ownership MUST NOT
permit reachable copy-on-write pages to be reclaimed.

Dropping an indexed table removes dependent descriptors, ownership records, and
runtime handles atomically with catalog publication. RFC-0030 supplies
standalone drop and existing-table build. Multi-column keys, covering values,
partial indexes, expression indexes, and online rebuild remain deferred.

## Planner boundary

Single-column index joins are enabled under RFC-0010 only when the physical
planner matches a bound stable table/column identity to an opened descriptor
and lookup work wins against hash/nested-loop alternatives. Catalog metadata
without a live validated runtime handle is insufficient evidence. General
index scans remain deferred.

## Verification

Required tests cover scalar codec boundaries, malformed row references, unique NULL behavior,
insert/update/delete maintenance, abort visibility, old snapshots, reopen,
catalog ownership refresh, and lookup/heap revalidation. Crash tests reuse the
RFC-0004 root-publication and RFC-0006 recovery boundaries.

## Alternatives rejected

- Publishing an empty index for a nonempty table: rejected because it can
  silently omit valid rows.
- Maintaining indexes after commit: rejected because heap/index visibility can
  diverge across crashes and snapshots.
- Planner selection from descriptors alone: rejected because an unopened,
  corrupt, stale, or unmaintained tree is not an executable access path.
