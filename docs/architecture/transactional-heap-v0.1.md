# Transactional Heap and Vacuum Contract v0.1

Status: implemented pre-V1 contract governed by [RFC-0025](../rfcs/0025-heap-mvcc-version-chains-and-vacuum.md).

## Scope

`coheryn-table` composes the buffer pool, slotted heap, transaction manager, WAL, and durable row directory into the transactional row-storage boundary. Logical `RowId` values remain stable while physical tuple versions may move between pages.

The catalog-facing identity of a table is its row-directory root plus its owned heap-page list. The table exposes a sorted reachability mark set combining every listed heap page with the validated row-directory node and overflow graph. Durable catalog persistence of that ownership list is the active M2E work package; callers must currently preserve both values when reopening a table.

## Mutation protocol

Insert creates one tuple and one row-directory location version in the same transaction. Update first acquires logical row ownership, marks the visible tuple version deleted, appends its replacement, and relocates the directory. Delete marks both the visible tuple and its directory entry deleted. The updating transaction observes its own changes; older snapshots continue resolving the preceding location.

Each heap mutation records a complete fixed-size payload before installing the new payload at the returned page LSN. Per-page transaction ownership makes the before/after image chain safe for loser undo. Newly allocated heap pages are initialized and synchronized before a tuple version makes them reachable.

A failed multi-page operation may already have emitted WAL. Its transaction must be aborted; visibility rules and crash recovery keep partial or loser versions inaccessible.

## Read validation

A point read resolves `RowId` through the directory at the caller's snapshot, pins the referenced heap page, validates its page type and slot bounds, verifies the slot's logical row identity, decodes the tuple, and independently checks tuple visibility. Any location/tuple mismatch fails closed.

## Incremental vacuum

Vacuum is an ordinary maintenance transaction with a nonzero heap-page budget. Calls advance a circular cursor over table-owned heap pages. A pass:

1. captures the oldest active snapshot reclamation horizon;
2. removes aborted creations and versions whose committed deletion is no newer than that horizon;
3. compacts changed slotted pages and WAL-logs their full before/after images;
4. refreshes free-space hints; and
5. compacts obsolete row-directory versions under the same transaction.

Empty heap pages stay owned by the table and are preferred for later inserts. Global recycling of unreachable B+Tree+ descendants, overflow chains, and table pages is deliberately deferred until durable catalog ownership makes reclamation unambiguous.

## Recovery and verification

Committed heap and directory changes are recoverable even if dirty pages were never flushed. If uncommitted pages were flushed after their WAL became durable, recovery repeats history and compensation-undoes the loser transaction. Repeating recovery is idempotent through page LSNs and compensation records.

Executable coverage includes same-page versions, cross-page relocation, old and current snapshots, first-updater-wins conflicts, deletion visibility, explicit abort cleanup, winner redo, loser undo, directory/tuple mismatch detection, bounded horizon-safe vacuum, and reclaimed page-capacity reuse.

## Compatibility boundary

The heap and tuple byte versions remain `1`. The semantic change from the legacy `HeapFile` is that a transactional heap permits repeated logical row IDs across physical slots. The legacy utility still rebuilds a single-version in-memory directory and therefore rejects duplicates when opened through that API.
