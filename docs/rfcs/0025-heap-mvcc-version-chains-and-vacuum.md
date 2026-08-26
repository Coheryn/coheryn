# RFC-0025: Heap MVCC Version Chains and Incremental Vacuum

- Status: Implemented (pre-V1)
- Authors: Coheryn Contributors
- Created: 2026-08-25
- Architecture: sections 9, 18, 19, 20, and 48
- Extends: [RFC-0003](0003-heap-storage-and-row-encoding.md), [RFC-0004](0004-btree-plus.md), [RFC-0005](0005-write-ahead-log-and-recovery.md), and [RFC-0006](0006-mvcc-and-isolation.md)
- Supersedes: RFC-0003's one-live-row-ID-per-page validation rule

## Summary

Transactional heap rows use append-version semantics. A stable logical `RowId` may have multiple physical tuple versions, while the durable B+Tree+ row directory acts as the snapshot-aware version locator. Inserts, updates, relocations, and deletes WAL-log full fixed-capacity heap payload changes. Incremental vacuum removes only versions proven dead below the oldest active snapshot and repacks table-owned heap pages for immediate reuse.

## Motivation

In-place overwrite destroys the tuple image needed by older snapshots. A physical `(PageId, SlotId)` cannot remain logical identity when larger updates move across pages. The existing row directory already provides MVCC-aware location versions; integrating it with append-version heap storage gives stable identities, nonblocking readers, atomic relocation, and bounded reclamation without adding a second pointer format.

## Decision

### Version representation

- A physical tuple version retains the logical `RowId` in its heap slot and `created_tx`, `deleted_tx`, cached creator `commit_sequence`, schema version, and flags in its `COHT` header.
- Multiple live physical slots with the same logical `RowId` MAY coexist on one or more heap pages. `HeapPage` validates slot/range integrity but MUST NOT treat repeated logical IDs as page corruption.
- The durable `RowDirectory` contains one MVCC entry per physical location version. Its creator/deleter transaction fields define which location a snapshot resolves.
- The tuple and directory metadata MUST agree: a resolved location contains the requested `RowId`, its tuple is visible to the same snapshot, and at most one directory location is visible.
- `commit_sequence == 0` means the creator outcome is resolved from durable transaction state. A nonzero cached sequence MUST equal the creator's committed CSN. WAL recycling MUST NOT discard outcome information still required by unstamped live tuples or index versions.

### Transactional mutation

- Insert allocates a new logical `RowId`, writes one tuple version with `created_tx = current`, and inserts its directory location in the same transaction.
- Update acquires first-updater-wins ownership, marks the old tuple version with `deleted_tx = current`, appends a new version with `created_tx = current`, and relocates the directory entry in the same transaction.
- Delete acquires ownership, marks the visible tuple version deleted, and marks its directory entry deleted. It does not erase tuple bytes immediately.
- Same-page update SHOULD encode the old-version deletion and new-version insertion in one heap-page image. Cross-page update logs both page images and the directory root changes in one transaction chain.
- Every modified heap page MUST be transaction-owned through RFC-0006 per-page ownership before its first log record.
- Heap payloads remain fixed capacity. Each mutation logs offset zero with complete redo and undo payload images, then installs the redo payload with the returned page LSN.
- A newly allocated heap page MUST be initialized and synchronized while unreachable before a transaction logs its first reachable tuple version on that page.
- An operation that fails after logging partial work leaves the transaction active but failed for application purposes; its caller MUST abort. Aborted creator/deleter metadata remains logically harmless and vacuum-reclaimable.

### Visibility and reads

- Point lookup resolves the directory at the caller's snapshot, reads the exact slot, verifies logical identity, decodes the tuple, and independently confirms tuple visibility.
- An old snapshot continues resolving the former location after a committed relocation. A new snapshot resolves the new location. The updating transaction sees its new version.
- Transactional heap APIs require an explicit `Transaction` or `Snapshot`; the legacy nontransactional `HeapFile` remains a foundation utility and is not the V1 transactional API.

### Incremental vacuum

- Vacuum runs inside an ordinary maintenance transaction and captures the RFC-0006 reclamation horizon.
- A tuple created by an aborted transaction is dead immediately. A tuple with a committed deletion is dead only when the deletion CSN is no later than the horizon.
- Vacuum processes a bounded number of catalog-owned heap pages per call, physically deletes reclaimable slots, compacts changed pages, WAL-logs their complete before/after payloads, and updates their free-space summaries.
- Directory compaction in the same maintenance transaction removes matching obsolete location versions and repacks reachable B+Tree+ nodes.
- Empty heap pages remain owned by the table and become preferred insertion targets, providing physical page reuse without changing the database page allocator.
- Reclaiming table-unowned overflow chains and unreachable B+Tree+ copy-on-write pages requires the catalog page-ownership map. M2D reports those candidates but MUST NOT guess ownership or recycle them. Global page reuse is a subsequent catalog/free-space RFC amendment.

## Invariants

1. Every visible directory location resolves to exactly one visible tuple with the same logical `RowId`.
2. An update never destroys a version visible to an older active snapshot.
3. All pages touched by one relocation are redoable and undoable through one transaction WAL chain.
4. No heap page reaches storage ahead of its latest WAL record.
5. Vacuum never removes a version whose deletion is newer than the oldest active snapshot.
6. Reclaimed slot and tuple capacity is structurally valid and immediately reusable by the owning table.

## Compatibility and migration

Heap payload version remains `1`; repeated logical IDs were previously rejected by software but require no byte-layout change. Opening with the transactional heap path applies the new validation rule. The legacy `HeapFile` continues rejecting duplicate logical IDs while rebuilding its single-version in-memory directory.

The tuple header layout and directory value encoding remain unchanged. Any future inline previous-version pointer, deletion CSN, or transaction-outcome table changes require a superseding RFC and migration.

## Security and failure analysis

All row-directory locations, slot IDs, tuple ranges, row identities, transaction IDs, and full-page WAL images are validated before mutation. A corrupt directory/tuple disagreement fails closed. Per-page ownership prevents interleaved physical image chains. Page allocation is synchronized before publication, so recovery never redoes into an uninitialized variable-length payload.

Explicit abort may leave structurally valid aborted tuple/index versions; they are invisible and later vacuumed. Crash recovery undoes active losers with compensation records. Neither path may expose an aborted row.

## Alternatives considered

- **Overwrite the existing tuple:** rejected because older snapshots lose their image.
- **Store a physical previous-version pointer in each tuple:** deferred because the row directory already provides snapshot-to-location mapping and avoids another corruption-sensitive chain.
- **One heap page per logical row:** rejected for catastrophic density and write amplification.
- **Immediately erase on delete:** rejected because active snapshots may still observe the version.
- **Recycle every unreachable page by scanning types:** rejected because page type does not prove catalog ownership and could corrupt another index/table.

## Verification

M2D requires tests for same-page and cross-page updates, old/current snapshot resolution, delete visibility, first-updater conflicts, WAL-before-page enforcement, commit without page flush followed by recovery, loser recovery, duplicate logical versions on one page, bounded vacuum with an old snapshot, post-horizon reclamation, slot/page reuse, directory/tuple mismatch detection, reopen, and randomized comparison with a versioned reference model.

## Follow-up work

The catalog milestone adds durable table page ownership and transaction-outcome checkpointing. A later free-space amendment reclaims unreachable B+Tree+/overflow pages globally. Historical retention policy and explicit time-travel snapshots extend RFC-0006.
