# RFC-0026: Durable Ownership, Outcome Checkpoints, and Global Reclamation

- Status: Implemented (pre-V1)
- Authors: Coheryn Contributors
- Created: 2026-08-25
- Architecture: sections 7, 8, 18.3, 19, 20, and 57
- Extends: [RFC-0001](0001-coheryn-file-format.md), [RFC-0005](0005-write-ahead-log-and-recovery.md), [RFC-0006](0006-mvcc-and-isolation.md), and [RFC-0025](0025-heap-mvcc-version-chains-and-vacuum.md)

## Summary

Coheryn checkpoints durable transaction outcomes independently from recyclable WAL history and assigns every non-superblock page to a catalog object or the global free set. Clean-checkpoint WAL recycling preserves absolute logical LSNs through a durable WAL base. Global reclamation uses catalog roots as the only authority, marks their reachable page graphs, and recycles only allocated pages proven unowned and unreachable.

## Motivation

Tuple and index versions contain transaction IDs whose outcomes remain necessary after their original commit or abort records become recyclable. Page LSNs also compare directly with WAL LSNs, so renumbering retained records after prefix removal can make redo incorrectly skip a new update. Finally, page type alone cannot distinguish a live B+Tree+ descendant from an unreachable copy-on-write generation. Reuse is safe only with durable ownership and reachability.

## Decision

### Outcome checkpoints and WAL base

- A checkpoint snapshot records the next transaction-ID watermark, the contiguous published commit sequence, and terminal transaction outcomes still referenced by durable versions.
- Opening transaction state starts from the newest valid checkpoint outcome table, then applies later transaction records. IDs and commit sequences MUST remain monotonic across recycling.
- A clean recycling checkpoint requires no active or committing transaction and no dirty page whose recovery LSN precedes the checkpoint.
- WAL format 0.2 records `base_lsn` in its checksummed header. The first physical record represents that absolute logical address; retained and future records keep their original monotonically increasing LSNs.
- Recycling writes and synchronizes the checkpoint record before replacing the physical prefix. Reopening validates every encoded LSN against `base_lsn + physical_offset`.
- The database superblock checkpoint LSN is published only after the corresponding WAL checkpoint and required data pages are durable.

### Durable page ownership

- Every allocated non-superblock page has exactly one state: owned by one durable catalog object, reserved metadata, or free.
- A table descriptor owns its heap pages and stable row-directory root. An index descriptor owns its stable root. Roots recursively own reachable B+Tree+ descendants and overflow chains.
- Ownership metadata is checksummed, generation-numbered, and published through the redundant-superblock catalog/free-space roots. Updates never leave both the old and new authoritative copies overwrite-dependent.
- Allocation removes a page from the durable free set before reinitializing it. A crash may leak a page but MUST NOT allocate one page twice.
- Reclamation first captures a consistent catalog generation, marks every reachable page from every durable root, and compares that set with the ownership inventory. A page is recyclable only when it is absent from the mark set, has no buffer pin or dirty dependency, and its retirement transaction is below the safe reclamation horizon.
- Reserved superblocks, active catalog/free-space metadata, stable object roots, and pages newer than the scan generation are never reclaimed.

## Invariants

1. A transaction outcome required by a durable tuple or index version survives WAL prefix recycling.
2. Logical WAL addresses and page-LSN comparisons never move backward or change meaning.
3. One physical page is never simultaneously free and reachable from a published root.
4. A crash during allocation or reclamation can cause bounded leakage, never duplicate ownership or reachable-page reuse.
5. Global vacuum fails closed on cycles, wrong page types, malformed ownership, unknown roots, or catalog generation changes.

## Compatibility and migration

WAL minor version advances from 0.1 to 0.2. Readers accept 0.1 with `base_lsn = 0`; the first recycling operation rewrites the header as 0.2. Checkpoint payloads retain their original transaction/dirty-page prefix and append a versioned outcome section, so existing 0.1 snapshots decode with empty outcomes and zero watermarks.

The database file format remains 0.1 because catalog and free-space root fields already exist and the new page types were already reserved. Their payload schemas are pre-V1 contracts governed by this RFC.

## Security and failure analysis

All checkpoint counts, outcomes, LSN arithmetic, ownership identities, page references, bitmaps, and graph traversal bounds are validated before allocation. Recycling uses a temporary replacement plus durable rename where supported; failure before replacement leaves the old WAL authoritative. Recovery rejects a checkpoint that claims impossible watermarks or conflicting outcomes.

## Alternatives considered

- **Reset LSNs after deleting the WAL:** rejected because old page LSNs could suppress redo of new records.
- **Keep every outcome forever in the WAL:** rejected because it prevents bounded log growth.
- **Infer ownership from page type:** rejected because unreachable and reachable generations have identical types.
- **Reuse unmarked pages without a durable free set:** rejected because a crash can allocate one physical page to two owners.
- **Rewrite every data-page LSN to zero:** rejected because a clean checkpoint would become a full-database rewrite.

## Verification

M2E requires backward checkpoint decoding, outcome round trips, monotonic IDs/CSNs after recycle and reopen, nonzero-base append/reopen, page-LSN redo above a recycled base, torn replacement handling, ownership persistence, mark/sweep graph validation, pinned/dirty exclusion, free-page reuse, and crash injection at every publication boundary.

## Follow-up work

M3 catalog schemas add named relational objects on top of the ownership descriptors. Online checkpoints with active transactions, archival WAL, replication slots, and backup retention extend the clean recycling boundary without weakening it.
