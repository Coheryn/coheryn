# MVCC Transactions and Recovery Integration v0.1

Status: implemented transaction kernel. Durable row-version chains, ordered indexes, and incremental vacuum build on this contract.

Decision record: [RFC-0006](../rfcs/0006-mvcc-and-isolation.md).

## Transaction identity and visibility

`TransactionId` identifies the writer recorded in tuple metadata and WAL chains. `CommitSequence` defines database visibility order. They are deliberately independent.

`TransactionManager::begin` captures the greatest contiguously published commit sequence. A snapshot sees legacy transaction-zero rows, its own writes, and versions created by transactions committed no later than that boundary. A visible deletion hides its version. Commit publication advances only across a contiguous CSN prefix, preventing a later concurrent commit from becoming visible while an earlier sequence is still completing.

On startup, the manager restores transaction and CSN watermarks from the recovered WAL. It rejects active loser transactions, malformed or duplicate CSNs, and gaps in the committed visibility prefix.

## Isolation and conflict rules

Snapshot isolation uses first-updater-wins row ownership. A writer is rejected when another active transaction owns the row or when the row was committed after its snapshot.

Physiological page-image chains use transaction-lifetime per-page write ownership. This prevents loser undo from restoring an older physical image over a later committed writer without imposing a database-wide writer lock.

Serializable mode adds conservative commit-time read/write validation. A transaction aborts when a recorded read was overwritten after its snapshot or a recorded write conflicts with a later committed reader. This is the initial correctness-first policy; later dependency-graph optimization may reduce false positives without weakening the contract.

The oldest live snapshot boundary is exposed for vacuum. Reclamation must preserve versions visible at or after that boundary. No active boundary means historical retention is no longer required by a running transaction.

## Write-ahead enforcement

Every page mutation carries the LSN of its WAL record. Updating `page_lsn` rebuilds the page checksum. `PageWriteGuard::replace_payload_at_lsn` couples buffered payload replacement to that LSN.

`WalProtectedStore` is the mandatory data-page persistence gate for ordinary transactional writes. It rejects any nonzero page LSN that is not below the WAL's exclusive durable boundary. Page LSN zero remains valid for bootstrap and otherwise unlogged pages.

Commit appends one CSN-bearing `COMMIT` record, enters a retryable `Committing` state, flushes the WAL, and only then publishes visibility and releases row ownership. Concurrent commits appended before the same flush can share its durable boundary. A retry after a flush error never appends a duplicate commit record.

## Recovery execution

Recovery operates on the complete validated WAL prefix:

1. Analyze transaction chains and determine the redo boundary, winners, and losers.
2. Repeat history in LSN order. Skip a page when `page_lsn` is already at least the record LSN.
3. Undo loser records in global descending-LSN order.
4. Before each undo page write, append and flush a redo-only compensation record containing `undo_next_lsn`.
5. Append abort-completion records, flush them, and synchronize data pages.

Compensation records are replayed during redo and skipped during later undo traversal. Page-LSN checks make repeated recovery idempotent, including a crash during recovery itself.

## Current boundary

This milestone establishes the transaction, durability, and restart invariants. The next slice supplies durable MVCC version navigation through the B+Tree+ row directory, followed by dead-version detection, index cleanup, and incremental page-space reclamation.
