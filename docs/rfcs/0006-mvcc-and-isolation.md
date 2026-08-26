# RFC-0006: MVCC, Isolation, and Reclamation Boundaries

- Status: Implemented (pre-V1)
- Authors: Coheryn Contributors
- Created: 2026-08-25
- Architecture: sections 19 and 20
- Normative specification: [MVCC Transactions and Recovery Integration 0.1](../architecture/mvcc-transactions-v0.1.md)
- Supersedes: none

## Summary

Coheryn separates transaction identity from commit visibility order. Transactions capture a contiguous committed snapshot, use first-updater-wins snapshot isolation by default, optionally perform conservative serializable validation, coordinate commit with WAL durability, and expose the oldest safe version-reclamation horizon.

## Motivation

Readers must not block writers, stable snapshots must support reproducible queries and backup, aborted work must remain invisible, and future vacuum must not reclaim versions visible to an older transaction. Transaction IDs alone cannot express commit order or a contiguous visibility boundary.

## Decision

- `TransactionId` identifies ownership and persistent version creators/deleters. Zero is reserved for legacy/bootstrap committed state.
- `CommitSequence` is a separate monotonically assigned visibility order. Zero is the initial empty boundary.
- Begin captures the greatest **contiguously published** CSN, never merely the greatest assigned value.
- A snapshot sees its own creation, transaction-zero creation, and versions whose creator committed at or before its boundary. It hides its own deletion and deletions committed at or before its boundary.
- Snapshot isolation uses first-updater-wins row ownership and rejects a row written after the transaction's snapshot.
- Serializable mode additionally validates recorded reads against later writers and recorded writes against later committed readers. The initial policy MAY reject safe schedules but MUST NOT admit a detected dependency conflict.
- Physical page-image mutation uses per-page transaction-lifetime ownership so recovery undo cannot overwrite a later winner. This is not a database-wide writer lock.
- Commit assigns one CSN, appends one CSN-bearing record, enters retryable `Committing`, flushes WAL, publishes only a contiguous CSN prefix, updates conflict history, and releases ownership.
- A failed commit flush MAY be retried but MUST NOT append a duplicate commit record.
- A modifying-statement failure transitions an active transaction to `Failed`. A failed transaction retains row/page ownership, rejects further transactional work and commit, and permits only abort; this prevents partial statement effects from being committed accidentally.
- Abort appends and flushes completion after the owning execution layer has made logical/physical effects safe, then releases ownership.
- Startup restores transaction/CSN watermarks from recovered WAL and rejects active losers, malformed/duplicate CSNs, or a noncontiguous committed prefix.
- The reclamation horizon is the oldest live snapshot boundary, or the current published boundary when none are live.
- A version created by an aborted transaction is reclaimable. A deleted version is reclaimable only when its deletion CSN is no later than the horizon.

## Invariants

1. Every snapshot names a complete durable CSN prefix.
2. A committed version never becomes visible before its commit WAL is durable.
3. Two active writers cannot own the same logical row or physical page.
4. An active snapshot never loses a version it could still observe.
5. Restart never reuses a transaction ID or CSN present in recovered WAL.

## Compatibility and migration

Persistent transaction IDs, version fields, commit payloads, and visibility semantics are format contracts. Changes require a superseding RFC and migration/rebuild strategy for row and index versions. Serializable-policy optimizations are compatible only when they preserve all previously guaranteed serializable outcomes.

## Security and failure analysis

Transaction handles are capabilities and must match the manager's stored identity/snapshot/isolation tuple. Poisoned synchronization fails closed. Counter exhaustion is explicit. Commit-sequence gaps, duplicate sequences, or active WAL losers prevent normal transaction startup until recovery or repair completes.

## Alternatives considered

- **Single global writer:** rejected as a permanent architecture because independent rows/indexes should progress concurrently.
- **Transaction ID as visibility order:** rejected because identity allocation and durable commit order differ.
- **Read committed default:** rejected because reproducibility and AI-state consistency require stable snapshots.
- **Immediate physical deletion:** rejected because it violates older snapshots.
- **Full SSI graph in the first kernel:** deferred in favor of conservative validation with a smaller correctness surface.

## Verification

Tests cover first-updater conflicts, old/new snapshot visibility, serializable stale-read rejection, contiguous commit publication, restart watermarks from disk, WAL-before-page enforcement, page-writer conflicts, reclamation horizons, safe index compaction, committed redo, loser compensation, and recovery idempotence.

## Follow-up work

M2D adds durable heap version chains, historical snapshot navigation, and incremental physical vacuum. A later RFC may specify optimized serializable dependency tracking, read-only historical snapshot retention, and time-travel policy.
