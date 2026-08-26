# RFC-0005: Physiological Write-Ahead Log and Recovery

- Status: Implemented (pre-V1)
- Authors: Coheryn Contributors
- Created: 2026-08-25
- Architecture: section 18
- Normative specification: [WAL Format and Recovery Contract 0.1](../architecture/wal-format-v0.1.md)
- Supersedes: none

## Summary

Coheryn uses a UUID-bound, ARIES-inspired physiological WAL with checksummed transaction chains, page redo/undo deltas, group durability boundaries, checkpoints, compensation records, torn-tail repair, repeat-history redo, and loser undo.

## Motivation

Acknowledged commits must survive crashes, dirty pages may be written before transaction completion, and recovery itself may crash. A simplistic append journal without transaction chains, page LSNs, and compensation records cannot meet those requirements without later replacement.

## Decision

- Each database MUST use a `.coh-wal` file whose synchronized 4 KiB header records magic, version, database UUID, and power-of-two logical segment size.
- Logical LSNs are byte positions after the header. Records MUST be eight-byte aligned and MUST NOT cross segment boundaries; unused tails are zero.
- Every 64-byte record header stores type, total/payload length, flags, physical LSN, transaction ID, previous transaction LSN, optional page ID, checksum, and reserved bytes.
- Supported types are `BEGIN`, `INSERT`, `UPDATE`, `DELETE`, `COMMIT`, `ABORT`, `CHECKPOINT`, and `COMPENSATION`.
- Physiological deltas MUST contain byte offset plus redo and undo images. Compensation records MUST be redo-only and carry `undo_next_lsn`.
- Appending commit does not acknowledge it. A commit is acknowledged only after `sync_data` advances the exclusive durable boundary beyond its LSN.
- A data page with nonzero `page_lsn` MUST NOT be written unless that record is below the durable WAL boundary.
- Opening MUST validate UUID, headers, padding, LSN agreement, checksums, transaction transitions, and previous-LSN chains.
- An incomplete final header/record is a torn tail and MAY be truncated to the last complete record. A complete bad checksum is corruption and MUST NOT be truncated silently.
- Recovery MUST analyze winners/losers and redo start, repeat page history in LSN order when `page_lsn < record_lsn`, then undo losers in global descending LSN order.
- Each undo MUST append and flush its compensation record before writing the page. Abort completion records MUST be flushed before recovery finishes.

## Invariants

1. No durable data page depends on nondurable WAL.
2. Transaction previous-LSN chains never cross transactions or cycle.
3. Commit acknowledgment implies its complete record is durable.
4. Repeating recovery is idempotent through page-LSN checks and compensation traversal.
5. A crash during loser undo resumes from the compensation `undo_next_lsn` without undoing the same action twice.

## Compatibility and migration

WAL is auxiliary but may be required to recover the authoritative database. Unknown record/header versions, UUID mismatch, invalid mandatory flags, or incompatible delta encodings prevent recovery. A database/WAL format migration must establish a clean checkpoint boundary or supply a translator.

## Security and failure analysis

All record lengths, segment arithmetic, padding, checksums, IDs, and delta ranges are validated before allocation or page mutation. Recovery writes obey the same write-ahead rule as normal execution. Per-page write ownership from RFC-0006 prevents physical loser undo from clobbering later committed changes.

## Alternatives considered

- **Redo-only log with force-at-commit pages:** rejected for poor latency and inability to support steal safely.
- **Logical SQL logging:** rejected because recovery would depend on catalog/query execution and may not be deterministic.
- **Physical whole-file journaling:** rejected for write amplification.
- **Silent truncation on any final checksum error:** rejected because it can disguise durable corruption as a torn write.

## Verification

Tests cover record/delta round trips, checksum corruption, segment rollover, transaction chains, group flush, UUID mismatch, checkpoint payloads, incomplete-tail truncation, complete-record corruption, winner/loser analysis, committed redo, compensation-logged undo, and repeated recovery.

## Follow-up work

Checkpoint-driven log recycling, crash-schedule injection, archival WAL, replication, and backup coordination extend this RFC without weakening its durability or recovery rules.
