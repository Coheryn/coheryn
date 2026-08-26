# WAL Format and Recovery Contract 0.1

Status: implemented WAL foundation and MVCC page-application integration.

Decision record: [RFC-0005](../rfcs/0005-write-ahead-log-and-recovery.md).

## WAL file

Each database uses an auxiliary `.coh-wal` file bound to the database UUID. Its checksummed 4 KiB header stores `COHWAL` magic, format major/minor, header size, database UUID, logical segment size, and retained logical `base_lsn`. WAL 0.1 implies a zero base; WAL 0.2 persists it so prefix recycling never renumbers page LSNs.

Logical segments share one file. A record never crosses a segment boundary; unused segment tails are zero-filled. The default segment size is 16 MiB and must be a power of two. LSNs are absolute logical byte positions. For a recycled WAL, physical record offset is `LSN - base_lsn` after the fixed header.

## Record encoding

Every record is aligned to eight bytes and starts with a 64-byte header:

| Offset | Width | Field |
|---:|---:|---|
| 0 | 4 | `COWR` magic |
| 4 | 2 | record version |
| 6 | 2 | record type |
| 8 | 4 | aligned total length |
| 12 | 4 | flags |
| 16 | 8 | LSN |
| 24 | 8 | transaction ID |
| 32 | 8 | previous transaction LSN or `u64::MAX` |
| 40 | 8 | physical page ID or `u64::MAX` |
| 48 | 4 | payload length |
| 52 | 4 | CRC32C |
| 56 | 8 | reserved |

The checksum covers the complete aligned record with its checksum field zeroed. Padding must be zero. Record classes are `BEGIN`, `INSERT`, `UPDATE`, `DELETE`, `COMMIT`, `ABORT`, `CHECKPOINT`, and `COMPENSATION`.

Checkpoint payloads retain their original active-transaction and dirty-page prefix. The compatible outcome extension adds the next transaction-ID watermark, greatest contiguous published commit sequence, and sorted terminal outcomes `(transaction_id, commit_sequence)`, where sequence zero means aborted. A clean outcome checkpoint rejects active or committing transactions. MVCC startup restores the newest clean outcome table before applying later records.

Physiological page changes store byte offset, redo-image length, undo-image length, then redo and undo bytes. Compensation records are redo-only and prepend the next LSN to visit during rollback.

## Durability

Appending `COMMIT` does not itself acknowledge durability. `flush` synchronizes all appended records and advances an exclusive durable-LSN boundary, allowing multiple commits to share one flush. The transaction layer must flush the WAL past a page's LSN before that data page can be written durably.

## Scan and recovery

Opening validates the header, UUID, segment padding, physical/encoded LSN agreement, checksums, and per-transaction previous-LSN chains. An incomplete final header or record is classified as a torn tail and truncated to the last valid boundary. A complete record with a bad checksum is corruption and is never silently truncated.

Recovery analysis produces:

- the earliest redo LSN from page-change records and checkpoint dirty-page entries;
- redoable page records in log order, including compensation records;
- committed and aborted winners;
- active loser transactions;
- reverse undo order for each loser, following compensation `undo_next_lsn` links.

The MVCC transaction layer now connects this analysis to page-LSN comparison, redo application, compensation logging, and durable undo completion. See [MVCC transactions and recovery integration](mvcc-transactions-v0.1.md).
