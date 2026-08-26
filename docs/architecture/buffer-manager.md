# Buffer Manager Contract

Status: implemented foundation contract.

Decision record: [RFC-0002](../rfcs/0002-page-format-and-buffer-contract.md).

## Ownership and synchronization

`BufferPool<S>` owns a bounded frame table and a `PageStore`. The frame-table mutex protects only residency, pin acquisition, victim selection, and insertion/removal. Each resident frame owns an independent read/write latch for page bytes.

A `PageGuard` contributes exactly one pin. Dropping it decrements the pin count. Frames with non-zero pin counts are never eviction candidates. A shared `PageReadGuard` permits concurrent readers; `PageWriteGuard` is exclusive and exposes checked payload replacement rather than unrestricted header mutation.

## Dirty pages and eviction

Successful payload replacement re-encodes the complete page and marks its frame dirty. Eviction selects the least-recently-used unpinned frame. Dirty victims are written before removal; write failure leaves the frame resident and dirty so callers can retry.

`flush_page` writes without an fsync. `flush_all` writes every dirty page and then calls the store synchronization boundary. Transaction commits will later enforce WAL-before-data ordering above this interface.

## Allocation ordering

The file store writes and synchronizes a new page before publishing the increased page count through the alternating superblock. A crash before publication may leave an aligned orphan page, but readers ignore it because the selected superblock's page count remains authoritative. The next allocation safely overwrites that page ID.

## Lock order

When more than one component is needed, the order is frame table → page latch → page store. Code must not acquire the frame table while already holding a page or store guard. This order prevents cycles during load, flush, and eviction.

## Fault injection

All buffer I/O uses the `PageStore` trait. Deterministic test stores can fail reads, writes, allocation, or synchronization without changing buffer logic. A failed flush must preserve dirty state; a failed allocation must never add a resident frame.
