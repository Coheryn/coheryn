# RFC-0002: Physical Page Format and Buffer Contract

- Status: Implemented (pre-V1)
- Authors: Coheryn Contributors
- Created: 2026-08-25
- Architecture: sections 8, 9, 18, and 32
- Normative specifications: [File Format 0.1](../architecture/file-format-v0.1.md), [Buffer Manager Contract](../architecture/buffer-manager.md)
- Supersedes: none

## Summary

Every durable Coheryn page uses a common checksummed header and physical identity. All cached access passes through a bounded, pinned, independently latched buffer manager over a fault-injectable `PageStore`.

## Motivation

Page corruption must be detected at the boundary where bytes enter memory. Cache eviction, concurrent access, write-ahead ordering, and allocation failure must have one testable contract rather than being reimplemented by each storage structure.

## Decision

- Every complete page MUST contain the `COHP` magic, page type, header version, physical page ID, page LSN, generation, flags, meaningful payload length, and CRC32C checksum in a 48-byte header.
- CRC32C MUST cover the complete fixed-size page with the checksum field treated as zero.
- Readers MUST validate page size, magic, version, type, physical identity, payload bounds, and checksum before exposing payload bytes.
- Payload replacement and page-LSN mutation MUST recompute the checksum and preserve all unrelated header identity.
- Persistent page types are superblock, catalog, heap, B+Tree internal, B+Tree leaf, overflow, and free-space.
- `PageStore` is the exclusive lower storage boundary for read, complete-page write, allocation, page count, and synchronization.
- `BufferPool` MUST be bounded. A pinned frame MUST NOT be evicted. Page bytes use independent reader/writer latches.
- Successful checked mutation marks a frame dirty. Failed writes retain dirty state for retry.
- Eviction selects the least-recently-used unpinned frame and writes a dirty victim before removal.
- Selected-page flush and store synchronization are separate operations so copy-on-write structures can make unreachable pages durable without flushing unrelated transactional roots.

## Invariants

1. A `PageGuard` owns exactly one pin and releases it on drop.
2. No caller receives payload bytes from a corrupt or wrong-identity page.
3. Dirty state is cleared only after the backing store accepts the complete page write.
4. A page LSN and its checksum change atomically in memory.
5. Frame-table coordination never remains held across page I/O longer than required for residency decisions.

## Compatibility and migration

Unknown page-header versions or page types are incompatible. Adding an optional page feature requires a defined flag and reader behavior; repurposing reserved bytes or changing checksum coverage requires a versioned migration and superseding RFC.

## Security and failure analysis

All length and offset arithmetic is bounds checked. Pages are never partially exposed after validation failure. The buffer lock order is frame table, page latch, then page store; new code MUST preserve a cycle-free order. Fault injection must cover read, write, allocation, synchronization, and eviction failure.

## Alternatives considered

- **Unchecked mutable page slices:** rejected because callers could bypass checksums and page identity.
- **Global cache latch:** rejected because independent page reads and writes would serialize unnecessarily.
- **Unbounded cache:** rejected because embedded applications require predictable memory use.
- **Checksum meaningful bytes only:** rejected because noncanonical or corrupt padding would go undetected.

## Verification

Required coverage includes page round trips, corruption, wrong physical offsets, LSN checksum updates, concurrent readers, pinned eviction refusal, LRU selection, failed-flush retry, dirty reopen, and deterministic storage-failure injection.

## Follow-up work

Background flushing, adaptive replacement, direct I/O, compression, and encryption MAY extend the implementation but MUST retain pinning, validation, and WAL-before-page invariants.
