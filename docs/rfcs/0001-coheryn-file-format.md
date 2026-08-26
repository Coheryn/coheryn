# RFC-0001: Coheryn File Format and Redundant Roots

- Status: Implemented (pre-V1)
- Authors: Coheryn Contributors
- Created: 2026-08-25
- Architecture: sections 8, 9, 35, and 43
- Normative specification: [File Format 0.1](../architecture/file-format-v0.1.md)
- Supersedes: none

## Summary

Coheryn uses one portable, little-endian `.coh` database file with a creation-time fixed page size, a stable database UUID, redundant generation-numbered superblocks, and explicit feature/version negotiation.

## Motivation

The database must remain embedded, portable, inspectable, and recoverable without delegating authoritative state to another engine. Root metadata is a single point of failure unless independently recoverable, while in-place metadata mutation is vulnerable to torn writes and ambiguous crash state.

## Decision

- A database MUST use 4, 8, 16, or 32 KiB fixed physical pages; 8 KiB is the default.
- Multibyte persistent integers MUST be little-endian.
- Physical pages 0 and 1 MUST be independent superblocks. The valid copy with the greatest generation is authoritative.
- Superblocks MUST record format major/minor, page size, UUID, feature bits, catalog and free-space roots, checkpoint LSN, authoritative page count, creation engine version, and checksum algorithm.
- Creation and root publication MUST use durable synchronization. A checkpoint writes the inactive superblock generation and synchronizes it before updating in-memory authority.
- A database file MUST be exclusively locked for the current single-process writer implementation.
- Page allocation MUST synchronize the initialized page before publishing the increased page count. A complete aligned page beyond the authoritative count is an orphan and MAY be safely reused.
- Unknown mandatory features, unsupported major versions, unsafe newer minor versions, invalid page sizes, and the absence of any valid superblock MUST prevent opening.

## Invariants

1. At least one previously durable superblock remains valid across an interrupted checkpoint.
2. The selected page count never names an uninitialized physical page.
3. A database UUID is stable for the lifetime of the file and binds auxiliary WAL state.
4. Ordinary page writes cannot target the superblocks.
5. Persistent unused/reserved bytes are emitted as zero for deterministic files.

## Compatibility and migration

Format `0.x` is developmental. Any incompatible persistent change requires a superseding RFC, a format version change, and explicit migration tooling. Format major `1` becomes stable only at the V1 release candidate. Readers may accept a newer minor only when every enabled feature is understood and the change is explicitly backward compatible.

## Security and failure analysis

Readers validate file length arithmetic, physical alignment, checksums, page identity, feature bits, and every root field before allocation or indexing. Corrupt root copies are never repaired implicitly during ordinary open; the intact copy remains authoritative and administrative repair is explicit.

## Alternatives considered

- **One mutable header:** rejected because a torn header can destroy the only root of trust.
- **Host-native encoding:** rejected because it prevents portable files and deterministic inspection.
- **Variable page sizes within one file:** rejected because it complicates addressing, caching, and corruption bounds.
- **External manifest database:** rejected because it violates the single portable system-of-record goal.

## Verification

Implementation requires create/reopen tests for every supported page size, fallback to an older valid superblock, checkpoint generation rotation, orphan-page reuse, exclusive locking, unknown-feature rejection, truncation checks, and checksum corruption tests.

## Follow-up work

Catalog/free-space root schemas, encryption metadata, backup coordination, and major-version migration are separate RFCs or amendments. They MUST preserve the redundant-root publication invariant.
