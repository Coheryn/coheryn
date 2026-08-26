# RFC-0003: Heap Storage, Row Encoding, and Overflow Values

- Status: Implemented (pre-V1)
- Authors: Coheryn Contributors
- Created: 2026-08-25
- Architecture: sections 9, 10, 17, and 19
- Normative specification: [Heap and Row Format 0.1](../architecture/heap-and-row-format-v0.1.md)
- Supersedes: none

## Summary

Coheryn stores authoritative relational tuples in slotted heap pages. Logical row IDs remain stable across compaction and relocation, while typed tuple metadata reserves MVCC identity and commit order. Large scalar values use validated linked overflow pages.

## Motivation

Physical location cannot be public row identity: compaction, page splits, vacuum, and larger updates must move tuples without invalidating indexes or references. Rows also require a portable typed encoding with strict malformed-input bounds and future schema/MVCC evolution.

## Decision

- Heap pages MUST use a fixed-capacity `COHH` payload with a 32-byte header, forward-growing 16-byte slot directory, and backward-growing tuple area.
- A live slot MUST contain a nonzero stable 64-bit `RowId`; duplicate live IDs within a page are invalid.
- Delete marks a slot reusable. Compaction MAY move tuple bodies but MUST preserve slot IDs and row IDs.
- Row tuples MUST use the versioned `COHT` encoding with column count, schema version, flags, `created_tx`, `deleted_tx`, commit sequence, null-bitmap length, total length, ordered offsets, and tagged values.
- Readers MUST validate the complete null bitmap and monotonic offset table before reading any value.
- Inline values support null, Boolean, signed/unsigned 64-bit integers, IEEE-754 `F64`, UTF-8 text, and bytes.
- Large values MUST be represented by `(first_page, total_length)` and stored in `COHO` overflow chains with first/last flags, next pointers, chunk lengths, and total length on the first page.
- Overflow reconstruction MUST reject cycles, repeated pages, broken links, inconsistent flags, invalid chunk bounds, and total-length mismatch.
- Heap page selection MAY use a rebuildable free-space summary. Logical row resolution MUST migrate from reconstructed maps to the durable B+Tree+ row directory without changing `RowId`.

## Invariants

1. Logical identity is independent of physical `(PageId, SlotId)`.
2. Live tuple ranges never overlap and remain inside the tuple area.
3. Slot counters, free boundaries, and row IDs agree with decoded contents.
4. Tuple decoding performs no unchecked access from persistent offsets.
5. An overflow reference resolves to exactly its declared byte length or fails.

## Compatibility and migration

Tuple and heap versions are explicit. New value tags require defined old-reader behavior and a format/RFC update. Before V1, field-layout changes require migration rather than heuristic decoding. Stable row IDs MUST survive every migration.

## Security and failure analysis

Tuple counts, offsets, lengths, UTF-8, overflow page sequences, and arithmetic are attacker-controlled when a file is untrusted and MUST be checked. Resource limits for very large declared values must be enforced before allocation in public ingestion paths.

## Alternatives considered

- **Physical row IDs:** rejected because relocation would invalidate every reference.
- **Contiguous append-only rows without slots:** rejected because deletion and compaction would require external pointer rewrites.
- **Self-describing text/JSON rows:** rejected for core storage due to size, weak typing, and unpredictable decode cost.
- **Inline large values:** rejected because they destroy heap density and make ordinary page updates impossible.

## Verification

Required tests cover tuple round trips, malformed/nonmonotonic offsets, nulls and every tag, randomized insert/update/delete/compaction, slot reuse, stable identities, multi-page overflow reconstruction, broken links, cycles, and reopen from catalog-owned page lists.

## Follow-up work

M2D connects heap CRUD to WAL-backed version chains and the durable row directory, including atomic cross-page relocation. Physical free-space reclamation follows the MVCC horizon defined by RFC-0006.
