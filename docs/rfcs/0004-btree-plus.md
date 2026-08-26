# RFC-0004: B+Tree+ Ordered Indexes and Durable Row Directory

- Status: Implemented (pre-V1)
- Authors: Coheryn Contributors
- Created: 2026-08-25
- Architecture: sections 11, 18, 19, and 49
- Normative specification: [B+Tree+ and Row Directory Format 0.1](../architecture/btree-format-v0.1.md)
- Supersedes: none

## Summary

Coheryn uses persistent B+Tree+ indexes for ordered structured access. Version 0.1 uses prefix-compressed fixed-capacity nodes, linked leaves, overflow keys, MVCC-aware entries, and copy-on-write descendants published through one WAL-protected stable root. A unique instance provides the durable logical row directory.

## Motivation

Primary keys, secondary indexes, constraints, ranges, catalogs, timestamps, and AI metadata need one portable ordered structure. Structural changes must be recoverable without exposing partial splits or requiring a mutable catalog root on every height change.

## Decision

- Every tree MUST have a stable physical `BTreeInternal` root and at least one leaf child.
- Leaves MUST be linked in both directions. All leaves MUST have equal depth.
- Internal separators MUST equal the first key of their right child. Search MUST choose the leftmost possible child for duplicate-key correctness.
- Keys use unsigned lexicographic order. Inline keys use node-level common-prefix compression; keys over 512 bytes use immutable validated overflow chains.
- Leaf entries contain key, covering value/row reference, `created_tx`, and `deleted_tx`. Duplicate ordering is key, value, creator, then deleter.
- Mutation MUST acquire transaction-lifetime ownership of the root page, pack replacement descendants copy-on-write, synchronize them while unreachable, and publish exactly one full-payload physiological root delta.
- Root ownership is per page so distinct indexes remain independently writable. It MUST remain held through commit or abort.
- Greedy packing MUST support leaf/internal splits, rebalancing, merge, root growth, and root contraction without changing the stable root ID.
- Forward iteration follows `next`; reverse iteration follows `previous` and validates reciprocal links.
- Compaction MAY remove versions created by aborted transactions or deleted no later than the RFC-0006 reclamation horizon, then repack reachable nodes.
- `RowDirectory` keys are big-endian `RowId` values and values are little-endian `(PageId, SlotId)` locations. Mutations acquire row-level first-updater ownership.

## Invariants

1. A published root references only descendants synchronized before publication.
2. No two unfinished transactions extend the same physical root image chain.
3. Recovery redo or loser undo changes only the stable root; descendants are immutable once reachable.
4. Entries and separators are globally nondecreasing, and sibling links match tree-order leaves.
5. At most one row-directory location is visible for a logical row in a snapshot.

## Compatibility and migration

The `COBI` node version and exact header/key encodings are persistent. Changes to separator semantics, key ordering, node layout, overflow references, or version metadata require a superseding RFC and index rebuild/migration. Rebuildable secondary indexes may be regenerated; the authoritative row directory requires transactional migration.

## Security and failure analysis

Readers reject invalid magic/version/kind, nonzero reserved bytes or padding, bounds errors, wrong page types, missing children, cycles, unbalanced depth, unordered entries, separator mismatch, and broken leaf links. Per-root ownership prevents loser undo from overwriting a later winner. Unreachable copy-on-write pages are safe leaks until vacuum, never reachable corruption.

## Alternatives considered

- **In-place split propagation:** rejected for 0.1 because multi-page atomicity and recovery surface are larger.
- **Changing catalog root on height changes:** rejected because it adds a second structural publication point.
- **LSM tree as primary index:** rejected because point/range latency and space amplification are a worse default for embedded transactional workloads.
- **Vectors inline in B+Tree leaves:** rejected because dimensional payloads destroy fan-out and SIMD layout.

## Verification

Required tests include codec corruption, prefix round trips, deterministic duplicates, snapshot deletion, forward/reverse bounds, overflow keys, randomized comparison with an ordered reference model, multi-level growth/contraction, safe compaction, root-writer conflicts, reopen, deep integrity checks, and committed-root recovery without a prior data-page flush.

## Follow-up work

Physical vacuum will reclaim unreachable descendants and overflow pages. Later performance RFCs may introduce in-place latch-coupled updates or bulk loading only if they preserve the stable-root, recovery, ordering, and MVCC contracts.
