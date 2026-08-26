# RFC-0027: Maintenance Lifecycle and Crash Hardening

- Status: Implemented (pre-V1)
- Authors: Coheryn Contributors
- Created: 2026-08-25
- Architecture: sections 18.3, 20, 35, 47, 48, and 57
- Extends: [RFC-0005](0005-write-ahead-log-and-recovery.md), [RFC-0006](0006-mvcc-and-isolation.md), [RFC-0025](0025-heap-mvcc-version-chains-and-vacuum.md), and [RFC-0026](0026-durable-ownership-checkpoints-and-reclamation.md)

## Summary

Coheryn exposes one coordinated clean-maintenance operation that orders page flush, ownership publication, transaction-outcome checkpoint, redundant-superblock checkpoint publication, optional WAL prefix recycling, and bounded global reclamation. Deterministic fault schedules verify every publication boundary and reopen the resulting database/WAL pair to check visibility, ownership, and allocation invariants.

## Motivation

The individual M2 components deliberately expose narrow primitives, but a caller can misuse them by publishing a checkpoint before dirty pages or outcome state are durable, recycling the WAL before the database names the checkpoint, or sweeping against a stale catalog. Production correctness requires making the safe ordering executable rather than relying on documentation.

## Decision

### Coordinated maintenance

- Clean maintenance requires no active or committing transaction. Failure to establish that boundary aborts maintenance without changing checkpoint authority.
- The coordinator flushes all dirty buffer frames and synchronizes the data store before publishing a new ownership catalog.
- Ownership publication uses a complete set of validated object descriptors. Duplicate ownership, omitted object roots, stale catalogs, and oversized snapshots fail closed.
- After catalog publication is durable, the transaction manager appends and flushes a clean outcome checkpoint.
- Only then may the database publish the checkpoint LSN through its alternating superblock.
- Optional WAL recycling retains that exact clean checkpoint with its absolute logical LSN.
- Bounded global reclamation runs last. Failure or deferral during sweep does not invalidate the already durable checkpoint; it only leaves reclaimable space allocated.
- The report distinguishes the checkpoint LSN, catalog root, whether WAL recycling occurred, and scanned/reclaimed/deferred page counts.

### Public API boundary

- The storage `checkpoint(lsn)` operation remains a low-level root-publication primitive and MUST be documented as unsafe to sequence manually in a transactional database.
- Embedded transactional users invoke the coordinator. The future high-level `Database::maintain` facade delegates to the same implementation.
- Maintenance is serialized per database. Normal transaction begin must not cross the clean-boundary validation and checkpoint capture window.

### Crash schedules

- Fault tests enumerate failures before and after dirty-page sync, catalog page sync, catalog superblock publication, outcome WAL append/flush, checkpoint superblock publication, WAL sidecar sync/rename, free-space snapshot sync, and free-space superblock publication.
- Every injected state is reopened. Accepted outcomes are the prior complete generation, the next complete generation, or a conservative leak. Missing acknowledged data, duplicate ownership/allocation, visible losers, and unrecoverable authoritative roots are forbidden.
- Randomized MVCC table tests compare visible values and vacuum eligibility with an independent version model across commit, abort, update, delete, long snapshots, reopen, and maintenance.

## Invariants

1. A superblock checkpoint never names outcome state or pages that are not durable.
2. WAL recycling never removes history required by the published database checkpoint.
3. Reclamation never runs from a stale or incomplete ownership snapshot.
4. A failed maintenance operation preserves a previously openable authoritative generation.
5. Maintenance concurrency cannot admit a new active transaction inside a claimed clean boundary.

## Compatibility and migration

This RFC adds lifecycle APIs and tests without changing database page encodings. The checkpoint outcome extension and WAL base are governed by RFC-0026. Pre-V1 callers using raw storage checkpoint publication should migrate to the coordinator before transactional data is enabled through the public facade.

## Security and failure analysis

Maintenance accepts bounded page budgets and checked object/page counts. It does not infer ownership from page types. Errors retain their source category and never trigger best-effort deletion of authoritative files. Sidecar cleanup follows the deterministic selection rules in RFC-0026.

## Alternatives considered

- **Document the ordering only:** rejected because a valid type/API can still create an invalid durable state.
- **Always recycle and sweep during commit:** rejected because latency and write amplification would be unacceptable.
- **Ignore sweep errors after checkpoint:** rejected as an API behavior; the checkpoint remains valid, but the report must surface incomplete reclamation.
- **Stop all reads during maintenance:** rejected because read-only snapshots need only prevent reclamation, not page flush or checkpoint preparation.

## Verification

M2F requires coordinator ordering tests, active-transaction rejection, maintenance reopen, optional recycling, stale-catalog rejection, pinned/dirty deferral, deterministic failure schedules, randomized version-model comparison, serializable conflict coverage, and all workspace quality gates.

## Follow-up work

M3 exposes catalog-backed tables and SQL transactions through the stable `Database` facade. Online fuzzy checkpoints and archival/replication retention may relax the clean boundary only through a superseding protocol with equivalent recovery proofs.

## M3H administration amendment

M3H implements the transactional administration surface specified by
[Governed administration lifecycle v0.1](../architecture/administration-lifecycle-v0.1.md).
The public checkpoint no longer accepts a caller-authored LSN. Bounded heap and
index vacuum precedes the clean ownership/checkpoint/reclamation sequence;
REINDEX uses unpublished build plus atomic catalog-root replacement; and deep
integrity checking composes physical, catalog, tree, heap-reference, free-space,
and WAL-checkpoint validation without mutation.

ANALYZE extends the relational system catalog from version 2 to version 3 with
schema-bound exact statistics. Version-2 decoding remains supported and yields
an empty statistics set. This is an additive pre-V1 persistent-format amendment
and does not weaken any RFC-0027 publication ordering.
