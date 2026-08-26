# Transactional Maintenance Lifecycle v0.1

Status: implemented pre-V1 contract governed by [RFC-0027](../rfcs/0027-maintenance-lifecycle-and-crash-hardening.md).

## Runtime boundary

`TransactionalRuntime` owns one `DatabaseFile`, its UUID-bound WAL, WAL-protected buffer pool, transaction manager, and maintenance coordinator. Creation initializes both durable files. Opening selects the authoritative superblock, resolves any interrupted WAL sidecar replacement, performs repeat-history recovery and loser undo, restores transaction outcomes/watermarks, and only then exposes the runtime.

The existing `Database` type remains the lightweight file-format administration API. Its raw `checkpoint(lsn)` method only rotates storage metadata and is not a complete transactional checkpoint. Applications using transactional tables must use `TransactionalRuntime::maintain`.

## Clean-maintenance guard

The transaction manager establishes an exclusive clean-maintenance guard only when no transaction is active or committing. The guard retains the manager-state lock, preventing a concurrent `begin` from crossing the validation/checkpoint window. Existing read-only snapshots therefore also defer a clean checkpoint; future fuzzy checkpoints may relax this only with active-transaction and dirty-page tables.

## Ordered operation

One maintenance call performs:

1. reject a zero reclamation budget;
2. serialize against another maintenance call;
3. acquire the clean-maintenance guard;
4. flush and synchronize all dirty buffer frames;
5. validate and copy-on-write publish the complete ownership catalog;
6. append and flush the terminal outcome checkpoint;
7. publish its LSN through the next redundant database superblock;
8. optionally replace the recyclable WAL prefix while retaining the absolute checkpoint LSN; and
9. sweep a bounded allocation range against the new catalog.

The returned report identifies the checkpoint LSN, catalog root, WAL-recycling decision, and reclamation counts. A sweep failure after checkpoint publication is reported but does not invalidate the clean checkpoint.

## Crash and concurrency verification

Deterministic fault schedules inject failures immediately before and after page write, data synchronization, catalog publication, checkpoint publication, and page release. Every generated database/WAL pair must reopen, pass physical integrity, complete recovery, and restore MVCC state. WAL tests separately cover interrupted `.next`/`.previous` replacement.

A deterministic randomized table model exercises 96 committed and aborted updates, old-snapshot reads, current reads, and horizon-safe vacuum passes. Serializable tests cover stale-read rejection and two-row write-skew prevention. A concurrency test proves transaction start blocks while the clean-maintenance guard is held.

## Current limits

Ownership and free-space snapshots have explicit single-page pre-V1 bounds and return errors at capacity. Maintenance requires a clean transaction boundary rather than an online fuzzy checkpoint. These bounds are intentional and visible; M3 catalog storage will migrate object descriptors to scalable system indexes before large schemas are supported.
