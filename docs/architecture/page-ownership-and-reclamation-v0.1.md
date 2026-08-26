# Page Ownership and Global Reclamation Contract v0.1

Status: implemented pre-V1 contract governed by [RFC-0026](../rfcs/0026-durable-ownership-checkpoints-and-reclamation.md).

## Ownership catalog

`coheryn-catalog` publishes immutable ownership snapshots through the redundant-superblock `catalog_root`. A snapshot contains strictly ordered object descriptors with a nonzero object ID, object kind, stable root, and sorted complete reachable-page set. One physical page cannot belong to two objects, and each object's root must occur in its own mark set.

Publication allocates and initializes a new catalog page, synchronizes it while unreachable, then rotates the next superblock generation. A failed publication may leave an unowned page but cannot replace the previous authoritative catalog. The current format has an explicit single-page capacity bound; exceeding it fails instead of silently omitting ownership. A later catalog B+Tree migration will lift the bound before large schemas are supported.

Transactional tables generate their descriptor from the catalog-listed heap pages plus the deeply validated row-directory node and overflow graph. Ordered indexes expose the equivalent complete B+Tree+ mark set.

## Free-space root

The database allocator stores a sorted free-page snapshot beneath `free_space_root`. Updates rotate the metadata page copy-on-write:

1. write and synchronize a replacement free-space snapshot;
2. publish its root in a new redundant-superblock generation;
3. only then expose a selected free page to the allocator or complete a release.

On reuse, removal from the free set is durable before the selected page is reinitialized and returned. On release, the caller must already have proven the page unreachable. Interrupted operations may leak a page but cannot make one page simultaneously free and owned. Free-space snapshots currently have an explicit one-page bound and fail closed at capacity.

## Bounded global sweep

An ownership catalog maintains a circular sweep cursor. Each pass snapshots the allocation boundary, catalog root, free-space root, and already-free pages. It refuses to operate if its catalog root is stale. Superblocks, active metadata roots, already-free pages, the catalog itself, and every object mark set are protected.

Allocated pages absent from the protected set are release candidates. The buffer pool releases only clean, unpinned frames; pinned or dirty candidates are counted as deferred. The caller must establish a clean outcome checkpoint, flush durable pages, and confirm the MVCC reclamation horizon before invoking the physical sweep.

## Outcome checkpoint and WAL recycling

Clean checkpoints contain the next transaction ID, published commit-sequence watermark, and sorted terminal outcomes. Active transactions prevent creation of this recycling boundary. Restart seeds MVCC state from the newest clean table and applies later records, preserving visibility metadata after older transaction records are removed.

WAL 0.2 stores the absolute logical `base_lsn`. Physical recycling retains the final clean checkpoint at that address rather than renumbering it. Replacement writes and synchronizes a `.next` file, retires the old WAL as `.previous`, publishes `.next`, synchronizes the containing directory, and then removes the prior generation. Opening deterministically completes an interrupted sidecar sequence. Page-LSN comparisons therefore remain monotonic after recycling.

## Required ordering

A complete maintenance boundary is:

1. stop or finish active transactions;
2. vacuum obsolete logical versions below the safe horizon;
3. flush all resulting data and catalog pages under WAL enforcement;
4. write and flush the clean outcome checkpoint;
5. publish its LSN through the redundant database checkpoint superblock;
6. recycle the WAL prefix; and
7. run bounded ownership sweep passes.

Reordering these steps may turn a safe leak into missing recovery or visibility information and is not permitted.
