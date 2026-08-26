<p align="center">
  <img src="docs/assets/coheryn-logo.svg" alt="Coheryn" width="520">
</p>

<p align="center">
  <strong>The portable system of record for intelligent applications and persistent AI agents.</strong>
</p>

Coheryn is an open-source, embedded-first, AI-native database engine written in Rust. It is being designed to keep transactional application data, semantic indexes, model-derived values, provenance, and governed agent memory in one portable database.

> [!IMPORTANT]
> Coheryn is under active foundational development and is not yet suitable for production data. Format `0.1` may change through explicit migrations before the V1 compatibility freeze.

## Implemented now

- A native, little-endian `.coh` file format.
- 4, 8, 16, and 32 KiB physical pages with 8 KiB as the default.
- Per-page CRC32C checksums and physical page identity validation.
- Two redundant, generation-numbered superblocks.
- Cross-platform advisory exclusive locking.
- Atomic checkpoint metadata rotation and durable sync.
- Durable physical page allocation with an explicit `PageStore` boundary.
- Bounded concurrent buffer pool with pinning, page latches, dirty tracking, and safe eviction.
- Slotted heap pages with stable logical row IDs, compaction, and typed CRUD.
- Bounds-checked row tuples with schema/MVCC metadata, null bitmaps, and overflow references.
- Validated multi-page overflow-chain encoding for large values.
- Checksummed physiological WAL records with transaction chains and logical segment rollover.
- Group flush durability, checkpoint snapshots, torn-tail repair, and redo/undo recovery analysis.
- WAL-gated page flushing, checksummed page LSNs, physiological redo, and compensation-logged loser undo.
- MVCC transaction IDs and commit sequences, snapshot visibility, first-updater-wins conflicts, and conservative serializable validation.
- Restart-restored visibility watermarks and active-snapshot tracking for safe vacuum boundaries.
- Persistent prefix-compressed B+Tree+ indexes with duplicate keys, overflow keys, bidirectional leaf scans, and balanced copy-on-write structural publication.
- An MVCC-aware durable row directory mapping stable logical row IDs to versioned heap locations.
- WAL-backed transactional heap insert, update, delete, and cross-page relocation with snapshot-visible version chains.
- Bounded incremental vacuum that preserves old snapshots and reuses reclaimed table-owned heap capacity.
- Superblock-published page ownership catalogs, copy-on-write free-space snapshots, and bounded global reclamation.
- Checkpoint-retained transaction outcomes and absolute-LSN WAL prefix recycling with interrupted-replacement recovery.
- A cohesive transactional runtime and ordered clean-maintenance coordinator with deterministic fault schedules.
- Catalog-backed SQL DDL/DML, transactional secondary-index maintenance, existing-table index builds, and cost-selected index joins.
- Checksummed, atomically published database/WAL backup bundles with validated create-only restore.
- Governed checkpoint, bounded vacuum, durable ANALYZE statistics, atomic REINDEX, and deep integrity checking.
- Typed SQL administration statements with autocommit enforcement and stale-index identity protection.
- Deterministic `EXPLAIN` physical-plan diagnostics and transactional `EXPLAIN ANALYZE` measurements.
- Rust lifecycle API and `coheryn` administration CLI.
- Physical integrity scanning and corruption tests.

## Quick start

Install Rust 1.78 or newer, then run:

```bash
cargo run -p coheryn-cli -- create assistant.coh
cargo run -p coheryn-cli -- inspect assistant.coh
cargo run -p coheryn-cli -- check assistant.coh
```

Embedded usage:

```rust
use coheryn::Database;

let database = Database::create("assistant.coh")?;
let metadata = database.metadata()?;
println!("database UUID: {}", metadata.database_uuid);
# Ok::<(), coheryn::CoherynError>(())
```

Transactional storage and coordinated maintenance:

```rust
use coheryn::{MaintenanceOptions, TransactionalRuntime};

let runtime = TransactionalRuntime::create("agent-state.coh")?;
// Create transactional tables with runtime.buffer_pool() and runtime.transactions().
// Publish their ownership descriptors at a clean maintenance boundary:
let report = runtime.maintain(Vec::new(), MaintenanceOptions::default())?;
println!("checkpoint LSN: {}", report.checkpoint_lsn.0);
# Ok::<(), coheryn::RuntimeError>(())
```

## Engineering documents

- [Production architecture](local_resources/architecture_plan.md)
- [Implementation plan](IMPLEMENTATION_PLAN.md)
- [RFC registry and governance](docs/rfcs/README.md)
- [File-format specification](docs/architecture/file-format-v0.1.md)
- [Buffer-manager contract](docs/architecture/buffer-manager.md)
- [Heap and row format](docs/architecture/heap-and-row-format-v0.1.md)
- [WAL format and recovery](docs/architecture/wal-format-v0.1.md)
- [MVCC transactions and recovery integration](docs/architecture/mvcc-transactions-v0.1.md)
- [B+Tree+ and row-directory format](docs/architecture/btree-format-v0.1.md)
- [Transactional heap and vacuum](docs/architecture/transactional-heap-v0.1.md)
- [Page ownership and global reclamation](docs/architecture/page-ownership-and-reclamation-v0.1.md)
- [Transactional maintenance lifecycle](docs/architecture/maintenance-lifecycle-v0.1.md)
- [Governed administration lifecycle](docs/architecture/administration-lifecycle-v0.1.md)
- [EXPLAIN diagnostics contract](docs/architecture/explain-diagnostics-v0.1.md)
- [Core and AI-native type-system decision](docs/rfcs/0007-core-type-system.md)
- [Contributing](CONTRIBUTING.md)
- [Security policy](SECURITY.md)

## License

Coheryn is licensed under the Apache License, Version 2.0. Contributions are subject to the project contribution policy.
