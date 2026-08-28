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
- RFC-governed canonical F32/F16/I8 vector records, authoritative flat search,
  exact NEON/SSE2 dispatch with scalar fallback, deterministic top-K selection,
  packed immutable generations, snapshot-safe compaction, and compact heap
  references.
- Cataloged immutable HNSW graphs with deterministic multilayer construction,
  bounded `ef_search` traversal, exact source-generation binding, copy-on-write
  rebuild/removal, corruption quarantine, and observable exact fallback.
- Typed bounded CandidateSets with deterministic algebra, explicit score
  channels, borrowing batches, authorization typestate, and security-first
  filtered exact/HNSW selection, plus authorization-certified SQL filters with
  auditable cost evidence and equivalent direct/bounded-batch execution.
- Native versioned Unicode tokenization, field-qualified positional postings,
  phrase/prefix search, and authorization-scoped BM25 CandidateSet production,
  with checksummed immutable persistence, catalog/source binding, atomic rebuild,
  reopen validation, corruption quarantine, and authoritative text fallback.
- Authorization-first native hybrid text/vector retrieval with normalized
  weighted reciprocal-rank fusion, stable row ties, retained producer evidence,
  observable full-text/HNSW fallback, and bounded authorization-required
  `SEARCH HYBRID` SQL with filter-aware structured/semantic-first planning and
  deterministic safety evidence in `EXPLAIN`.
- Durable versioned model and prompt identities with SHA-256 binding,
  provider-neutral schemas, embedding-space compatibility metadata, and
  secret-reference-only provider configuration in catalog format 7.
- Provider-neutral governed inference with process-local adapter attachment,
  exact executed-model verification, explicit remote-egress authorization,
  external secret resolution, cooperative cancellation, and enforced latency,
  cost, input, and output budgets.
- Durable AI-generated value control state binding exact source versions and
  hashes, model/prompt/parameter identities, output validation, and generation
  time, with enforced transitions, cycle rejection, and transitive dependency
  invalidation in catalog format 8.
- Transactionally durable asynchronous inference obligations whose source
  writes, job rows, and idempotency keys commit or abort together, with bounded
  retry schedules, expiring epoch-fenced leases, restart reclamation, and exact
  dependency validation in catalog format 9.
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
- [Authoritative vector-storage decision](docs/rfcs/0008-vector-storage.md)
- [Vector storage format](docs/architecture/vector-storage-v0.1.md)
- [Native HNSW decision](docs/rfcs/0009-hnsw.md)
- [HNSW graph format](docs/architecture/hnsw-format-v0.1.md)
- [CandidateSet decision](docs/rfcs/0011-candidate-set.md)
- [CandidateSet contract](docs/architecture/candidate-set-v0.1.md)
- [Native full-text decision](docs/rfcs/0021-full-text-search.md)
- [Full-text semantic contract](docs/architecture/full-text-v0.1.md)
- [Native hybrid retrieval decision](docs/rfcs/0022-hybrid-retrieval.md)
- [Hybrid retrieval contract](docs/architecture/hybrid-retrieval-v0.1.md)
- [Model and provider identity decision](docs/rfcs/0014-model-objects-and-providers.md)
- [Prompt identity decision](docs/rfcs/0015-prompt-objects.md)
- [AI catalog identity format](docs/architecture/ai-catalog-v0.1.md)
- [Governed inference contract](docs/architecture/ai-inference-v0.1.md)
- [AI-generated value decision](docs/rfcs/0012-ai-value-model.md)
- [AI-generated value metadata format](docs/architecture/ai-generated-values-v0.1.md)
- [AI consistency decision](docs/rfcs/0013-ai-consistency.md)
- [Durable AI job queue format](docs/architecture/ai-job-queue-v0.1.md)
- [Contributing](CONTRIBUTING.md)
- [Security policy](SECURITY.md)

## License

Coheryn is licensed under the Apache License, Version 2.0. Contributions are subject to the project contribution policy.
