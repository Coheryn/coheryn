# Coheryn RFC Registry

RFCs define durable formats, transaction semantics, public compatibility boundaries, security ordering, and extension contracts before those decisions are extended further.

## Status lifecycle

`Draft` → `Accepted` → `Implemented` → optionally `Superseded` or `Withdrawn`.

- **Draft** is open for design review and must not be treated as a compatibility promise.
- **Accepted** is approved for implementation.
- **Implemented** has executable coverage and a linked normative specification.
- **Superseded** remains historical context and links to its replacement.
- **Withdrawn** was rejected or abandoned and is never normative.

Pre-V1 persistent contracts may change only through a new or superseding RFC plus explicit migration tooling. Acceptance does not freeze format major `0`; format major `1` freezes at the V1 release candidate.

## Registry

| RFC | Decision | Status |
|---|---|---|
| [RFC-0001](0001-coheryn-file-format.md) | Coheryn file format and redundant roots | Implemented (pre-V1) |
| [RFC-0002](0002-page-format-and-buffer-contract.md) | Physical page format and buffer contract | Implemented (pre-V1) |
| [RFC-0003](0003-heap-storage-and-row-encoding.md) | Heap storage, row encoding, and overflow values | Implemented (pre-V1) |
| [RFC-0004](0004-btree-plus.md) | B+Tree+ ordered indexes and row directory | Implemented (pre-V1) |
| [RFC-0005](0005-write-ahead-log-and-recovery.md) | Physiological WAL and recovery | Implemented (pre-V1) |
| [RFC-0006](0006-mvcc-and-isolation.md) | MVCC, isolation, and reclamation boundaries | Implemented (pre-V1) |
| [RFC-0007](0007-core-type-system.md) | Core and AI-native type system | Accepted; foundation partial |
| [RFC-0008](0008-vector-storage.md) | Authoritative vector storage and references | Accepted; foundation implemented (pre-V1) |
| [RFC-0009](0009-hnsw.md) | Native HNSW derived-index lifecycle | Accepted; construction/traversal implemented (pre-V1) |
| [RFC-0010](0010-query-pipeline-and-execution.md) | Query pipeline and direct/batch execution interfaces | Accepted |
| [RFC-0011](0011-candidate-set.md) | Typed candidate composition and authorization ordering | Accepted; SQL execution implemented (pre-V1) |
| [RFC-0012](0012-ai-value-model.md) | Durable AI-generated value identity and state model | Accepted; metadata foundation implemented (pre-V1) |
| [RFC-0013](0013-ai-consistency.md) | AI consistency and durable inference obligations | Accepted; asynchronous job foundation implemented (pre-V1) |
| [RFC-0014](0014-model-objects-and-providers.md) | Durable model versions and secret-safe provider identities | Accepted; catalog and governed execution implemented (pre-V1) |
| [RFC-0015](0015-prompt-objects.md) | Immutable versioned prompt identities | Accepted; catalog foundation implemented (pre-V1) |
| [RFC-0021](0021-full-text-search.md) | Native full-text tokenization, postings, and BM25 | Accepted; durable lifecycle implemented (pre-V1) |
| [RFC-0022](0022-hybrid-retrieval.md) | Native authorization-safe hybrid retrieval and rank fusion | Accepted; runtime, SQL, and filter-aware planning implemented (pre-V1) |
| [RFC-0020](0020-backup-and-recovery.md) | Backup and recovery | Implemented (pre-V1) |
| [RFC-0025](0025-heap-mvcc-version-chains-and-vacuum.md) | Heap MVCC version chains and incremental vacuum | Implemented (pre-V1) |
| [RFC-0026](0026-durable-ownership-checkpoints-and-reclamation.md) | Durable ownership, outcome checkpoints, and global reclamation | Implemented (pre-V1) |
| [RFC-0027](0027-maintenance-lifecycle-and-crash-hardening.md) | Coordinated maintenance lifecycle and crash hardening | Implemented (pre-V1) |
| [RFC-0028](0028-scalable-system-catalog.md) | Scalable system catalog and runtime table lifecycle | Implemented (pre-V1) |
| [RFC-0029](0029-secondary-index-lifecycle.md) | Secondary-index encoding and runtime lifecycle | Implemented (pre-V1) |
| [RFC-0030](0030-index-build-and-sql-ddl.md) | Existing-table index build and SQL DDL | Implemented (pre-V1) |

## Scheduled decision records

The remaining architecture RFCs are created just before their owning milestone, so design review precedes persistent implementation:

| RFC | Decision | Required before |
|---|---|---|
| RFC-0016 | Provenance | M5 lineage |
| RFC-0017 | Coheryn Memory | M6 agent memory |
| RFC-0018 | Model migration | M5 model migration |
| RFC-0019 | Encryption | M8 encryption architecture |
| RFC-0023 | Serializable isolation | M2 final hardening |
| RFC-0024 | Security policy model | M8 security hardening |

New proposals copy [RFC-0000](0000-template.md), allocate the next unused number, and add a registry entry in the same change.
