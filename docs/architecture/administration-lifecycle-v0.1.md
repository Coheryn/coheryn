# Governed administration lifecycle v0.1

This specification defines Coheryn's M3H runtime and CLI administration
boundary. Administrative commands compose the same transaction, catalog,
buffer, WAL, and recovery components used by normal execution; they do not
open an unsafe path around durability or MVCC.

## Operations

### Checkpoint

The public transactional checkpoint refreshes object ownership and runs the
RFC-0027 sequence with WAL recycling disabled. Callers never supply an LSN.
The storage-level `checkpoint(lsn)` function remains an internal foundation
primitive and is not exposed by the administration CLI.

### Vacuum

One bounded transaction vacuums every catalog table and compacts its secondary
indexes. Heap scans are capped per table. After commit, clean maintenance
refreshes ownership, optionally recycles the WAL, and performs a separately
bounded global sweep. Zero budgets fail before mutation.

The report separates heap pages/versions, row-directory entries, secondary
index versions, checkpoint publication, WAL recycling, and global page
reclamation. Vacuum never reclaims a version visible to the oldest active
snapshot.

### Analyze

ANALYZE scans every table at one MVCC snapshot while governed DML and catalog
changes are serialized. It collects exact row count, average encoded row width,
NULL count, and distinct non-NULL count for every column. Statistics are bound
to stable table/column identities and the exact schema version.

System-catalog format version 3 appends a bounded statistics section to the
version-2 relational catalog. Version-2 catalogs decode with no statistics and
are upgraded on the next catalog publication. Counts are validated against row
bounds before publication and again on reopen. Empty tables have no average
width. The default physical planner consumes the durable statistics cache;
stale estimates remain advisory and never change query semantics.

### Reindex

REINDEX resolves the current descriptor identity, builds an unpublished
replacement B+Tree from one visible table snapshot, enforces unique-key rules,
flushes the tree, establishes a clean boundary, and atomically switches both
the index descriptor and ownership descriptor to the new root. Failure before
publication leaves the old index authoritative and the replacement reclaimable.

### Deep integrity check

The deep checker is non-mutating. It validates every allocated physical page,
the catalog model, every table row-directory graph, every secondary-index tree
and linked-leaf chain, free/reachable exclusion, visible index-to-heap key
agreement, and presence of the database-published checkpoint in the UUID-bound
WAL. It reports allocated pages not currently named by catalog/free-space state
as reclaimable orphan candidates; copy-on-write publication makes these safe
until governed maintenance reclaims them.

## CLI

```text
coheryn checkpoint <database.coh>
coheryn vacuum <database.coh>
coheryn analyze <database.coh>
coheryn reindex <database.coh> <index-name>
coheryn check --deep <database.coh>
```

Every command opens the transactional runtime and therefore performs normal
WAL recovery and UUID validation first. Existing low-level physical `check`
remains available for a page/superblock-only scan.

## SQL administration

M3I carries administration through the ordinary owned SQL pipeline:

```sql
CHECKPOINT;
VACUUM;
ANALYZE;
REINDEX index_name;
INTEGRITY CHECK;
```

The parser emits explicit administration AST nodes. Binding resolves
`REINDEX` to a stable index identity and records its table schema dependency.
Logical and physical plans retain a typed `AdministrationCommand`; the direct
executor delegates it to the runtime context, while batch execution uses the
same direct command fallback as catalog DDL.

Administration statements use autocommit boundaries and return an empty result
with zero affected rows. `execute_in_transaction` rejects them before invoking
runtime maintenance. A prepared `REINDEX` revalidates both index identity and
name immediately before execution, so dropping and recreating a same-named
index cannot redirect an older plan.

`BACKUP` and `RESTORE` remain runtime/CLI operations because they create or
publish database-level filesystem artifacts rather than operate within one
open database SQL session.

## Invariants

1. Public checkpoint LSNs originate only from a durable clean outcome record.
2. Vacuum uses the MVCC reclamation horizon and bounded work budgets.
3. Statistics never apply across a table identity or schema-version change.
4. Reindex publishes a fully built, synchronized replacement or preserves the
   previous root.
5. Deep integrity checking never repairs or mutates authoritative state.
6. Every administration error preserves its storage, WAL, catalog, transaction,
   or validation source category.
7. SQL administration never runs through a caller-owned transaction, and a
   stale prepared `REINDEX` never targets a replacement object identity.
