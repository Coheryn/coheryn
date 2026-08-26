# RFC-0020: Backup and Recovery

- Status: Implemented (pre-V1)
- Target milestone: M3G
- Authors: Coheryn contributors
- Extends: [RFC-0001](0001-coheryn-file-format.md), [RFC-0005](0005-write-ahead-log-and-recovery.md), [RFC-0026](0026-durable-ownership-checkpoints-and-reclamation.md), and [RFC-0027](0027-maintenance-lifecycle-and-crash-hardening.md)

## Summary

Coheryn publishes a live database backup as one checksummed bundle directory
containing the authoritative `.coh` file, its UUID-bound WAL, and a versioned
manifest. Backup uses the existing clean-maintenance boundary: all dirty pages
are synchronized, a clean transaction-outcome checkpoint is appended and
flushed, and that exact LSN is published in the database superblock before
copying begins. Restore validates the complete bundle before publishing a new
database/WAL pair.

## Motivation

Copying the database and WAL independently can combine files from different
durability boundaries. Copying only the database is unsafe whenever its WAL is
still required for transaction outcome reconstruction. A production backup
contract therefore needs one identity, one checkpoint, content checksums, and a
publication protocol that does not advertise a partial backup or restore.

## Backup bundle format

A bundle is a directory with exactly these required members:

```text
<bundle>/
├── manifest.coh
├── database.coh
└── database.coh-wal
```

`manifest.coh` is a fixed 64-byte little-endian record:

| Offset | Size | Field |
|---:|---:|---|
| 0 | 8 | Magic/version `COHBAK01` |
| 8 | 16 | Database UUID |
| 24 | 8 | Clean checkpoint LSN |
| 32 | 8 | Database file length |
| 40 | 8 | WAL file length |
| 48 | 4 | Database CRC32C |
| 52 | 4 | WAL CRC32C |
| 56 | 4 | Reserved, zero in version 1 |
| 60 | 4 | CRC32C of manifest bytes 0 through 59 |

Unknown magic/version values are rejected. Reserved bytes allow compatible
minor extension; readers of version 1 ignore them. A future format that changes
member interpretation must use a new magic/version and an explicit migration.

CRC32C detects accidental corruption and truncation; it is not an authenticity
mechanism. Encrypted or adversarially authenticated backups belong to RFC-0019.

## Backup protocol

`TransactionalRuntime::backup` performs these steps while holding the catalog
serialization guard and a clean transaction-maintenance guard:

1. Reject unfinished or committing transactions and an existing destination.
2. Flush and synchronize every buffered page.
3. Append and durably flush a clean transaction-outcome checkpoint.
4. Publish that checkpoint LSN through the database's alternating superblock.
5. Copy and synchronize the database and WAL into a uniquely named sibling
   staging directory.
6. Stream both copies to obtain lengths and CRC32C values, then write and
   synchronize the manifest.
7. Synchronize the staging directory, rename it to the requested bundle path,
   and synchronize the parent directory.

No transaction may begin while the clean guard is held. Consequently, the
source files cannot advance between checkpoint publication and the end of both
copies. A failure before the final rename leaves the requested bundle path
absent; implementation-owned staging state is removed on ordinary error paths.
The caller must serialize other writers to the destination namespace.

This M3 protocol briefly blocks new transactions. A later online/fuzzy backup
protocol may use a stable MVCC snapshot and retained WAL range, but must produce
the same identity and recovery guarantees before superseding this boundary.

## Restore protocol

Restore is create-only: both the requested database path and its `-wal` sibling
must be absent. It then:

1. Validates manifest length, magic/version, and manifest checksum.
2. Validates both member lengths and streaming checksums.
3. Opens and physically checks the database, verifies its UUID and published
   checkpoint against the manifest, opens the UUID-bound WAL, and verifies that
   the WAL contains the named checkpoint.
4. Copies and synchronizes both members under unique sibling staging names and
   repeats pair validation on the staged bytes.
5. Renames the WAL to its final path first, then renames the database last, and
   synchronizes the parent directory.

Database-path existence is the restore publication marker. If database
publication fails after WAL publication, the implementation removes that new
WAL on the ordinary error path. Restore never overwrites an existing database
or WAL. The returned files are opened normally afterward, so the standard
recovery path remains the sole authority for transaction reconstruction.

## Public and CLI interfaces

The embedded API exposes:

```text
runtime.backup(bundle_directory) -> BackupReport
TransactionalRuntime::restore(bundle_directory, database_path) -> RestoreReport
```

The administration CLI exposes:

```text
coheryn backup <database.coh> <bundle-directory>
coheryn restore <bundle-directory> <database.coh>
```

Reports include the clean checkpoint and copied byte counts where applicable.
Errors preserve whether failure arose from I/O, storage validation, WAL
validation, destination collision, or a violated bundle invariant.

## Invariants

1. A published bundle contains a database and WAL with the same UUID.
2. Its manifest checkpoint equals the database superblock checkpoint and names
   a checkpoint record present in the WAL.
3. Every data page required by the checkpoint is durable before that checkpoint
   is published or copied.
4. A restore is never published from bytes that failed manifest, physical-page,
   WAL-chain, UUID, or checkpoint validation.
5. Existing destination files are never intentionally replaced.
6. Backup and restore require memory bounded independently of database size;
   checksums are streamed in fixed-size chunks.

## Verification

M3G exit coverage includes committed SQL state round-trip through a bundle,
clean-checkpoint agreement, destination collision rejection, required bundle
members, checksum corruption rejection, and absence of destination publication
after validation failure. Workspace formatting, linting, and tests are required.

## Rejected alternatives

- **Copy only the `.coh` file:** rejected because durable transaction outcomes
  may still be represented by the WAL.
- **Publish two unrelated backup files:** rejected because a crash or operator
  race can expose a mismatched pair.
- **Trust file-copy success without a manifest:** rejected because truncation,
  swapped files, and checkpoint mismatch would not be detected before restore.
- **Restore over an existing database:** rejected because rollback and ownership
  semantics are ambiguous; replacement belongs in explicit migration tooling.
- **Require full WAL replay during backup:** rejected because the clean boundary
  already provides a smaller, directly verifiable consistency point.

## Future work

Archived WAL and retention leases enable point-in-time recovery. Snapshot-based
online backup can reduce the clean-boundary pause. Incremental, compressed,
encrypted, remote-streaming, and signed bundles extend this RFC without
weakening create-only publication, identity binding, or pre-publication
validation.
