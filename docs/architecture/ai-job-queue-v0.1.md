# Durable AI job queue format v0.1

This specification records the M5D implementation of RFC-0013. It extends the
system catalog to version 9 and stores high-churn obligations in existing MVCC
heap and B+Tree+ formats.

## Catalog descriptor

The singleton `InferenceJobQueueDescriptor` is AI-object tag 5 in the common
128-byte AI header:

| Offset | Size | Field |
|---:|---:|---|
| 0 | 8 | page-free queue `ObjectId` |
| 8 | 1 | AI tag `5` |
| 9 | 7 | reserved zero |
| 16 | 8 | distinct physical ownership `ObjectId` |
| 24 | 8 | transactional-heap directory root page |
| 32 | 8 | idempotency B+Tree+ stable root page |
| 40 | 88 | reserved zero |

The ownership record has kind `AiJobQueue`, uses the heap directory as its
primary root, and contains the complete reachable union of heap and index pages.
Clean maintenance refreshes that union before catalog publication and physical
reclamation.

## Job row schema 1

The queue heap uses the existing typed-row envelope with schema version 1. Its
13 values, in order, are:

| Ordinal | Stored type | Meaning |
|---:|---|---|
| 0 | `UInt64` | generated-value `ObjectId` |
| 1 | 32-byte `Blob` | caller idempotency SHA-256 |
| 2 | 32-byte `Blob` | Coheryn dependency SHA-256 |
| 3 | `UInt64` | lifecycle-state tag |
| 4 | `Text` or `NULL` | current worker identity |
| 5 | `UInt64` | monotonic lease epoch |
| 6 | `UInt64` | lease expiry, Unix microseconds |
| 7 | `UInt64` | issued-attempt count, bounded to `u32` |
| 8 | `UInt64` | maximum attempts, 1–100 |
| 9 | `UInt64` | next eligible attempt, Unix microseconds |
| 10 | `UInt64` | failure tag, zero for absent |
| 11 | `UInt64` | creation time, Unix microseconds |
| 12 | `UInt64` | last transition time, Unix microseconds |

State tags are 1 `PENDING`, 2 `RUNNING`, 3 `SUCCEEDED`, 4
`FAILED_RETRYABLE`, 5 `FAILED_PERMANENT`, 6 `CANCELLED`, and 7 `SUPERSEDED`.
Failure tags are 1 provider unavailable, 2 resource exhausted, 3 invalid data,
4 stale source, 5 budget exceeded, and 6 internal.

The heap row ID is the stable job identity and is not duplicated in the tuple.
The idempotency index key is exactly the 32-byte digest and its covering value
is the row ID encoded as eight little-endian bytes.

## Validation and recovery

Every decoded row validates shape, scalar types, hashes, bounds, timestamps,
worker text, and state-dependent lease/retry/failure coherence. Unknown tags or
schema versions fail closed.

Enqueue writes the heap and index through the caller's transaction. Claims,
renewals, failures, cancellation, supersession, and completion are individual
transactional updates. Restart uses ordinary WAL/MVCC recovery; expired running
rows are reclaimable because lease authority is fully durable and epoch-fenced.

## Current boundary

M5D provides the durable asynchronous obligation and worker lifecycle. Job
success alone does not publish the generated application payload or mark its
RFC-0012 control record `CURRENT`. Atomic result publication and SQL consistency
modes are M5E responsibilities.
