# RFC-0013: AI Consistency and Durable Inference Obligations

- Status: Accepted; durable asynchronous job foundation implemented (pre-V1)
- Authors: Coheryn Contributors
- Created: 2026-08-28
- Architecture: sections 30–32 and 67
- Depends on: RFC-0005, RFC-0006, RFC-0012, RFC-0014, RFC-0015, RFC-0028
- Supersedes: none

## Summary

Coheryn makes asynchronous AI work a transactional database obligation. The
application/source mutation and an idempotent inference job use the same MVCC
transaction, so they become visible together or both disappear. Jobs live in a
catalog-owned transactional heap, survive restart, and move through bounded
retry and fenced lease states. A worker may accept completion only while its
lease is current and the generated value still has the exact dependency
identity captured when the job was enqueued.

This RFC also defines the intended `STRICT`, `ASYNC`, `CURRENT_ONLY`, and
`BOUNDED_STALE` meanings. M5D implements the durable `ASYNC` obligation and
worker-control foundation. SQL consistency clauses and atomic publication of
the application output with its final generated-value state are the next
package; callers must not infer that those surfaces exist from job success.

## Decision

### Consistency modes

- `STRICT`: inference runs outside physical latches; the final transaction
  validates the captured source identity and commits output only if unchanged.
- `ASYNC`: the source mutation and durable job commit in one transaction;
  inference and result publication may occur afterward.
- `CURRENT_ONLY`: a read rejects any requested generated value whose durable
  control state is not `CURRENT`.
- `BOUNDED_STALE`: a read may return a materialized non-current value only when
  its generation time and stale cause satisfy an explicit caller bound.

Absence of an explicit mode does not silently weaken consistency. The SQL and
result-publication interfaces remain deferred until their complete semantics
can be enforced end to end.

### Transactional obligation boundary

The singleton inference queue is an ordinary `TransactionalHeap` with a
transactional B+Tree+ mapping the caller's 32-byte idempotency hash to the job
row identity. `enqueue_inference_job` accepts the caller's existing
`Transaction`; source writes, job heap insertion, and idempotency-index insertion
therefore share commit, abort, WAL, visibility, and first-updater-wins rules.

The idempotency digest must be derived from a stable application operation
identity. Coheryn stores the digest, never an adapter request or secret. A key
may identify at most one retained job. Concurrent duplicate insertion conflicts
through the same transactional index root and cannot publish two committed
obligations.

Every job also stores a Coheryn-derived SHA-256 dependency digest covering the
exact RFC-0012 generated-value contract. This binds the output location, ordered
source locations and versions/hashes, model and optional prompt identities, and
parameter hash. A caller cannot substitute this digest at enqueue time.

### Lifecycle and leasing

The stable states are:

```text
PENDING -> RUNNING -> SUCCEEDED
                    -> FAILED_RETRYABLE -> RUNNING
                    -> FAILED_PERMANENT
                    -> CANCELLED
                    -> SUPERSEDED
```

An eligible claim is one atomic MVCC update. It records a bounded non-secret
worker identifier, increments a monotonic lease epoch and attempt count, and
sets a nonzero expiry. Renewal and all leased transitions require matching job,
worker, epoch, `RUNNING` state, and an unexpired lease. A reclaimed job receives
a new epoch, permanently fencing its former worker.

After process or host failure, no special in-memory recovery record is needed.
An expired `RUNNING` row is eligible for another claim. If its attempt budget is
already exhausted, claim processing makes it `FAILED_PERMANENT`. Retryable
failures persist an absolute next-attempt time; invalid zero durations,
overflowing times, invalid owners, and attempt limits outside 1–100 fail closed.

### Source validation and completion

Completion re-resolves the generated-value identity from the current catalog.
It accepts `SUCCEEDED` only when that value remains `PENDING`, its newly computed
dependency digest equals the job's captured digest, and the worker supplies the
same observed digest. Otherwise the job becomes `SUPERSEDED`; stale work is not
accepted as success. Lease fencing is checked in the same transactional job-row
update.

`SUCCEEDED` in M5D is executor-side durable acknowledgement. It does not by
itself write an application value or transition RFC-0012 metadata to `CURRENT`.
The next consistency package must join output publication, validation evidence,
and terminal generated-value state so a crash cannot expose a false current
value.

### Cancellation and supersession

Cancellation changes a nonterminal job to `CANCELLED` and clears its lease.
Dependency invalidation or replacement may supersede every nonterminal job for
one generated-value identity. Both operations are durable; a previously issued
lease fails its next mutation because state and epoch authorization no longer
match.

## Invariants

1. A committed source mutation cannot lose an obligation enqueued in the same transaction.
2. An aborted source mutation exposes neither its job nor its idempotency key.
3. One retained idempotency hash identifies at most one job.
4. Only the current unexpired lease epoch can renew, fail, or complete a running job.
5. Restart does not strand expired work; another worker can reclaim it safely.
6. Attempt budgets and retry schedules are durable and bounded.
7. Dependency disagreement produces `SUPERSEDED`, never `SUCCEEDED`.
8. Job records contain no provider credentials, prompts, source payloads, or model outputs.
9. The queue heap and idempotency index are fully catalog-owned and reclamation-safe.

## Persistence and compatibility

System catalog version 9 adds AI-object tag 5 for the singleton queue. Its
descriptor owns a stable transactional-heap directory root and a stable
idempotency B+Tree+ root through a distinct physical ownership identity. Catalog
version 8 remains readable but refuses queue metadata. Unknown tags, nonzero
reserved bytes, duplicate queues, missing or mismatched ownership, aliased
identities, zero roots, and overlapping roots fail closed.

Job row schema version 1 has 13 ordered fields and uses the existing typed row,
MVCC heap, WAL, and B+Tree+ formats. State/failure tags and every cross-field
lifecycle invariant are validated on read. This is a pre-V1 additive format;
any incompatible row, hash, state, or lease change requires a superseding RFC
and explicit migration.

## Security and failure analysis

Worker names and hashes are metadata and inherit the classification of the
generated value. They may reveal equality or operational identity. Provider
credentials, inputs, outputs, and arbitrary provider error strings are absent.
Authorization and egress checks remain governed by RFC-0014 execution.

A crash before commit exposes neither source change nor job. A crash after
acknowledged commit retains both through ordinary recovery. A crash during
execution leaves an expiring lease. A delayed worker cannot overwrite a
reclaimed job because its epoch is stale. Completion checks catalog dependency
identity again, preventing known invalidated work from being acknowledged.

## Alternatives considered

- An in-memory worker queue was rejected because acknowledged source commits
  could silently lose work on restart.
- Publishing jobs after the source transaction was rejected because the
  process can fail between the two commits.
- Holding a transaction or database latch across inference was rejected because
  provider latency is unbounded and would damage concurrency and recovery.
- Worker identity without an epoch was rejected because an expired worker can
  resume after another worker has reclaimed the job.
- Storing jobs in the copy-on-write system-catalog object list was rejected
  because high-churn work belongs in MVCC heap/index storage.

## Verification

- A fixture mutates source data and enqueues in one transaction, proving abort
  hides both and commit exposes both.
- Duplicate idempotency keys fail without a second visible job.
- Restart after lease expiry reclaims work with a higher epoch; the former
  worker is fenced.
- Retry delay and maximum attempts are durable and enforced.
- Dependency mismatch supersedes rather than succeeds.
- Checkpoint/reopen preserves the exact terminal job record and complete queue
  ownership.
- Codec fixtures round-trip schema version 1 and reject unknown state tags and
  cross-field corruption.

## Follow-up work

M5E implements atomic result publication and the query-facing consistency
modes. RFC-0016 then adds append-oriented provenance; RFC-0018 governs model
shadow migration and promotion.
