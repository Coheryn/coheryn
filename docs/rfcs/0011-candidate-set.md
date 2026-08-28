# RFC-0011: Typed CandidateSet Composition

- Status: Accepted; implemented through SQL execution (pre-V1)
- Authors: Coheryn Contributors
- Created: 2026-08-27
- Architecture: sections 14, 15, 22, 23, 50, and 54
- Depends on: RFC-0007, RFC-0008, RFC-0009, and RFC-0010
- Supersedes: none

## Summary

Coheryn adopts `CandidateSet<Identity>` as the common bounded representation
between structured, semantic, temporal, security, and memory retrieval
producers. Sets are canonical, deterministic, provenance-bearing, and separate
candidate membership from producer scores. Security-sensitive retrieval
requires an authorization-certified wrapper that cannot be constructed without
executing a policy predicate first.

## Motivation

Relational filters, exact vector search, HNSW, future text indexes, tenant
scopes, and memory validity all produce subsets of stable identities. Ad hoc
vectors or hash sets would lose ordering, duplicate semantics, scoring origin,
authorization state, and resource accounting at every composition boundary.
A shared abstraction is required before hybrid planning can safely combine
these producers.

## Decision

### Identity and canonical representation

`CandidateSet<I>` is generic over a stable, totally ordered, copyable identity.
Initial identities are `RowId` and `VectorReference`. Entries are stored in
strict identity order with no duplicates. Construction sorts and merges
duplicates deterministically, rejects non-finite scores, and is bounded by an
explicit maximum entry count before allocation.

Each entry contains:

- its stable identity;
- a producer-evidence bit set;
- zero or more scores keyed by stable score-channel ID.

Initial producer evidence covers heap scan, B+Tree+, security policy, exact
vector, HNSW, temporal predicate, full text, and memory scope. Unsupported
future evidence bits fail closed at serialized boundaries; M4H CandidateSets
are process-local and have no persistent encoding.

Scores are finite lower-is-better `f64` values. One entry may carry at most one
value per score channel. Repeating the identical bit representation is
idempotent; conflicting values for the same channel are an error. Score fusion
is explicit and weighted. It never silently mixes distances, similarities, or
producer-specific scales.

### Set algebra

Union, intersection, and difference use linear merges over canonical entries:

- union retains every identity and merges non-conflicting evidence/scores;
- intersection retains identities present in both sets and merges evidence and
  scores;
- difference retains the left entry unchanged when its identity is absent from
  the right set.

Results remain strictly ordered. Ranking is a separate operation over an
explicit score channel or weighted fusion policy. Equal scores break ties by
stable identity. Top-K is nonzero and bounded.

### Authorization typestate

An ordinary `CandidateSet<I>` is not proof of authorization. Applying a policy
predicate produces `AuthorizedCandidateSet<I>` carrying a nonzero policy
generation. Sensitive vector, text, memory, prompt, model, remote, or shared-
cache APIs accept only this authorized wrapper.

Authorization executes over candidate metadata before vector distance, text
scoring, prompt construction, model calls, or cache insertion. Mapping an
authorized row set to vector references preserves the policy generation only
when the mapping reads those authorized rows exclusively. Combining authorized
sets requires the same policy generation; a mismatch fails closed.

Storage may validate/decode an immutable container that physically co-locates
authorized and unauthorized records, but unauthorized payloads MUST NOT enter
a semantic metric, scorer, prompt, model, remote call, or shared cache. Until
partitioned/filter-aware HNSW exists, a proper subset authorization scope uses
filtered exact scoring and does not traverse unauthorized HNSW nodes.

### Batching and resource bounds

CandidateSets expose deterministic slices of at most a caller-selected nonzero
batch size. Batch cursors retain only an ordinal and borrow the canonical set;
they do not duplicate entries. Construction, set algebra, score fusion, and
top-K use checked arithmetic and explicit entry limits.

### Retrieval evidence

Execution reports distinguish:

- producer candidate count;
- candidates remaining after authorization and intersection;
- exact versus ANN path;
- indexes and graph generations used;
- records scored, nodes visited, distance evaluations, and fallback reason;
- policy generation that authorized the input.

The optimizer may cost producers and composition order, but it cannot reorder a
semantic scorer ahead of authorization or infer authorization from selectivity.

## Invariants

1. Candidate identities are unique and strictly ordered inside every set.
2. Set algebra is deterministic and preserves non-conflicting evidence.
3. Scores are finite, channel-qualified, and fused only by explicit policy.
4. Sensitive retrieval accepts authorization-certified candidates only.
5. Policy generation mismatch fails closed.
6. Unauthorized candidates are never distance-scored or otherwise semantically
   processed.
7. A filtered ANN plan that cannot navigate without unauthorized vectors falls
   back to authorized exact scoring.

## Compatibility

M4H/M4I CandidateSets are process-local and add no file-format state. Public types
remain pre-V1. A future persistent or wire encoding requires a separate version
and migration/negotiation contract. New producer or score semantics do not
reuse existing identifiers.

## Security and failure analysis

The authorized wrapper is evidence of policy execution, not a replacement for
transaction visibility or catalog type checks. Runtime mapping still resolves
rows at the caller's explicit snapshot and revalidates stored vector
references. Empty authorization produces an empty result without semantic
work. Cancellation and memory budgets remain executor responsibilities. SQL
accepts only `AuthorizedCandidateSet<RowId>` in its logical candidate-filter
node. The physical node records candidate count, policy generation, and its
bounded binary-search method; missing row identity fails closed.

## Alternatives considered

- **Raw vectors of IDs:** rejected because duplicates, ordering, evidence, and
  authorization state become implicit.
- **Hash sets as the public contract:** rejected because iteration and tie order
  are not a portable semantic contract.
- **Boolean `authorized` flag:** rejected because ordinary constructors could
  forge it and policy generation could be lost.
- **Traverse all HNSW nodes then filter results:** rejected because unauthorized
  vectors would enter semantic scoring before policy enforcement.
- **Implicit score normalization:** rejected because producer score meaning is
  model/index specific and must remain inspectable.

## Verification

- Generated set-algebra corpora compare union/intersection/difference with an
  ordered reference model.
- Duplicate, conflicting-score, non-finite, capacity, policy-generation, and
  zero-batch/top-K fixtures fail deterministically.
- Authorization-order fixtures count policy and metric calls and prove no
  rejected candidate is scored.
- Runtime fixtures map authorized visible rows to vector references, force
  filtered exact search for proper subsets, and retain HNSW only for a fully
  authorized compatible space.
- Direct and scan-adjacent bounded-batch SQL CandidateSet consumption produces
  identical ordered rows; runtime coverage exercises the same MVCC snapshot.

## Follow-up work

RFC-0021 adds native full-text producers; RFC-0022 defines hybrid score fusion
and planner selection across structured, text, exact-vector, and HNSW paths.
