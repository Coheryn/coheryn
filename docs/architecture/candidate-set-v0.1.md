# CandidateSet contract v0.1

This specification records the M4H/M4I foundation and M4L hybrid extension of
RFC-0011. CandidateSets are process-local typed retrieval state; they add no
persistent file format.

## Canonical entries

`CandidateSet<I>` accepts a stable `Copy + Ord` identity such as `RowId` or
`VectorReference`. Construction sorts entries by identity, merges duplicates,
and produces a strict duplicate-free order. One set is bounded to 1,048,576
entries, with caller-selected lower construction limits supported.

Each `Candidate<I>` contains:

- its stable identity;
- a `CandidateEvidence` bit set naming heap, B+Tree+, security, exact-vector,
  HNSW, temporal, full-text, or memory-scope producers;
- strictly channel-ordered finite lower-is-better scores.

Score channels have stable nonzero `u64` identities. Channel 1 is the standard
exact/HNSW vector-distance channel. Duplicate identity/channel scores are
idempotent only when their IEEE bit patterns are identical; disagreement is an
error. NaN and infinity are rejected.

## Composition and ranking

Union, intersection, and left difference are linear canonical merges. Union
and intersection merge evidence and non-conflicting score channels. Difference
retains the left entry unchanged. Capacity arithmetic is checked and output
never grows beyond the global bound.

Ranking is independent of identity ordering. Single-channel top-K and explicit
weighted-channel top-K use ascending finite score followed by stable identity.
Candidates missing any requested fusion channel are excluded. Fusion never
normalizes or converts score semantics implicitly.

RFC-0022 weighted reciprocal-rank fusion is a separate explicit operation. Rank
source 1 is full-text, source 2 is exact-vector/HNSW, and score channel 3 stores
negative weighted RRF. Source order is canonicalized, weights normalize to one,
one-based ranks use a positive finite constant, and missing-source membership
remains eligible. Original producer scores and evidence are retained.

`batches(n)` borrows contiguous canonical slices of at most nonzero `n` and
retains only an ordinal into the source set. Concatenating batches therefore
reproduces direct iteration exactly without duplicating entry storage.

## Authorization typestate

`CandidateSet<I>::authorize(policy_generation, predicate)` invokes the policy
in canonical identity order and returns `AuthorizedCandidateSet<I>`. Generation
zero is invalid. Accepted entries gain security-policy evidence; ordinary sets
cannot be passed to sensitive filtered retrieval APIs.

Authorization-certified sets retain their policy generation across
`try_filter_map`, which allows authorized visible `RowId` values to become
`VectorReference` values without reading rejected rows. Union, intersection,
or difference between authorized sets requires equal policy generations.
`try_filter_map_unscored` preserves policy/evidence while intentionally dropping
source-identity scores when several rows can map to one semantic reference.
`retain` narrows a certified set in canonical order while preserving its policy
generation, evidence, and scores; it is the structured-filter narrowing
operation used before SQL hybrid retrieval.

The runtime mapping API resolves only accepted row IDs at the caller's explicit
MVCC snapshot and extracts the selected vector column. Missing/invisible rows,
wrong physical values, or dangling/incompatible vector references fail closed.

## Filter-aware vector execution

`search_authorized_vectors` accepts only an
`AuthorizedCandidateSet<VectorReference>` and records policy generation plus
authorized count in its report.

If authorization covers every record in the compatible vector space, ordinary
HNSW governance applies and valid current graphs may accelerate the query. If
authorization is a proper subset, HNSW is bypassed because navigating through
an unauthorized node would require its vector to enter distance scoring. The
runtime instead:

1. validates the typed query and authoritative segment containers;
2. proves every authorized reference exists in the selected vector space;
3. invokes the exact metric only for authorized references;
4. reports `FilteredScope` and the exact records scored;
5. returns a typed CandidateSet carrying inherited structured/security evidence,
   exact-vector evidence, and channel-1 distance.

Container validation may decode physically co-located records below the
retrieval boundary, but unauthorized values never enter a metric, ANN
traversal, prompt, model, remote call, or shared cache. Empty authorization
performs no distance evaluations and returns an empty result.

## SQL planning and execution

`LogicalOperator::CandidateFilter` accepts only an
`AuthorizedCandidateSet<RowId>`, so an ordinary producer set cannot be inserted
at the SQL security boundary. Normalization preserves this node and its policy
generation. Physical lowering selects allocation-free binary-search membership
over the canonical identities and carries auditable `CandidateCostEvidence`:
authorized candidate count and nonzero policy generation. `EXPLAIN` renders all
three values.

`TransactionalRuntime::prepare_authorized` installs the certified set directly
above exactly one matching table scan. `HybridSearch` consumes that scope after
an optional structured filter, and execution fails closed when the scope is
missing. This prevents ordinary SQL preparation from implying authorization.

Costing bounds output cardinality by the authorized set size and charges one
logarithmic membership probe per estimated input row. Direct execution retains
only matching stable row identities. The bounded-batch path fuses a
scan-adjacent candidate filter with the resumable table cursor, emits no
unauthorized row, and retains only cursor plus canonical-set state. A candidate
filter not directly adjacent to a table scan fails with `MissingRowIdentity`;
it never executes a side-effecting child or guesses identity from projected
values.

## Verification

- 64 generated set pairs compare all algebra operations with `BTreeSet`.
- Duplicate/conflicting/non-finite scores and invalid limits fail closed.
- Weighted and single-channel ties follow stable identity.
- Weighted reciprocal-rank formula, missing-source membership, source-order
  independence, duplicate rejection, and hybrid channel output are covered.
- Policy invocation precedes mapping, and mapping sees accepted identities only.
- Direct iteration and bounded batches produce identical entries.
- Runtime coverage proves a proper subset scores only two authorized vectors,
  while complete authorization safely retains HNSW acceleration.
- SQL coverage proves direct and one-row bounded-batch execution return the
  same authorized rows at one runtime snapshot, exposes cost/policy evidence,
  and fails closed when stable row identity is unavailable.
