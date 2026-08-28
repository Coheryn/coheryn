# RFC-0022: Native Hybrid Retrieval

- Status: Accepted; governed runtime, SQL, and filter-aware planning implemented (pre-V1)
- Authors: Coheryn Contributors
- Created: 2026-08-28
- Architecture: sections 14, 15, 17, 49, 50, and 65.2
- Depends on: RFC-0009, RFC-0011, RFC-0021
- Supersedes: none

## Summary

Coheryn treats hybrid retrieval as a governed query-planning operation over
authorization-certified row identities. The initial implementation combines
native full-text and vector rank lists using deterministic weighted reciprocal
rank fusion (RRF), retains every producer's evidence and native score channels,
and exposes acceleration fallback instead of changing logical results.

## Motivation

BM25 scores and vector distances have unrelated scales, distributions, and
directions. Adding their raw values would make ranking depend on corpus and
model calibration that is neither portable nor stable. Filtering after either
semantic producer would also allow rejected content to influence retrieval.
Hybrid execution therefore needs an explicit authorization boundary, a
scale-independent fusion contract, deterministic planning limits, and complete
path evidence.

## Decision

### Security and identity boundary

The governed runtime accepts only `AuthorizedCandidateSet<RowId>`. Full-text
retrieval receives that set directly. Vector references are resolved only from
those visible authorized rows at the caller's MVCC snapshot; rejected rows are
not read for semantic values. Vector results are mapped back to stable source
row identities before fusion. Every input set must carry one nonzero policy
generation, which the result reports.

Authorization and structured filtering precede token statistics, BM25 scoring,
vector metric evaluation, ANN traversal, fusion, top-K, reranking, prompt
construction, model calls, remote calls, and shared-cache insertion.

### Producer planning

M4L supports two ranked semantic producers with stable source identities:

1. native full-text retrieval;
2. exact-vector or governed HNSW retrieval.

The caller specifies final `k`, a candidate depth at least `k`, HNSW
`ef_search`, positive total semantic weight, and a positive finite RRF constant.
Each enabled producer returns at most candidate depth. A zero weight disables
that producer before execution. Both producers operate over the same authorized
row scope and snapshot. Persistent full-text or HNSW damage/staleness uses each
producer's existing observable authoritative fallback; it does not silently
remove the producer from fusion.

### Weighted reciprocal-rank fusion

Weights are finite and nonnegative, contain at least one positive value, and are
normalized by their sum. For source `s`, one-based stable rank `r`, normalized
weight `w_s`, and positive finite constant `c`:

```text
contribution(s, r) = w_s / (c + r)
hybrid_score(d) = -Σ contribution(s, rank_s(d))
```

The negative value is stored in CandidateSet score channel 3 so the shared
lower-is-better contract remains intact. Missing producers contribute zero; a
candidate need not occur in every rank list. Source identities, not authored
input order, determine floating-point addition order. Duplicate source IDs,
duplicate identities within a source, non-finite values, invalid weights,
invalid bounds, and non-finite sums fail closed.

Fusion unions membership, producer/security evidence, and non-conflicting
native score channels. Ranking uses hybrid score ascending and then stable row
identity. Reports expose normalized source weights, input candidate counts,
unique fused count, contribution count, policy generation, producer reports,
and final top-K.

### Planning boundary

M4M extends RFC-0010 with an explicit bounded SQL clause:

```sql
SEARCH HYBRID (
  TEXT_COLUMN = body,
  VECTOR_COLUMN = embedding,
  TEXT_QUERY = 'alpha',
  VECTOR_QUERY = (0.1, 0.1),
  TEXT_WEIGHT = 0.4,
  VECTOR_WEIGHT = 0.6,
  CANDIDATE_DEPTH = 100,
  EF_SEARCH = 128,
  RANK_CONSTANT = 60
)
```

The statement must have one unjoined table and a positive literal `LIMIT`.
Binding resolves stable text/vector column identities, validates an exact F32
query-vector shape, and enforces `LIMIT <= CANDIDATE_DEPTH <= EF_SEARCH` under
the global candidate bound. Explicit vector literals keep query embedding out
of the SQL executor until the governed model lifecycle exists in M5.

`TransactionalRuntime::prepare_authorized` attaches one caller-supplied
`AuthorizedCandidateSet<RowId>` immediately above the unique matching scan.
Structured `WHERE` evaluation narrows that certified scope without rerunning or
weakening authorization. Executing an ordinary hybrid plan without this scope
fails with `MissingAuthorizationScope` before semantic retrieval. Physical
planning selects blocking bounded-batch weighted RRF, accounts both producer
windows, and exposes stable IDs, bounds, weights, method, and
`authorization=required` through deterministic `EXPLAIN`.

### Filter-aware candidate-generation planning

M4N adds two explicit physical strategies without changing hybrid ranking:

- `StructuredFirst` executes the certified relational input and applies every
  structured predicate before either semantic producer.
- `SemanticFirst` may bypass that redundant pre-scan only when the physical
  input is exactly a scan-adjacent certified CandidateFilter, no structured
  predicate exists, and schema-scoped table statistics make the lower-work
  choice comparable.

Unknown statistics, an uncertified plan, a non-adjacent scope, or any `WHERE`
predicate selects `StructuredFirst`. Statistics influence cost selection only;
they never establish authorization or prove a predicate safe to reorder.
Physical evidence records the strategy, certification state, candidate count,
policy generation, analyzed table cardinality, and structured-filter presence.
Direct and batch executors consume the same strategy. Semantic-first passes the
certified set directly to governed retrieval; structured-first narrows that set
from the visible predicate result before retrieval.

## Invariants

1. Authorization precedes both semantic producers and fusion.
2. Only visible authorized `RowId` values enter or leave hybrid retrieval.
3. Native scores retain their independent stable channels and directions.
4. Hybrid rank is independent of raw BM25/vector score magnitudes.
5. Source ordering cannot change results; each producer supplies an already
   deterministic rank list with stable identity tie-breaking.
6. Missing membership in one producer is not exclusion from the other.
7. Derived-index fallback remains observable and logically conservative.
8. All limits, weights, contributions, and scores are bounded and finite.

## Compatibility and migration

M4L/M4M introduce process-local runtime, SQL, and score-channel APIs. They write
no new database pages and change no persistent catalog or segment format.
Public Rust APIs are pre-V1. Changing the formula, rank origin, weight
normalization, tie-breaking, SQL option semantics, or stable source/channel
identities requires a new fusion version.

## Security and failure analysis

An ordinary CandidateSet cannot enter the governed runtime boundary. Empty
authorization performs no token statistics or vector metric evaluation. A
dangling vector reference, source-column mismatch, policy mismatch, conflicting
native score, or invalid fusion parameter fails closed. Full-text fallback
builds only authorized source documents; filtered vector execution evaluates
only authorized references. Reports distinguish full-text and vector fallback
from fusion itself.

## Alternatives considered

- **Raw weighted score sum:** rejected because BM25 and vector distance scales
  are incomparable and change independently.
- **Min-max or z-score normalization:** rejected because candidate-window
  composition changes normalization and makes scores unstable at small depth.
- **Intersection-only fusion:** rejected because strong single-modality results
  would disappear and sparse rank lists would become brittle.
- **Filter after semantic retrieval:** rejected because unauthorized content
  would influence statistics, graph traversal, scores, and ranking.
- **Opaque external reranker:** deferred; it cannot replace a deterministic
  native baseline or bypass model/provenance/security governance.

## Verification

- Formula oracles cover weight normalization, missing producers, and ties.
- Rank-source permutations produce bit-identical canonical output.
- Invalid weights, constants, bounds, duplicates, and score conflicts fail.
- Authorization fixtures prove rejected rows enter neither producer nor fusion.
- Runtime fixtures cover full-text/HNSW acceleration and each observable
  authoritative fallback while retaining the same governed fusion contract.
- SQL fixtures cover binding failures, deterministic costing and `EXPLAIN`,
  missing-authorization failure, structured narrowing, and direct/batch output
  conformance at one snapshot.

## Follow-up work

M5 may add governed text-to-embedding syntax. Later RFCs may add index-backed
structured candidate production, sparse vectors, temporal/memory producers, or
governed reranking using new stable source identities and explicit versions.
