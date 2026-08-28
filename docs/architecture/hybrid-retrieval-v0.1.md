# Hybrid retrieval contract v0.1

This specification records the process-local M4L/M4M implementation of
RFC-0022. It adds no persistent database format.

## Stable identities and formula

Rank source 1 is native full-text and rank source 2 is exact-vector/HNSW.
CandidateSet score channel 3 stores negative weighted RRF. Sources are evaluated
in source-ID order, ranks are one-based, weights normalize to sum to one, and
the default rank constant is 60.0.

For normalized source weight `w`, rank `r`, and constant `c`, contribution is
`w / (c + r)`. Contributions for one row are summed in stable source order and
negated. Ascending score followed by `RowId` determines final top-K. Original
BM25 channel 2, vector-distance channel 1, and all evidence bits are retained.
A row returned by only one producer remains eligible.

## Bounds and validation

Final `k` and candidate depth are nonzero, candidate depth is at least `k`, and
both are bounded by `MAX_CANDIDATES`. Source IDs are nonzero and unique. Weights
are finite and nonnegative with a finite positive total. The RRF constant is
finite and positive. Each source list is bounded and duplicate-free. Every
input and output score must be finite; native channel conflicts fail closed.

The implementation canonicalizes source order before floating-point addition,
so source permutation cannot alter score bits. Candidate list rank is semantic,
but identity is the stable tie-break used by every producer before fusion.

## Governed runtime pipeline

The runtime accepts one `AuthorizedCandidateSet<RowId>` and explicit snapshot:

```text
authorized visible rows
  ├─ text column → authorized BM25 rank list ─┐
  └─ vector references → exact/HNSW list ────┤
                                             ↓
                                weighted reciprocal-rank fusion
                                             ↓
                                      stable row top-K
```

A zero text or vector weight disables that producer. Full-text uses its durable
segment only at an exact source commit-sequence boundary; otherwise it reports
missing, non-current, stale, or corrupt fallback and rebuilds from authorized
visible text. Vector retrieval uses HNSW only when its existing source and
authorization proof allows it; otherwise it reports and performs exact fallback.
Vector references are mapped back to every authorized visible source row before
fusion.

Reports retain both governed producer reports when enabled, policy generation,
normalized weights, source counts, contribution count, fused CandidateSet, and
top-K. Empty authorization returns empty producer and fusion work without
accessing rejected semantic values.

## SQL planning and authorization

`SEARCH HYBRID` is placed after the single-table `FROM` clause and before
`WHERE`. Its named options are explicit and canonical: text/vector columns,
text/F32 vector queries, text/vector weights, candidate depth, HNSW search
effort, and RRF constant. A positive literal `LIMIT` supplies final `k`.
Binding rejects joins, aggregation, ordering, offset, non-F32 vector columns,
dimension mismatch, non-finite values, zero total weight, and inconsistent or
over-limit bounds.

The logical shape is:

```text
Project
  HybridSearch(k, producer bounds, weighted RRF)
    Filter (optional structured WHERE)
      CandidateFilter(policy-certified RowId scope)
        TableScan
```

`TransactionalRuntime::prepare_authorized` is the public injection boundary.
It resolves the named table to a stable identity and succeeds only when exactly
one eligible matching scan exists. Structured filtering may only retain a
subset of certified candidates. Direct execution and the governed batch stream
share the same hybrid row executor; physical planning selects batch because
fusion is blocking. An unscoped plan fails with `MissingAuthorizationScope`.
`EXPLAIN` remains non-semantic and reports `authorization=required` alongside
stable column identities, method, bounds, weights, and rank constant.

## Filter-aware physical strategy

`HybridCandidateStrategy` makes candidate-generation order authoritative.
`StructuredFirst` is the conservative default and the mandatory choice when a
structured filter exists. `SemanticFirst` is selected only for the exact
`CandidateFilter -> TableScan` shape, with a certified nonzero policy generation,
no structured predicate, and validated schema-scoped table cardinality showing
that direct use of the certified scope avoids redundant scan work.

Missing statistics do not trigger guessed selectivity; the planner retains
`StructuredFirst`. `HybridPlanningEvidence` records optional certification,
analyzed table rows, and structured-filter presence. `EXPLAIN` renders those
inputs with the selected strategy, so an operator cannot silently change order.
`prepare_physical_authorized` and its caller-statistics variant provide the
public planning boundary while runtime-owned index evidence remains authoritative.

## Verification

- Independent RRF formula and generated source-permutation oracles.
- Missing-source membership and deterministic identity ties.
- Invalid parameters, duplicate sources/identities, overflow, and conflicting
  scores fail closed.
- End-to-end authorized text/vector retrieval proves rejected rows do not enter
  producer work or fused output.
- Producer fallback evidence remains visible through the hybrid report.
- SQL direct/batch results are identical; rejected and structured-filtered rows
  enter neither producer nor fused output.
- Strategy fixtures prove predicate-free semantic-first conformance and the
  unconditional structured-first barrier for authored filters.
