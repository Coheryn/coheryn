# RFC-0021: Native Full-Text Search

- Status: Accepted; durable lifecycle implemented (pre-V1)
- Authors: Coheryn Contributors
- Created: 2026-08-27
- Architecture: sections 14, 16, 17, 49, 50, and 65.2
- Depends on: RFC-0011
- Supersedes: none

## Summary

Coheryn owns a deterministic full-text pipeline comprising a versioned
tokenizer, field-qualified term dictionary, positional postings, document
lengths, authorized-scope statistics, and BM25 CandidateSet production. Source
text remains transactional truth; every full-text index is rebuildable derived
state.

## Motivation

Delegating text search would split transaction visibility, authorization,
ranking semantics, integrity checking, and query planning across incompatible
systems. A native boundary is required so structured, text, vector, temporal,
and memory producers can compose through RFC-0011 without leaking rejected
content into a scorer.

## Decision

### Tokenization

Every indexed field and query names a tokenizer version. Version 1 performs
Unicode-aware alphanumeric tokenization: maximal `char::is_alphanumeric` runs
are lowercased with Unicode lowercase mapping; punctuation and whitespace are
separators. Positions are zero-based token ordinals before query-term
deduplication. Empty terms are never emitted.

Tokenizer identity and version are semantic index metadata. An index and query
MUST use the same version. Changing normalization, boundaries, stop words,
stemming, or language behavior requires a new version/identity and rebuild.

### Dictionary and postings

Terms are keyed by `(FieldId, UTF-8 term)` in bytewise canonical order.
Postings are strictly ordered by `RowId`; positions within a posting are
strictly increasing. Each posting derives term frequency from its position
count. Document lengths count emitted tokens per field. Duplicate document IDs
or duplicate field IDs within a document are rejected.

The initial index is immutable after deterministic construction. Authored
document and field order MUST NOT affect dictionary, posting, or result order.
All text, token, document, term, and position counts have explicit bounds.

### Retrieval and BM25

Token search uses OR semantics across unique query terms. Phrase search requires
consecutive positions in query order. Prefix search expands canonical terms in
one field under a fixed expansion bound. Fields never match implicitly across
field IDs.

BM25 uses:

```text
idf = ln(1 + (N - df + 0.5) / (df + 0.5))
score = Σ idf × tf × (k1 + 1) / (tf + k1 × (1 - b + b × dl / avgdl))
```

`k1` MUST be finite and positive; `b` MUST be finite in `[0, 1]`. Because
CandidateSet channels are lower-is-better, score channel 2 stores negative BM25.
Equal scores break ties by stable row identity.

### Authorization ordering

Scored retrieval accepts only `AuthorizedCandidateSet<RowId>`. `N`, `df`, and
average document length are computed from authorized documents only. Rejected
documents MUST NOT enter term-frequency evaluation, phrase matching, BM25
statistics, scoring, result evidence, prompts, model calls, remote calls, or
shared caches. Results inherit authorized evidence and policy generation
semantics, add full-text evidence, and remain ordinary CandidateSets for later
explicit composition.

## Invariants

1. Tokenization is deterministic for one version and bounded input.
2. Dictionary keys, postings, and positions are canonical and duplicate-free.
3. Source text is authoritative; full-text state is always rebuildable.
4. Full-text scores are finite, channel-qualified, and lower-is-better.
5. Only authorization-certified row identities may enter retrieval.
6. BM25 corpus statistics and scoring exclude unauthorized documents.
7. Phrase and prefix behavior is field-local and deterministic.

## Compatibility and migration

M4J defined the semantic contract. M4K adds full-text segment format 0.1 as a
checksummed canonical `COFT` image stored in immutable `COFP` pages. Catalog
version 6 adds a stable full-text object identity, source table/column/schema,
tokenizer version, build generation, exact applied commit sequence, root, state,
and complete page ownership. Catalog versions 2 through 5 remain readable.

A segment is eligible only when its catalog metadata, embedded metadata,
ownership graph, tokenizer, schema version, and query snapshot's visible commit
sequence all agree. Older and later snapshots use an authoritative source-text
scan. Rebuild preserves object identity, advances generation, and publishes new
pages and metadata through one copy-on-write catalog root switch. Missing,
non-current, stale, and corrupt acceleration are observable fallback reasons;
derived corruption does not make source text unavailable. Public Rust APIs and
both persistent formats remain pre-V1.

## Security and failure analysis

Malformed or excessive text, invalid field IDs, duplicate identities, token or
position overflow, excessive prefix expansion, invalid BM25 parameters, and
CandidateSet failures fail closed. Global unauthorized document frequencies
are not reused inside an authorized query scope. Empty authorization performs
no scoring and returns an empty set.
Segment decoding may inspect physically co-located postings, but scoring and
statistics remain restricted to the authorization-certified input set.
Checksums, canonical decode, identity/source binding, and complete ownership
validation fail closed. Corrupt full-text pages are quarantined as rebuildable
derived state by search and deep integrity checking.

## Alternatives considered

- **External search service:** rejected because it breaks embedded durability,
  snapshots, authorization ordering, and portable query plans.
- **Global BM25 statistics after result filtering:** rejected because rejected
  content influences scores and may leak corpus information.
- **Locale-dependent lowercasing:** rejected because index results would vary by
  host configuration.
- **Store positive BM25 in CandidateSet:** rejected because it would violate the
  shared lower-is-better channel contract.
- **In-place mutable postings:** rejected because torn multi-page updates would
  complicate snapshot visibility and recovery; immutable generations make the
  catalog root switch the sole publication point.
- **Approximate source fingerprints:** rejected because they cannot prove the
  exact MVCC boundary represented by a derived generation.

## Verification

- Token boundary, Unicode lowercase, punctuation, empty, and limit fixtures.
- Generated document permutations produce identical dictionaries and results.
- Posting order/frequency/position and phrase/prefix fixtures use independent
  reference checks.
- BM25 fixtures compare against the normative formula with deterministic ties.
- Authorization counters prove rejected documents never enter statistics,
  phrase evaluation, or scoring.
- Invalid parameters and every configured resource bound fail deterministically.
- Segment round-trips cover multi-page chains, checksums, canonical rejection,
  catalog version compatibility, reopen, stale snapshots, rebuild, corruption
  quarantine, ownership, deep integrity, drop, and authoritative fallback.

## Follow-up work

RFC-0022 will define hybrid fusion and physical-plan selection across
structured, full-text, exact-vector, and HNSW CandidateSet producers.
