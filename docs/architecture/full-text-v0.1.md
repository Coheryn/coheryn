# Full-text semantic contract v0.1

This specification records the M4J semantic core and M4K durable lifecycle of
RFC-0021. It defines deterministic search semantics and persistent format 0.1.

## Tokenizer v1

`UnicodeAlphanumericTokenizer` emits maximal Unicode alphanumeric runs and
lowercases each scalar with Rust's locale-independent Unicode lowercase
mapping. All other characters are boundaries. Positions are zero-based emitted
token ordinals. The tokenizer enforces 16 MiB per input, 1,048,576 tokens per
field, and 1,024 UTF-8 bytes per normalized term.

`TokenizerVersion(1)` identifies these exact semantics. Index build and query
versions must match. Stop-word removal, stemming, language-specific rules, or a
normalization change require another nonzero version and complete rebuild.

## Immutable index model

`FullTextIndex` canonicalizes documents by nonzero `RowId` and fields by
nonzero `FieldId`. Duplicate document or per-document field identities fail.
The field-qualified term dictionary is a `BTreeMap<(FieldId, term), postings>`;
postings are strictly row-ID ordered and positions are strictly increasing.
Term frequency equals position count. Per-document field lengths retain emitted
token counts, including explicit zero-token fields.

The process-local implementation is bounded to:

- 1,048,576 documents;
- 1,024 fields per document;
- 1,048,576 unique field-qualified terms;
- 16,777,216 total positions;
- 1,024 prefix expansions per request.

Construction validates custom tokenizer output independently. Document and
field permutations produce identical index state.

## Retrieval semantics

Queries target exactly one field and use one of:

- token mode: OR across unique normalized terms;
- phrase mode: consecutive positional matches in normalized query order;
- prefix mode: exactly one normalized token expanded against canonical terms.

BM25 parameters require finite `k1 > 0` and finite `0 <= b <= 1`. Corpus size,
document frequency, and average field length are recomputed from indexed rows
present in the supplied `AuthorizedCandidateSet<RowId>`. Unauthorized documents
may be skipped by row identity, but their lengths, positions, frequencies, and
terms never enter statistics, phrase evaluation, or scoring.

Every result inherits its authorized candidate's evidence and scores, adds
`CandidateEvidence::FULL_TEXT`, and stores negative BM25 in stable score channel
2. This preserves the CandidateSet-wide lower-is-better contract. Ranking uses
negative score then `RowId`, so equal BM25 values have portable ordering.

Reports expose policy generation, authorized indexed document count,
authorized-scope average length, expanded term count, authorized postings
scored, every matching CandidateSet entry, and bounded top-K.

## Persistence boundary

Rust memory layout is never a file or wire contract. One generation is encoded
as a canonical little-endian `COFT` version-1 image, bounded to 256 MiB. Its
128-byte header records total length, CRC32C (calculated with the checksum field
zeroed), stable index/table/column identities, schema and tokenizer versions,
build generation, exact applied commit sequence, document count, term count,
and total positions. Reserved bytes must be zero.

Document records are strictly row-ID ordered. Their field-length records are
strictly field-ID ordered. Term records follow field-qualified dictionary byte
order; each carries nonempty UTF-8 term bytes and strictly row-ID ordered
postings. Posting position counts equal term frequency and positions are
strictly increasing within the recorded document-field length. Decode
revalidates all semantic bounds and canonical relationships instead of trusting
header counts.

The image is split across immutable `COFP` version-1 pages of type
`FullTextIndex`. Each 80-byte chain header binds the stable index identity,
contiguous image offset, next page, first/last flags, and exact chunk length.
Normal page CRC32C protects every physical page; the `COFT` checksum protects
the reconstructed logical image. Cycles, discontinuities, wrong page types,
unknown flags, trailing bytes, identity disagreement, and malformed canonical
state are corruption.

## Catalog and runtime lifecycle

System catalog version 6 records each full-text object separately from its
source table: stable object/table/column identity, root, schema/tokenizer
version, monotonic build generation, nonzero applied commit sequence, and
`Current`, `Stale`, or `Failed` state. Its ownership descriptor names the same
root and every chain page in sorted order. Catalog versions 2 through 5 remain
readable without full-text descriptors.

A governed build scans source rows in a serializable transaction, commits that
read boundary, persists an immutable generation, then atomically publishes its
descriptor and complete ownership with a copy-on-write catalog root. Rebuild
retains the stable object identity and increments build generation. Drop removes
only derived metadata and ownership; dropping a table removes dependent
full-text objects as well. Tables with a full-text descriptor reject raw handles
so mutations pass through governed SQL.

Acceleration is valid only when catalog and embedded identities agree, schema
and tokenizer versions agree, ownership exactly matches the opened page chain,
state is current, and `Snapshot.visible_through` exactly equals the applied
commit sequence. A missing descriptor, non-current state, older or later source
snapshot, or corrupt generation produces an explicit fallback reason and builds
the query-local index from authoritative visible source rows. Fallback reads
only authorized row identities. Deep integrity reports valid and corrupt
full-text generations independently because this state is rebuildable.

## Verification

- Unicode, punctuation, numeric, apostrophe, empty, and positional tokenizer
  fixtures define tokenizer v1.
- Sixty-four generated document/field permutations reproduce identical indexes
  and ranked results.
- Independent formula checks cover BM25 term frequency, field length, corpus
  statistics, repeated-query deduplication, and identity tie-breaking.
- Phrase, prefix, and field-isolation fixtures validate dictionary positions.
- Authorization fixtures prove rejected high-frequency content changes neither
  authorized statistics nor scores and contributes zero scored postings.
- Duplicate identities, malformed positions, tokenizer mismatch, invalid prefix
  shapes, invalid BM25 values, and configured limits fail closed.
- Codec fixtures cover logical checksums, multi-page publication/reopen, page
  corruption, catalog v5/v6 compatibility, and metadata round-trips.
- The governed runtime fixture covers missing fallback, reopen, exact source-CSN
  validation, stale fallback, stable-identity rebuild, corruption quarantine,
  deep integrity, derived drop, and dependent table cleanup.
