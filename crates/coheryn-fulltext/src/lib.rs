//! Deterministic process-local full-text indexing and authorized BM25 retrieval.
//!
//! RFC-0021 keeps source text authoritative. This crate owns tokenizer v1,
//! field-qualified term dictionaries, positional postings, and `CandidateSet`
//! production; it intentionally defines no persistent encoding yet.

use coheryn_candidate::{
    AuthorizedCandidateSet, Candidate, CandidateEvidence, CandidateScore, CandidateSet,
    CandidateSetError, BM25_SCORE_CHANNEL,
};
use coheryn_types::RowId;
use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::fmt;

mod persistence;

pub use persistence::{
    open_full_text_segment, publish_full_text_segment, FullTextBuildMetadata,
    FullTextPersistenceError, FullTextSegment, PublishedFullTextSegment,
    MAX_FULL_TEXT_SEGMENT_BYTES,
};

/// Maximum UTF-8 bytes accepted in one indexed/query field.
pub const MAX_TEXT_BYTES: usize = 16 * 1024 * 1024;
/// Maximum emitted tokens accepted for one field.
pub const MAX_TOKENS_PER_FIELD: usize = 1_048_576;
/// Maximum UTF-8 bytes accepted in one normalized term.
pub const MAX_TERM_BYTES: usize = 1_024;
/// Maximum documents accepted by one process-local index.
pub const MAX_DOCUMENTS: usize = 1_048_576;
/// Maximum fields accepted for one document.
pub const MAX_FIELDS_PER_DOCUMENT: usize = 1_024;
/// Maximum unique field-qualified terms accepted by one index.
pub const MAX_UNIQUE_TERMS: usize = 1_048_576;
/// Maximum total term positions accepted by one index.
pub const MAX_TOTAL_POSITIONS: usize = 16_777_216;
/// Maximum dictionary terms expanded by one prefix query.
pub const MAX_PREFIX_EXPANSIONS: usize = 1_024;

/// Stable nonzero tokenizer semantic version.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TokenizerVersion(u16);

impl TokenizerVersion {
    /// RFC-0021 Unicode alphanumeric tokenizer.
    pub const UNICODE_ALPHANUMERIC_V1: Self = Self(1);

    /// Creates a version, reserving zero for invalid state.
    pub const fn new(value: u16) -> Option<Self> {
        if value == 0 {
            None
        } else {
            Some(Self(value))
        }
    }

    /// Returns the stable integer version.
    pub const fn get(self) -> u16 {
        self.0
    }
}

/// Stable nonzero field identity inside a full-text index.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct FieldId(u64);

impl FieldId {
    /// Creates an identity, reserving zero for invalid state.
    pub const fn new(value: u64) -> Option<Self> {
        if value == 0 {
            None
        } else {
            Some(Self(value))
        }
    }

    /// Returns the integer field identity.
    pub const fn get(self) -> u64 {
        self.0
    }
}

/// One normalized token and its zero-based source token ordinal.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Token {
    /// Normalized UTF-8 term.
    pub term: String,
    /// Token ordinal before any query deduplication.
    pub position: u32,
}

/// Versioned tokenizer extension boundary.
pub trait Tokenizer {
    /// Returns the semantic tokenizer version.
    fn version(&self) -> TokenizerVersion;

    /// Converts bounded source text into canonical ordered tokens.
    ///
    /// # Errors
    ///
    /// Rejects excessive source, term, token, or position sizes.
    fn tokenize(&self, text: &str) -> Result<Vec<Token>, FullTextError>;
}

/// RFC-0021 tokenizer v1.
#[derive(Clone, Copy, Debug, Default)]
pub struct UnicodeAlphanumericTokenizer;

impl Tokenizer for UnicodeAlphanumericTokenizer {
    fn version(&self) -> TokenizerVersion {
        TokenizerVersion::UNICODE_ALPHANUMERIC_V1
    }

    fn tokenize(&self, text: &str) -> Result<Vec<Token>, FullTextError> {
        if text.len() > MAX_TEXT_BYTES {
            return Err(FullTextError::TextTooLarge);
        }
        let mut terms = Vec::new();
        let mut current = String::new();
        for character in text.chars().chain(std::iter::once(' ')) {
            if character.is_alphanumeric() {
                current.extend(character.to_lowercase());
                if current.len() > MAX_TERM_BYTES {
                    return Err(FullTextError::TermTooLarge);
                }
            } else if !current.is_empty() {
                if terms.len() >= MAX_TOKENS_PER_FIELD {
                    return Err(FullTextError::TooManyTokens);
                }
                let position =
                    u32::try_from(terms.len()).map_err(|_| FullTextError::TooManyTokens)?;
                terms.push(Token {
                    term: std::mem::take(&mut current),
                    position,
                });
            }
        }
        Ok(terms)
    }
}

/// One authored field value.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FullTextField {
    /// Stable field identity.
    pub field_id: FieldId,
    /// Transactionally authoritative source text used for this rebuild.
    pub text: String,
}

/// One authored document supplied to deterministic index construction.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FullTextDocument {
    /// Stable table-row identity.
    pub row_id: RowId,
    /// Field values; authored order is not semantically significant.
    pub fields: Vec<FullTextField>,
}

/// Canonical field-qualified dictionary key.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct TermKey {
    field_id: FieldId,
    term: String,
}

impl TermKey {
    /// Returns the field identity.
    pub const fn field_id(&self) -> FieldId {
        self.field_id
    }

    /// Returns the normalized term.
    pub fn term(&self) -> &str {
        &self.term
    }
}

/// One canonical document posting with positional evidence.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Posting {
    row_id: RowId,
    term_frequency: u32,
    positions: Vec<u32>,
}

impl Posting {
    /// Returns the stable document identity.
    pub const fn row_id(&self) -> RowId {
        self.row_id
    }

    /// Returns strictly increasing token positions.
    pub fn positions(&self) -> &[u32] {
        &self.positions
    }

    /// Returns term frequency in this document field.
    pub fn term_frequency(&self) -> u32 {
        self.term_frequency
    }
}

/// Immutable deterministic process-local full-text index.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FullTextIndex {
    tokenizer_version: TokenizerVersion,
    documents: BTreeMap<RowId, BTreeMap<FieldId, u32>>,
    dictionary: BTreeMap<TermKey, Vec<Posting>>,
    total_positions: usize,
}

impl FullTextIndex {
    /// Builds an immutable index from one authoritative source snapshot.
    ///
    /// # Errors
    ///
    /// Rejects duplicate documents/fields, malformed tokenizer output, and all
    /// configured document, term, token, or position bounds.
    pub fn build(
        mut documents: Vec<FullTextDocument>,
        tokenizer: &impl Tokenizer,
    ) -> Result<Self, FullTextError> {
        if documents.len() > MAX_DOCUMENTS {
            return Err(FullTextError::TooManyDocuments);
        }
        documents.sort_by_key(|document| document.row_id);
        if documents
            .windows(2)
            .any(|pair| pair[0].row_id == pair[1].row_id)
        {
            return Err(FullTextError::DuplicateDocument);
        }
        let mut index = Self {
            tokenizer_version: tokenizer.version(),
            documents: BTreeMap::new(),
            dictionary: BTreeMap::new(),
            total_positions: 0,
        };
        for document in documents {
            index.index_document(document, tokenizer)?;
        }
        Ok(index)
    }

    /// Builds using the standard RFC-0021 tokenizer v1.
    ///
    /// # Errors
    ///
    /// Returns the same failures as [`Self::build`].
    pub fn build_v1(documents: Vec<FullTextDocument>) -> Result<Self, FullTextError> {
        Self::build(documents, &UnicodeAlphanumericTokenizer)
    }

    /// Returns tokenizer semantics required for querying/rebuild.
    pub const fn tokenizer_version(&self) -> TokenizerVersion {
        self.tokenizer_version
    }

    /// Returns indexed document count.
    pub fn document_count(&self) -> usize {
        self.documents.len()
    }

    /// Returns field-qualified unique-term count.
    pub fn unique_term_count(&self) -> usize {
        self.dictionary.len()
    }

    /// Returns total retained term positions.
    pub const fn total_positions(&self) -> usize {
        self.total_positions
    }

    /// Iterates the canonical dictionary and postings.
    pub fn terms(&self) -> impl Iterator<Item = (&TermKey, &[Posting])> {
        self.dictionary
            .iter()
            .map(|(term, postings)| (term, postings.as_slice()))
    }

    /// Executes field-local token/phrase/prefix BM25 after authorization.
    ///
    /// # Errors
    ///
    /// Rejects tokenizer mismatch, invalid query/parameters, excessive prefix
    /// expansion, non-finite scoring, or `CandidateSet` conflicts.
    pub fn search_authorized(
        &self,
        tokenizer: &impl Tokenizer,
        query: &FullTextQuery,
        authorized: &AuthorizedCandidateSet<RowId>,
    ) -> Result<FullTextSearchReport, FullTextError> {
        if tokenizer.version() != self.tokenizer_version {
            return Err(FullTextError::TokenizerMismatch);
        }
        query.bm25.validate()?;
        if query.k == 0 {
            return Err(FullTextError::ZeroK);
        }
        let query_tokens = tokenizer.tokenize(&query.text)?;
        let terms = self.resolve_query_terms(query, &query_tokens)?;
        self.score_terms(query, &query_tokens, &terms, authorized)
    }

    /// Executes a query using standard tokenizer v1.
    ///
    /// # Errors
    ///
    /// Returns the same failures as [`Self::search_authorized`].
    pub fn search_v1_authorized(
        &self,
        query: &FullTextQuery,
        authorized: &AuthorizedCandidateSet<RowId>,
    ) -> Result<FullTextSearchReport, FullTextError> {
        self.search_authorized(&UnicodeAlphanumericTokenizer, query, authorized)
    }

    fn index_document(
        &mut self,
        mut document: FullTextDocument,
        tokenizer: &impl Tokenizer,
    ) -> Result<(), FullTextError> {
        if document.fields.len() > MAX_FIELDS_PER_DOCUMENT {
            return Err(FullTextError::TooManyFields);
        }
        document.fields.sort_by_key(|field| field.field_id);
        if document
            .fields
            .windows(2)
            .any(|pair| pair[0].field_id == pair[1].field_id)
        {
            return Err(FullTextError::DuplicateField);
        }
        let mut lengths = BTreeMap::new();
        for field in document.fields {
            let tokens = tokenizer.tokenize(&field.text)?;
            validate_tokens(&tokens)?;
            self.total_positions = self
                .total_positions
                .checked_add(tokens.len())
                .filter(|count| *count <= MAX_TOTAL_POSITIONS)
                .ok_or(FullTextError::TooManyPositions)?;
            let length = u32::try_from(tokens.len()).map_err(|_| FullTextError::TooManyTokens)?;
            lengths.insert(field.field_id, length);
            let mut positions = BTreeMap::<String, Vec<u32>>::new();
            for token in tokens {
                positions
                    .entry(token.term)
                    .or_default()
                    .push(token.position);
            }
            for (term, positions) in positions {
                let key = TermKey {
                    field_id: field.field_id,
                    term,
                };
                if !self.dictionary.contains_key(&key) && self.dictionary.len() >= MAX_UNIQUE_TERMS
                {
                    return Err(FullTextError::TooManyUniqueTerms);
                }
                self.dictionary.entry(key).or_default().push(Posting {
                    row_id: document.row_id,
                    term_frequency: u32::try_from(positions.len())
                        .map_err(|_| FullTextError::TooManyTokens)?,
                    positions,
                });
            }
        }
        self.documents.insert(document.row_id, lengths);
        Ok(())
    }

    fn resolve_query_terms(
        &self,
        query: &FullTextQuery,
        tokens: &[Token],
    ) -> Result<Vec<String>, FullTextError> {
        if query.mode == SearchMode::Prefix {
            if tokens.len() != 1 {
                return Err(FullTextError::InvalidPrefixQuery);
            }
            let Some(prefix) = tokens.first().map(|token| token.term.as_str()) else {
                return Err(FullTextError::InvalidPrefixQuery);
            };
            let mut expanded = Vec::new();
            for key in self.dictionary.keys() {
                if key.field_id == query.field_id && key.term.starts_with(prefix) {
                    if expanded.len() >= MAX_PREFIX_EXPANSIONS {
                        return Err(FullTextError::TooManyPrefixExpansions);
                    }
                    expanded.push(key.term.clone());
                }
            }
            return Ok(expanded);
        }
        Ok(tokens
            .iter()
            .map(|token| token.term.clone())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect())
    }

    fn score_terms(
        &self,
        query: &FullTextQuery,
        query_tokens: &[Token],
        terms: &[String],
        authorized: &AuthorizedCandidateSet<RowId>,
    ) -> Result<FullTextSearchReport, FullTextError> {
        let scope = self.authorized_scope(query.field_id, authorized);
        if scope.document_count == 0 || terms.is_empty() {
            return empty_report(authorized.policy_generation(), scope, terms.len());
        }
        let phrase_matches = if query.mode == SearchMode::Phrase {
            Some(self.phrase_matches(query.field_id, query_tokens, authorized))
        } else {
            None
        };
        let mut scores = BTreeMap::<RowId, f64>::new();
        let mut postings_scored = 0_usize;
        for term in terms {
            let key = TermKey {
                field_id: query.field_id,
                term: term.clone(),
            };
            let Some(postings) = self.dictionary.get(&key) else {
                continue;
            };
            let document_frequency = u32::try_from(
                postings
                    .iter()
                    .filter(|posting| authorized.contains(posting.row_id))
                    .count(),
            )
            .expect("document frequency is bounded during build");
            if document_frequency == 0 {
                continue;
            }
            let idf = bm25_idf(scope.document_count, document_frequency);
            for posting in postings {
                if !authorized.contains(posting.row_id)
                    || phrase_matches
                        .as_ref()
                        .is_some_and(|matches| !matches.contains(&posting.row_id))
                {
                    continue;
                }
                let Some(length) = self.document_length(posting.row_id, query.field_id) else {
                    continue;
                };
                postings_scored = postings_scored.saturating_add(1);
                let contribution = bm25_contribution(
                    idf,
                    posting.term_frequency(),
                    length,
                    scope.average_length,
                    query.bm25,
                );
                *scores.entry(posting.row_id).or_default() += contribution;
            }
        }
        Self::finish_report(
            authorized,
            scope,
            terms.len(),
            postings_scored,
            scores,
            query.k,
        )
    }

    fn authorized_scope(
        &self,
        field_id: FieldId,
        authorized: &AuthorizedCandidateSet<RowId>,
    ) -> AuthorizedScope {
        let mut document_count = 0_u32;
        let mut total_length = 0.0_f64;
        for row_id in authorized.identities() {
            if let Some(length) = self.document_length(row_id, field_id) {
                document_count = document_count.saturating_add(1);
                total_length += f64::from(length);
            }
        }
        AuthorizedScope {
            document_count,
            average_length: if document_count == 0 {
                0.0
            } else {
                total_length / f64::from(document_count)
            },
        }
    }

    fn document_length(&self, row_id: RowId, field_id: FieldId) -> Option<u32> {
        self.documents.get(&row_id)?.get(&field_id).copied()
    }

    fn phrase_matches(
        &self,
        field_id: FieldId,
        query_tokens: &[Token],
        authorized: &AuthorizedCandidateSet<RowId>,
    ) -> BTreeSet<RowId> {
        let Some(first) = query_tokens.first() else {
            return BTreeSet::new();
        };
        let Some(first_postings) = self.dictionary.get(&TermKey {
            field_id,
            term: first.term.clone(),
        }) else {
            return BTreeSet::new();
        };
        first_postings
            .iter()
            .filter(|posting| authorized.contains(posting.row_id))
            .filter(|posting| {
                posting.positions.iter().any(|start| {
                    query_tokens
                        .iter()
                        .enumerate()
                        .skip(1)
                        .all(|(offset, token)| {
                            let offset = u32::try_from(offset)
                                .expect("query token count is bounded during tokenization");
                            let Some(position) = start.checked_add(offset) else {
                                return false;
                            };
                            self.posting(field_id, &token.term, posting.row_id)
                                .is_some_and(|next| next.positions.binary_search(&position).is_ok())
                        })
                })
            })
            .map(|posting| posting.row_id)
            .collect()
    }

    fn posting(&self, field_id: FieldId, term: &str, row_id: RowId) -> Option<&Posting> {
        let postings = self.dictionary.get(&TermKey {
            field_id,
            term: term.to_owned(),
        })?;
        let index = postings
            .binary_search_by_key(&row_id, |posting| posting.row_id)
            .ok()?;
        postings.get(index)
    }

    fn finish_report(
        authorized: &AuthorizedCandidateSet<RowId>,
        scope: AuthorizedScope,
        terms_expanded: usize,
        postings_scored: usize,
        scores: BTreeMap<RowId, f64>,
        k: usize,
    ) -> Result<FullTextSearchReport, FullTextError> {
        let entries = scores
            .into_iter()
            .map(|(row_id, bm25_score)| {
                let inherited = authorized
                    .get(row_id)
                    .expect("scores contain only authorized identities");
                let channel_score = CandidateScore::new(BM25_SCORE_CHANNEL, -bm25_score)?;
                Ok(Candidate {
                    identity: row_id,
                    evidence: inherited.evidence.union(CandidateEvidence::FULL_TEXT),
                    scores: inherited
                        .scores
                        .iter()
                        .copied()
                        .chain(std::iter::once(channel_score))
                        .collect(),
                })
            })
            .collect::<Result<Vec<_>, CandidateSetError>>()?;
        let candidates = CandidateSet::new(entries)?;
        let top_k = candidates.top_k(BM25_SCORE_CHANNEL, k)?;
        Ok(FullTextSearchReport {
            policy_generation: authorized.policy_generation(),
            authorized_documents: usize::try_from(scope.document_count)
                .expect("authorized document count fits usize"),
            average_document_length: scope.average_length,
            terms_expanded,
            postings_scored,
            candidates,
            top_k,
        })
    }
}

fn validate_tokens(tokens: &[Token]) -> Result<(), FullTextError> {
    if tokens.len() > MAX_TOKENS_PER_FIELD {
        return Err(FullTextError::TooManyTokens);
    }
    let mut prior = None;
    for token in tokens {
        if token.term.is_empty() {
            return Err(FullTextError::EmptyTerm);
        }
        if token.term.len() > MAX_TERM_BYTES {
            return Err(FullTextError::TermTooLarge);
        }
        if prior.is_some_and(|position| position >= token.position) {
            return Err(FullTextError::NonCanonicalPositions);
        }
        prior = Some(token.position);
    }
    Ok(())
}

fn bm25_idf(document_count: u32, document_frequency: u32) -> f64 {
    let numerator = f64::from(document_count.saturating_sub(document_frequency)) + 0.5;
    (1.0 + numerator / (f64::from(document_frequency) + 0.5)).ln()
}

fn bm25_contribution(
    idf: f64,
    term_frequency: u32,
    document_length: u32,
    average_length: f64,
    parameters: Bm25Parameters,
) -> f64 {
    let frequency = f64::from(term_frequency);
    let normalized_length = if average_length == 0.0 {
        0.0
    } else {
        f64::from(document_length) / average_length
    };
    idf * frequency * (parameters.k1 + 1.0)
        / (frequency + parameters.k1 * (1.0 - parameters.b + parameters.b * normalized_length))
}

fn empty_report(
    policy_generation: u64,
    scope: AuthorizedScope,
    terms_expanded: usize,
) -> Result<FullTextSearchReport, FullTextError> {
    Ok(FullTextSearchReport {
        policy_generation,
        authorized_documents: usize::try_from(scope.document_count)
            .expect("authorized document count fits usize"),
        average_document_length: scope.average_length,
        terms_expanded,
        postings_scored: 0,
        candidates: CandidateSet::new(Vec::new())?,
        top_k: Vec::new(),
    })
}

#[derive(Clone, Copy)]
struct AuthorizedScope {
    document_count: u32,
    average_length: f64,
}

/// Supported field-local retrieval semantics.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SearchMode {
    /// Match any unique normalized query token.
    Token,
    /// Require normalized tokens at consecutive positions in query order.
    Phrase,
    /// Expand one normalized query token as a dictionary prefix.
    Prefix,
}

/// Validated BM25 tuning parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bm25Parameters {
    /// Term-frequency saturation parameter; finite and positive.
    pub k1: f64,
    /// Document-length normalization parameter; finite in `[0, 1]`.
    pub b: f64,
}

impl Default for Bm25Parameters {
    fn default() -> Self {
        Self { k1: 1.2, b: 0.75 }
    }
}

impl Bm25Parameters {
    fn validate(self) -> Result<(), FullTextError> {
        if !self.k1.is_finite()
            || self.k1 <= 0.0
            || !self.b.is_finite()
            || !(0.0..=1.0).contains(&self.b)
        {
            return Err(FullTextError::InvalidBm25Parameters);
        }
        Ok(())
    }
}

/// One field-local full-text request.
#[derive(Clone, Debug, PartialEq)]
pub struct FullTextQuery {
    /// Stable target field.
    pub field_id: FieldId,
    /// Authored query text.
    pub text: String,
    /// Token, phrase, or prefix behavior.
    pub mode: SearchMode,
    /// Maximum ranked results; must be nonzero.
    pub k: usize,
    /// Explicit BM25 parameters.
    pub bm25: Bm25Parameters,
}

/// Auditable authorized full-text execution result.
#[derive(Clone, Debug, PartialEq)]
pub struct FullTextSearchReport {
    /// Policy generation certifying the input scope.
    pub policy_generation: u64,
    /// Authorized indexed documents carrying the queried field.
    pub authorized_documents: usize,
    /// Authorized-scope average field length.
    pub average_document_length: f64,
    /// Unique query or expanded prefix terms considered.
    pub terms_expanded: usize,
    /// Authorized term/document postings entering BM25.
    pub postings_scored: usize,
    /// Every matching candidate with inherited evidence and negative BM25.
    pub candidates: CandidateSet<RowId>,
    /// At most requested `k`, ordered by BM25 descending then row identity.
    pub top_k: Vec<Candidate<RowId>>,
}

/// Full-text construction or retrieval failure.
#[derive(Clone, Debug, PartialEq)]
pub enum FullTextError {
    /// Source/query text exceeded its byte bound.
    TextTooLarge,
    /// A normalized term exceeded its byte bound.
    TermTooLarge,
    /// A tokenizer emitted an empty term.
    EmptyTerm,
    /// A field emitted too many tokens.
    TooManyTokens,
    /// Index input contained too many documents.
    TooManyDocuments,
    /// One document contained too many fields.
    TooManyFields,
    /// One stable document identity was repeated.
    DuplicateDocument,
    /// One field identity was repeated within a document.
    DuplicateField,
    /// Token positions were not strictly increasing.
    NonCanonicalPositions,
    /// Index retained too many field-qualified terms.
    TooManyUniqueTerms,
    /// Index retained too many positional entries.
    TooManyPositions,
    /// Query tokenizer semantics differ from index construction.
    TokenizerMismatch,
    /// Prefix queries must normalize to exactly one token.
    InvalidPrefixQuery,
    /// Prefix dictionary expansion exceeded its bound.
    TooManyPrefixExpansions,
    /// BM25 parameters were non-finite or outside their valid ranges.
    InvalidBm25Parameters,
    /// Requested result count was zero.
    ZeroK,
    /// Candidate construction, score, or ranking failed.
    Candidate(CandidateSetError),
}

impl fmt::Display for FullTextError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let message = match self {
            Self::TextTooLarge => "full-text input exceeds its byte limit",
            Self::TermTooLarge => "normalized full-text term exceeds its byte limit",
            Self::EmptyTerm => "tokenizer emitted an empty term",
            Self::TooManyTokens => "full-text field contains too many tokens",
            Self::TooManyDocuments => "full-text index contains too many documents",
            Self::TooManyFields => "full-text document contains too many fields",
            Self::DuplicateDocument => "full-text document identity is duplicated",
            Self::DuplicateField => "full-text field identity is duplicated",
            Self::NonCanonicalPositions => "token positions are not strictly increasing",
            Self::TooManyUniqueTerms => "full-text index contains too many unique terms",
            Self::TooManyPositions => "full-text index contains too many positions",
            Self::TokenizerMismatch => "query tokenizer does not match the index",
            Self::InvalidPrefixQuery => "prefix query must contain exactly one token",
            Self::TooManyPrefixExpansions => "prefix query expands too many terms",
            Self::InvalidBm25Parameters => "invalid BM25 parameters",
            Self::ZeroK => "full-text top-K must be nonzero",
            Self::Candidate(error) => return error.fmt(formatter),
        };
        formatter.write_str(message)
    }
}

impl Error for FullTextError {}

impl From<CandidateSetError> for FullTextError {
    fn from(value: CandidateSetError) -> Self {
        Self::Candidate(value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TITLE: FieldId = FieldId(1);
    const BODY: FieldId = FieldId(2);

    fn row(value: u64) -> RowId {
        RowId::new(value).unwrap()
    }

    fn document(row_id: u64, fields: &[(FieldId, &str)]) -> FullTextDocument {
        FullTextDocument {
            row_id: row(row_id),
            fields: fields
                .iter()
                .map(|(field_id, text)| FullTextField {
                    field_id: *field_id,
                    text: (*text).into(),
                })
                .collect(),
        }
    }

    fn authorize(rows: &[u64], generation: u64) -> AuthorizedCandidateSet<RowId> {
        CandidateSet::new(
            rows.iter()
                .map(|value| Candidate::new(row(*value), CandidateEvidence::BTREE))
                .collect(),
        )
        .unwrap()
        .authorize(generation, |_| true)
        .unwrap()
    }

    fn query(field_id: FieldId, text: &str, mode: SearchMode, k: usize) -> FullTextQuery {
        FullTextQuery {
            field_id,
            text: text.into(),
            mode,
            k,
            bm25: Bm25Parameters::default(),
        }
    }

    #[test]
    fn tokenizer_v1_has_stable_unicode_boundaries_and_positions() {
        let tokens = UnicodeAlphanumericTokenizer
            .tokenize("Hello, CAFÉ—東京 42; can't")
            .unwrap();
        assert_eq!(
            tokens,
            vec![
                Token {
                    term: "hello".into(),
                    position: 0,
                },
                Token {
                    term: "café".into(),
                    position: 1,
                },
                Token {
                    term: "東京".into(),
                    position: 2,
                },
                Token {
                    term: "42".into(),
                    position: 3,
                },
                Token {
                    term: "can".into(),
                    position: 4,
                },
                Token {
                    term: "t".into(),
                    position: 5,
                },
            ]
        );
        assert!(UnicodeAlphanumericTokenizer
            .tokenize("---")
            .unwrap()
            .is_empty());
    }

    #[test]
    fn construction_is_order_independent_and_postings_are_canonical() {
        let authored = vec![
            document(2, &[(BODY, "rust database"), (TITLE, "Second")]),
            document(1, &[(TITLE, "First"), (BODY, "rust rust search")]),
        ];
        let mut reversed = authored.clone();
        reversed.reverse();
        for document in &mut reversed {
            document.fields.reverse();
        }
        let left = FullTextIndex::build_v1(authored).unwrap();
        let right = FullTextIndex::build_v1(reversed).unwrap();
        assert_eq!(left, right);
        let (key, postings) = left
            .terms()
            .find(|(key, _)| key.field_id() == BODY && key.term() == "rust")
            .unwrap();
        assert_eq!(key.term(), "rust");
        assert_eq!(
            postings
                .iter()
                .map(|posting| (posting.row_id(), posting.positions().to_vec()))
                .collect::<Vec<_>>(),
            vec![(row(1), vec![0, 1]), (row(2), vec![0])]
        );
    }

    #[test]
    fn generated_document_permutations_preserve_index_and_search_results() {
        let documents: Vec<_> = (1..=32_u64)
            .map(|identity| {
                document(
                    identity,
                    &[
                        (TITLE, if identity % 2 == 0 { "Even" } else { "Odd" }),
                        (
                            BODY,
                            if identity % 3 == 0 {
                                "rust search database"
                            } else {
                                "portable database engine"
                            },
                        ),
                    ],
                )
            })
            .collect();
        let expected_index = FullTextIndex::build_v1(documents.clone()).unwrap();
        let authorized = authorize(&(1..=32_u64).collect::<Vec<_>>(), 19);
        let request = query(BODY, "database rust", SearchMode::Token, 32);
        let expected_search = expected_index
            .search_v1_authorized(&request, &authorized)
            .unwrap();
        for seed in 1..=64_u64 {
            let mut permutation = documents.clone();
            permutation.sort_by_key(|document| {
                document
                    .row_id
                    .get()
                    .wrapping_mul(seed.wrapping_mul(2).wrapping_add(1))
                    .rotate_left(u32::try_from(seed).unwrap() % 63)
            });
            for document in &mut permutation {
                if document.row_id.get().wrapping_add(seed) % 2 == 0 {
                    document.fields.reverse();
                }
            }
            let actual_index = FullTextIndex::build_v1(permutation).unwrap();
            assert_eq!(actual_index, expected_index, "seed={seed}");
            assert_eq!(
                actual_index
                    .search_v1_authorized(&request, &authorized)
                    .unwrap(),
                expected_search,
                "seed={seed}"
            );
        }
    }

    #[test]
    fn bm25_matches_formula_and_uses_stable_identity_ties() {
        let index = FullTextIndex::build_v1(vec![
            document(1, &[(BODY, "rust rust database")]),
            document(2, &[(BODY, "rust search")]),
            document(3, &[(BODY, "database")]),
        ])
        .unwrap();
        let authorized = authorize(&[1, 2, 3], 7);
        let report = index
            .search_v1_authorized(
                &query(BODY, "rust rust", SearchMode::Token, 10),
                &authorized,
            )
            .unwrap();
        assert_eq!(report.policy_generation, 7);
        assert_eq!(report.authorized_documents, 3);
        assert!((report.average_document_length - 2.0).abs() < f64::EPSILON);
        assert_eq!(report.terms_expanded, 1);
        assert_eq!(report.postings_scored, 2);
        assert_eq!(
            report
                .top_k
                .iter()
                .map(|candidate| candidate.identity)
                .collect::<Vec<_>>(),
            vec![row(1), row(2)]
        );
        let expected = bm25_contribution(bm25_idf(3, 2), 2, 3, 2.0, Bm25Parameters::default());
        assert_eq!(
            report
                .candidates
                .get(row(1))
                .unwrap()
                .score(BM25_SCORE_CHANNEL),
            Some(-expected)
        );

        let tied = FullTextIndex::build_v1(vec![
            document(5, &[(BODY, "same")]),
            document(4, &[(BODY, "same")]),
        ])
        .unwrap()
        .search_v1_authorized(
            &query(BODY, "same", SearchMode::Token, 2),
            &authorize(&[4, 5], 8),
        )
        .unwrap();
        assert_eq!(
            tied.top_k
                .iter()
                .map(|candidate| candidate.identity)
                .collect::<Vec<_>>(),
            vec![row(4), row(5)]
        );
    }

    #[test]
    fn phrase_prefix_and_fields_have_explicit_semantics() {
        let index = FullTextIndex::build_v1(vec![
            document(1, &[(TITLE, "New York"), (BODY, "new york city search")]),
            document(
                2,
                &[(TITLE, "York New"), (BODY, "new amazing york searching")],
            ),
            document(3, &[(TITLE, "Other"), (BODY, "search party")]),
        ])
        .unwrap();
        let authorized = authorize(&[1, 2, 3], 9);
        let phrase = index
            .search_v1_authorized(
                &query(BODY, "new york", SearchMode::Phrase, 10),
                &authorized,
            )
            .unwrap();
        assert_eq!(
            phrase.candidates.identities().collect::<Vec<_>>(),
            vec![row(1)]
        );

        let prefix = index
            .search_v1_authorized(&query(BODY, "sea", SearchMode::Prefix, 10), &authorized)
            .unwrap();
        assert_eq!(prefix.terms_expanded, 2);
        assert_eq!(
            prefix.candidates.identities().collect::<Vec<_>>(),
            vec![row(1), row(2), row(3)]
        );

        let title = index
            .search_v1_authorized(
                &query(TITLE, "new york", SearchMode::Phrase, 10),
                &authorized,
            )
            .unwrap();
        assert_eq!(
            title.candidates.identities().collect::<Vec<_>>(),
            vec![row(1)]
        );
    }

    #[test]
    fn authorization_excludes_documents_from_statistics_and_scoring() {
        let index = FullTextIndex::build_v1(vec![
            document(1, &[(BODY, "rust database")]),
            document(2, &[(BODY, "rust rust rust rust secret")]),
            document(3, &[(BODY, "ordinary text")]),
        ])
        .unwrap();
        let authorized = authorize(&[1, 3], 11);
        let report = index
            .search_v1_authorized(&query(BODY, "rust", SearchMode::Token, 10), &authorized)
            .unwrap();
        assert_eq!(report.authorized_documents, 2);
        assert!((report.average_document_length - 2.0).abs() < f64::EPSILON);
        assert_eq!(report.postings_scored, 1);
        assert_eq!(
            report.candidates.identities().collect::<Vec<_>>(),
            vec![row(1)]
        );
        let candidate = report.candidates.get(row(1)).unwrap();
        assert!(candidate.evidence.contains(
            CandidateEvidence::BTREE
                .union(CandidateEvidence::SECURITY_POLICY)
                .union(CandidateEvidence::FULL_TEXT)
        ));
        let expected = bm25_contribution(bm25_idf(2, 1), 1, 2, 2.0, Bm25Parameters::default());
        assert_eq!(candidate.score(BM25_SCORE_CHANNEL), Some(-expected));
    }

    #[derive(Clone, Copy)]
    struct WrongVersionTokenizer;

    impl Tokenizer for WrongVersionTokenizer {
        fn version(&self) -> TokenizerVersion {
            TokenizerVersion::new(2).unwrap()
        }

        fn tokenize(&self, text: &str) -> Result<Vec<Token>, FullTextError> {
            UnicodeAlphanumericTokenizer.tokenize(text)
        }
    }

    #[derive(Clone, Copy)]
    struct BadPositionTokenizer;

    impl Tokenizer for BadPositionTokenizer {
        fn version(&self) -> TokenizerVersion {
            TokenizerVersion::UNICODE_ALPHANUMERIC_V1
        }

        fn tokenize(&self, _text: &str) -> Result<Vec<Token>, FullTextError> {
            Ok(vec![
                Token {
                    term: "a".into(),
                    position: 0,
                },
                Token {
                    term: "b".into(),
                    position: 0,
                },
            ])
        }
    }

    #[test]
    fn malformed_inputs_and_semantic_mismatches_fail_closed() {
        assert_eq!(
            FullTextIndex::build_v1(vec![document(1, &[(BODY, "a"), (BODY, "b")])]),
            Err(FullTextError::DuplicateField)
        );
        assert_eq!(
            FullTextIndex::build(
                vec![document(1, &[(BODY, "ignored")])],
                &BadPositionTokenizer,
            ),
            Err(FullTextError::NonCanonicalPositions)
        );
        let index = FullTextIndex::build_v1(vec![document(1, &[(BODY, "rust")])]).unwrap();
        let authorized = authorize(&[1], 1);
        assert_eq!(
            index.search_authorized(
                &WrongVersionTokenizer,
                &query(BODY, "rust", SearchMode::Token, 1),
                &authorized,
            ),
            Err(FullTextError::TokenizerMismatch)
        );
        assert_eq!(
            index.search_v1_authorized(
                &query(BODY, "two words", SearchMode::Prefix, 1),
                &authorized,
            ),
            Err(FullTextError::InvalidPrefixQuery)
        );
        let mut invalid = query(BODY, "rust", SearchMode::Token, 1);
        invalid.bm25.b = f64::NAN;
        assert_eq!(
            index.search_v1_authorized(&invalid, &authorized),
            Err(FullTextError::InvalidBm25Parameters)
        );
    }
}
