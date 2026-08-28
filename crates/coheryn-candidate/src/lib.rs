//! Typed, deterministic candidate composition with authorization typestate.

use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::fmt;

/// Maximum entries accepted by one process-local candidate set.
pub const MAX_CANDIDATES: usize = 1_048_576;

/// Stable nonzero score-channel identity.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct ScoreChannelId(u64);

/// Standard exact/HNSW lower-is-better vector-distance score channel.
pub const VECTOR_DISTANCE_CHANNEL: ScoreChannelId = ScoreChannelId(1);
/// Standard lower-is-better negative-BM25 full-text score channel.
pub const BM25_SCORE_CHANNEL: ScoreChannelId = ScoreChannelId(2);
/// Standard lower-is-better negative weighted-RRF hybrid score channel.
pub const HYBRID_RRF_SCORE_CHANNEL: ScoreChannelId = ScoreChannelId(3);

/// Stable nonzero hybrid rank-source identity.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct RankSourceId(u64);

/// Native full-text hybrid rank source.
pub const FULL_TEXT_RANK_SOURCE: RankSourceId = RankSourceId(1);
/// Exact-vector or HNSW hybrid rank source.
pub const VECTOR_RANK_SOURCE: RankSourceId = RankSourceId(2);

impl RankSourceId {
    /// Creates a rank source, reserving zero for invalid state.
    pub const fn new(value: u64) -> Option<Self> {
        if value == 0 {
            None
        } else {
            Some(Self(value))
        }
    }

    /// Returns the integer source identity.
    pub const fn get(self) -> u64 {
        self.0
    }
}

impl ScoreChannelId {
    /// Creates a score channel, reserving zero for invalid state.
    pub const fn new(value: u64) -> Option<Self> {
        if value == 0 {
            None
        } else {
            Some(Self(value))
        }
    }

    /// Returns the integer channel identity.
    pub const fn get(self) -> u64 {
        self.0
    }
}

/// Bit set identifying producers that contributed one candidate.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct CandidateEvidence(u16);

impl CandidateEvidence {
    /// Authoritative heap/table scan evidence.
    pub const HEAP_SCAN: Self = Self(1 << 0);
    /// Ordered B+Tree+ lookup evidence.
    pub const BTREE: Self = Self(1 << 1);
    /// Authorization-policy acceptance evidence.
    pub const SECURITY_POLICY: Self = Self(1 << 2);
    /// Authoritative exact-vector producer evidence.
    pub const EXACT_VECTOR: Self = Self(1 << 3);
    /// Derived HNSW producer evidence.
    pub const HNSW: Self = Self(1 << 4);
    /// Temporal predicate evidence.
    pub const TEMPORAL: Self = Self(1 << 5);
    /// Full-text producer evidence.
    pub const FULL_TEXT: Self = Self(1 << 6);
    /// Governed memory-scope evidence.
    pub const MEMORY_SCOPE: Self = Self(1 << 7);

    /// Returns an empty evidence set.
    pub const fn empty() -> Self {
        Self(0)
    }

    /// Returns whether all requested evidence bits are present.
    pub const fn contains(self, evidence: Self) -> bool {
        self.0 & evidence.0 == evidence.0
    }

    /// Returns the union of two evidence sets.
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

/// One finite lower-is-better score from a stable producer channel.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CandidateScore {
    /// Stable score semantic/channel identity.
    pub channel: ScoreChannelId,
    /// Finite lower-is-better value.
    pub value: f64,
}

impl CandidateScore {
    /// Creates one finite channel-qualified score.
    ///
    /// # Errors
    ///
    /// Rejects NaN and positive/negative infinity.
    pub fn new(channel: ScoreChannelId, value: f64) -> Result<Self, CandidateSetError> {
        if !value.is_finite() {
            return Err(CandidateSetError::NonFiniteScore);
        }
        Ok(Self { channel, value })
    }
}

/// One identity plus producer evidence and independently qualified scores.
#[derive(Clone, Debug, PartialEq)]
pub struct Candidate<I> {
    /// Stable candidate identity.
    pub identity: I,
    /// Producers and policies contributing membership.
    pub evidence: CandidateEvidence,
    /// Strictly channel-ordered score contributions.
    pub scores: Vec<CandidateScore>,
}

impl<I> Candidate<I> {
    /// Creates one unscored candidate.
    pub const fn new(identity: I, evidence: CandidateEvidence) -> Self {
        Self {
            identity,
            evidence,
            scores: Vec::new(),
        }
    }

    /// Appends a score before canonical `CandidateSet` construction.
    #[must_use]
    pub fn with_score(mut self, score: CandidateScore) -> Self {
        self.scores.push(score);
        self
    }

    /// Returns the score for one stable channel.
    pub fn score(&self, channel: ScoreChannelId) -> Option<f64> {
        self.scores
            .binary_search_by_key(&channel, |score| score.channel)
            .ok()
            .and_then(|index| self.scores.get(index))
            .map(|score| score.value)
    }
}

/// Canonical process-local candidates in strict identity order.
#[derive(Clone, Debug, PartialEq)]
pub struct CandidateSet<I> {
    entries: Vec<Candidate<I>>,
}

impl<I: Copy + Ord> CandidateSet<I> {
    /// Canonicalizes candidates under the global entry bound.
    ///
    /// # Errors
    ///
    /// Rejects excessive input, non-finite scores, or conflicting duplicate
    /// scores for one identity/channel.
    pub fn new(entries: Vec<Candidate<I>>) -> Result<Self, CandidateSetError> {
        Self::with_limit(entries, MAX_CANDIDATES)
    }

    /// Canonicalizes candidates under a caller-selected nonzero entry bound.
    ///
    /// # Errors
    ///
    /// Rejects zero/excessive limits, excessive input, non-finite scores, or
    /// conflicting duplicate scores for one identity/channel.
    pub fn with_limit(
        mut entries: Vec<Candidate<I>>,
        limit: usize,
    ) -> Result<Self, CandidateSetError> {
        validate_limit(limit)?;
        if entries.len() > limit {
            return Err(CandidateSetError::CapacityExceeded);
        }
        for entry in &mut entries {
            canonicalize_scores(&mut entry.scores)?;
        }
        entries.sort_by_key(|entry| entry.identity);
        let mut canonical: Vec<Candidate<I>> = Vec::with_capacity(entries.len());
        for entry in entries {
            if let Some(prior) = canonical.last_mut() {
                if prior.identity == entry.identity {
                    merge_candidate(prior, &entry)?;
                    continue;
                }
            }
            canonical.push(entry);
        }
        Ok(Self { entries: canonical })
    }

    /// Returns the canonical entries.
    pub fn entries(&self) -> &[Candidate<I>] {
        &self.entries
    }

    /// Returns candidate count.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns whether no candidates remain.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Iterates stable identities in canonical order.
    pub fn identities(&self) -> impl Iterator<Item = I> + '_ {
        self.entries.iter().map(|entry| entry.identity)
    }

    /// Returns the candidate for one identity.
    pub fn get(&self, identity: I) -> Option<&Candidate<I>> {
        self.entries
            .binary_search_by_key(&identity, |entry| entry.identity)
            .ok()
            .and_then(|index| self.entries.get(index))
    }

    /// Computes deterministic union with evidence/score merging.
    ///
    /// # Errors
    ///
    /// Rejects conflicting scores or a result beyond the global bound.
    pub fn union(&self, other: &Self) -> Result<Self, CandidateSetError> {
        merge_sets(self, other, SetOperation::Union)
    }

    /// Computes deterministic intersection with evidence/score merging.
    ///
    /// # Errors
    ///
    /// Rejects conflicting scores.
    pub fn intersection(&self, other: &Self) -> Result<Self, CandidateSetError> {
        merge_sets(self, other, SetOperation::Intersection)
    }

    /// Computes deterministic left difference without changing retained entries.
    ///
    /// # Errors
    ///
    /// Returns an error only if a future result violates global bounds.
    pub fn difference(&self, other: &Self) -> Result<Self, CandidateSetError> {
        merge_sets(self, other, SetOperation::Difference)
    }

    /// Filters candidates through one policy before sensitive retrieval.
    ///
    /// The predicate runs in canonical identity order. Accepted candidates gain
    /// security-policy evidence and the result records the policy generation.
    ///
    /// # Errors
    ///
    /// Rejects policy generation zero.
    pub fn authorize(
        &self,
        policy_generation: u64,
        mut predicate: impl FnMut(&Candidate<I>) -> bool,
    ) -> Result<AuthorizedCandidateSet<I>, CandidateSetError> {
        if policy_generation == 0 {
            return Err(CandidateSetError::InvalidPolicyGeneration);
        }
        let entries = self
            .entries
            .iter()
            .filter(|entry| predicate(entry))
            .cloned()
            .map(|mut entry| {
                entry.evidence = entry.evidence.union(CandidateEvidence::SECURITY_POLICY);
                entry
            })
            .collect();
        Ok(AuthorizedCandidateSet {
            candidates: Self { entries },
            policy_generation,
        })
    }

    /// Creates a borrowing deterministic batch cursor.
    ///
    /// # Errors
    ///
    /// Rejects batch size zero.
    pub fn batches(&self, batch_size: usize) -> Result<CandidateBatches<'_, I>, CandidateSetError> {
        if batch_size == 0 {
            return Err(CandidateSetError::ZeroBatchSize);
        }
        Ok(CandidateBatches {
            remaining: &self.entries,
            batch_size,
        })
    }

    /// Ranks candidates carrying one channel and returns at most nonzero `k`.
    ///
    /// # Errors
    ///
    /// Rejects zero `k`.
    pub fn top_k(
        &self,
        channel: ScoreChannelId,
        k: usize,
    ) -> Result<Vec<Candidate<I>>, CandidateSetError> {
        if k == 0 {
            return Err(CandidateSetError::ZeroK);
        }
        let mut ranked: Vec<_> = self
            .entries
            .iter()
            .filter_map(|entry| entry.score(channel).map(|score| (score, entry.clone())))
            .collect();
        ranked.sort_by(|left, right| {
            left.0
                .total_cmp(&right.0)
                .then_with(|| left.1.identity.cmp(&right.1.identity))
        });
        ranked.truncate(k.min(ranked.len()));
        Ok(ranked.into_iter().map(|(_, entry)| entry).collect())
    }

    /// Ranks candidates by an explicit weighted sum of score channels.
    ///
    /// Candidates missing any requested channel are excluded. Equal fused
    /// scores break ties by stable identity.
    ///
    /// # Errors
    ///
    /// Rejects zero `k`, empty fusion, non-finite weights, or non-finite sums.
    pub fn top_k_weighted(
        &self,
        weights: &[(ScoreChannelId, f64)],
        k: usize,
    ) -> Result<Vec<Candidate<I>>, CandidateSetError> {
        if k == 0 {
            return Err(CandidateSetError::ZeroK);
        }
        if weights.is_empty() {
            return Err(CandidateSetError::EmptyScoreFusion);
        }
        if weights.iter().any(|(_, weight)| !weight.is_finite()) {
            return Err(CandidateSetError::NonFiniteWeight);
        }
        let mut ranked = Vec::new();
        for entry in &self.entries {
            let mut fused = 0.0_f64;
            let mut complete = true;
            for (channel, weight) in weights {
                let Some(score) = entry.score(*channel) else {
                    complete = false;
                    break;
                };
                fused += score * weight;
            }
            if complete {
                if !fused.is_finite() {
                    return Err(CandidateSetError::NonFiniteScore);
                }
                ranked.push((fused, entry.clone()));
            }
        }
        ranked.sort_by(|left, right| {
            left.0
                .total_cmp(&right.0)
                .then_with(|| left.1.identity.cmp(&right.1.identity))
        });
        ranked.truncate(k.min(ranked.len()));
        Ok(ranked.into_iter().map(|(_, entry)| entry).collect())
    }
}

/// One ranked producer input to weighted reciprocal-rank fusion.
#[derive(Clone, Copy, Debug)]
pub struct RankedCandidateSource<'a, I> {
    /// Stable source identity controlling evaluation order.
    pub source_id: RankSourceId,
    /// Finite nonnegative authored weight.
    pub weight: f64,
    /// Candidates in semantic rank order, best first.
    pub candidates: &'a [Candidate<I>],
}

/// Auditable contribution summary for one normalized rank source.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RankFusionSourceReport {
    /// Stable source identity.
    pub source_id: RankSourceId,
    /// Weight divided by the positive total authored weight.
    pub normalized_weight: f64,
    /// Ranked candidates supplied by this source.
    pub candidates: usize,
}

/// Deterministic weighted reciprocal-rank fusion result.
#[derive(Clone, Debug, PartialEq)]
pub struct ReciprocalRankFusionReport<I> {
    /// Positive formula constant added to every one-based rank.
    pub rank_constant: f64,
    /// Canonically source-ordered normalized inputs.
    pub sources: Vec<RankFusionSourceReport>,
    /// Source/candidate contributions accumulated.
    pub contributions: usize,
    /// All unique candidates carrying native and hybrid score channels.
    pub candidates: CandidateSet<I>,
    /// At most requested `k`, ordered by hybrid rank then identity.
    pub top_k: Vec<Candidate<I>>,
}

/// Fuses ranked sources using normalized weighted reciprocal rank.
///
/// Source order is canonicalized by stable identity before floating-point
/// addition. Candidates missing from one source remain eligible.
///
/// # Errors
///
/// Rejects invalid bounds, constants or weights, duplicate sources or ranked
/// identities, conflicting native scores, capacity, and non-finite output.
pub fn reciprocal_rank_fusion<I: Copy + Ord>(
    mut sources: Vec<RankedCandidateSource<'_, I>>,
    rank_constant: f64,
    k: usize,
) -> Result<ReciprocalRankFusionReport<I>, CandidateSetError> {
    if k == 0 {
        return Err(CandidateSetError::ZeroK);
    }
    if sources.is_empty() {
        return Err(CandidateSetError::EmptyScoreFusion);
    }
    if !rank_constant.is_finite() || rank_constant <= 0.0 {
        return Err(CandidateSetError::InvalidRankConstant);
    }
    sources.sort_by_key(|source| source.source_id);
    if sources
        .windows(2)
        .any(|pair| pair[0].source_id == pair[1].source_id)
    {
        return Err(CandidateSetError::DuplicateRankSource);
    }
    if sources
        .iter()
        .any(|source| !source.weight.is_finite() || source.weight < 0.0)
    {
        return Err(CandidateSetError::InvalidFusionWeight);
    }
    if sources
        .iter()
        .any(|source| source.candidates.len() > MAX_CANDIDATES)
    {
        return Err(CandidateSetError::CapacityExceeded);
    }
    let total_weight = sources.iter().map(|source| source.weight).sum::<f64>();
    if !total_weight.is_finite() || total_weight <= 0.0 {
        return Err(CandidateSetError::InvalidFusionWeight);
    }
    sources.retain(|source| source.weight > 0.0);

    let mut fused = BTreeMap::<I, (Candidate<I>, f64)>::new();
    let mut source_reports = Vec::with_capacity(sources.len());
    let mut contributions = 0_usize;
    for source in sources {
        let normalized_weight = source.weight / total_weight;
        let mut identities = BTreeSet::new();
        for (ordinal, candidate) in source.candidates.iter().enumerate() {
            if !identities.insert(candidate.identity) {
                return Err(CandidateSetError::DuplicateRankedIdentity);
            }
            let rank = f64::from(
                u32::try_from(ordinal + 1).map_err(|_| CandidateSetError::CapacityExceeded)?,
            );
            let contribution = normalized_weight / (rank_constant + rank);
            if !contribution.is_finite() {
                return Err(CandidateSetError::NonFiniteScore);
            }
            let entry = fused
                .entry(candidate.identity)
                .or_insert_with(|| (Candidate::new(candidate.identity, candidate.evidence), 0.0));
            merge_candidate(&mut entry.0, candidate)?;
            entry.1 += contribution;
            if !entry.1.is_finite() {
                return Err(CandidateSetError::NonFiniteScore);
            }
            contributions = contributions
                .checked_add(1)
                .ok_or(CandidateSetError::CapacityExceeded)?;
        }
        source_reports.push(RankFusionSourceReport {
            source_id: source.source_id,
            normalized_weight,
            candidates: source.candidates.len(),
        });
    }
    let entries = fused
        .into_values()
        .map(|(candidate, score)| {
            Ok(candidate.with_score(CandidateScore::new(HYBRID_RRF_SCORE_CHANNEL, -score)?))
        })
        .collect::<Result<Vec<_>, CandidateSetError>>()?;
    let candidates = CandidateSet::new(entries)?;
    let top_k = candidates.top_k(HYBRID_RRF_SCORE_CHANNEL, k)?;
    Ok(ReciprocalRankFusionReport {
        rank_constant,
        sources: source_reports,
        contributions,
        candidates,
        top_k,
    })
}

/// Authorization-certified candidates accepted by sensitive retrieval APIs.
#[derive(Clone, Debug, PartialEq)]
pub struct AuthorizedCandidateSet<I> {
    candidates: CandidateSet<I>,
    policy_generation: u64,
}

impl<I: Copy + Ord> AuthorizedCandidateSet<I> {
    /// Returns the policy generation that produced this set.
    pub const fn policy_generation(&self) -> u64 {
        self.policy_generation
    }

    /// Returns canonical authorized entries.
    pub fn entries(&self) -> &[Candidate<I>] {
        self.candidates.entries()
    }

    /// Returns authorized candidate count.
    pub fn len(&self) -> usize {
        self.candidates.len()
    }

    /// Returns whether authorization accepted no candidates.
    pub fn is_empty(&self) -> bool {
        self.candidates.is_empty()
    }

    /// Iterates authorized identities in canonical order.
    pub fn identities(&self) -> impl Iterator<Item = I> + '_ {
        self.candidates.identities()
    }

    /// Returns the authorized candidate for one identity.
    pub fn get(&self, identity: I) -> Option<&Candidate<I>> {
        self.candidates.get(identity)
    }

    /// Returns whether one identity is authorized.
    pub fn contains(&self, identity: I) -> bool {
        self.get(identity).is_some()
    }

    /// Retains a policy-certified subset without re-running authorization.
    ///
    /// The predicate is evaluated in canonical identity order. Retained
    /// candidates preserve policy generation, evidence, and scores.
    #[must_use]
    pub fn retain(&self, mut predicate: impl FnMut(&Candidate<I>) -> bool) -> Self {
        Self {
            candidates: CandidateSet {
                entries: self
                    .entries()
                    .iter()
                    .filter(|entry| predicate(entry))
                    .cloned()
                    .collect(),
            },
            policy_generation: self.policy_generation,
        }
    }

    /// Maps only authorized candidates while preserving policy generation.
    ///
    /// Mapping is evaluated in canonical order. `None` omits a source identity;
    /// duplicate output identities merge inherited evidence and scores.
    ///
    /// # Errors
    ///
    /// Separates mapping failures from `CandidateSet` canonicalization failures.
    pub fn try_filter_map<J: Copy + Ord, E>(
        &self,
        mut mapping: impl FnMut(&Candidate<I>) -> Result<Option<J>, E>,
    ) -> Result<AuthorizedCandidateSet<J>, CandidateMapError<E>> {
        let mut entries = Vec::with_capacity(self.len());
        for entry in self.entries() {
            if let Some(identity) = mapping(entry).map_err(CandidateMapError::Mapping)? {
                entries.push(Candidate {
                    identity,
                    evidence: entry.evidence,
                    scores: entry.scores.clone(),
                });
            }
        }
        let candidates = CandidateSet::new(entries).map_err(CandidateMapError::CandidateSet)?;
        Ok(AuthorizedCandidateSet {
            candidates,
            policy_generation: self.policy_generation,
        })
    }

    /// Maps authorized identities while retaining evidence but dropping scores.
    ///
    /// This is appropriate when the destination identity has different score
    /// semantics or several source identities may map to one destination.
    /// Policy generation and all source evidence remain intact.
    ///
    /// # Errors
    ///
    /// Separates mapping failures from destination canonicalization failures.
    pub fn try_filter_map_unscored<J: Copy + Ord, E>(
        &self,
        mut mapping: impl FnMut(&Candidate<I>) -> Result<Option<J>, E>,
    ) -> Result<AuthorizedCandidateSet<J>, CandidateMapError<E>> {
        let mut entries = Vec::with_capacity(self.len());
        for entry in self.entries() {
            if let Some(identity) = mapping(entry).map_err(CandidateMapError::Mapping)? {
                entries.push(Candidate::new(identity, entry.evidence));
            }
        }
        let candidates = CandidateSet::new(entries).map_err(CandidateMapError::CandidateSet)?;
        Ok(AuthorizedCandidateSet {
            candidates,
            policy_generation: self.policy_generation,
        })
    }

    /// Intersects equally authorized sets.
    ///
    /// # Errors
    ///
    /// Rejects policy-generation mismatch or conflicting scores.
    pub fn intersection(&self, other: &Self) -> Result<Self, CandidateSetError> {
        if self.policy_generation != other.policy_generation {
            return Err(CandidateSetError::PolicyGenerationMismatch);
        }
        Ok(Self {
            candidates: self.candidates.intersection(&other.candidates)?,
            policy_generation: self.policy_generation,
        })
    }

    /// Unions equally authorized sets.
    ///
    /// # Errors
    ///
    /// Rejects policy-generation mismatch, conflicting scores, or capacity.
    pub fn union(&self, other: &Self) -> Result<Self, CandidateSetError> {
        self.require_same_policy(other)?;
        Ok(Self {
            candidates: self.candidates.union(&other.candidates)?,
            policy_generation: self.policy_generation,
        })
    }

    /// Computes left difference between equally authorized sets.
    ///
    /// # Errors
    ///
    /// Rejects policy-generation mismatch.
    pub fn difference(&self, other: &Self) -> Result<Self, CandidateSetError> {
        self.require_same_policy(other)?;
        Ok(Self {
            candidates: self.candidates.difference(&other.candidates)?,
            policy_generation: self.policy_generation,
        })
    }

    /// Creates a borrowing deterministic batch cursor.
    ///
    /// # Errors
    ///
    /// Rejects batch size zero.
    pub fn batches(&self, batch_size: usize) -> Result<CandidateBatches<'_, I>, CandidateSetError> {
        self.candidates.batches(batch_size)
    }

    fn require_same_policy(&self, other: &Self) -> Result<(), CandidateSetError> {
        if self.policy_generation == other.policy_generation {
            Ok(())
        } else {
            Err(CandidateSetError::PolicyGenerationMismatch)
        }
    }
}

/// Borrowing fixed-maximum-size candidate batches.
pub struct CandidateBatches<'a, I> {
    remaining: &'a [Candidate<I>],
    batch_size: usize,
}

impl<'a, I> Iterator for CandidateBatches<'a, I> {
    type Item = &'a [Candidate<I>];

    fn next(&mut self) -> Option<Self::Item> {
        if self.remaining.is_empty() {
            return None;
        }
        let length = self.batch_size.min(self.remaining.len());
        let (batch, remaining) = self.remaining.split_at(length);
        self.remaining = remaining;
        Some(batch)
    }
}

/// Error while mapping authorization-certified candidates.
#[derive(Debug)]
pub enum CandidateMapError<E> {
    /// Mapping callback failed.
    Mapping(E),
    /// Mapped candidates violated `CandidateSet` invariants.
    CandidateSet(CandidateSetError),
}

impl<E: fmt::Display> fmt::Display for CandidateMapError<E> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Mapping(source) => source.fmt(formatter),
            Self::CandidateSet(source) => source.fmt(formatter),
        }
    }
}

impl<E: Error + 'static> Error for CandidateMapError<E> {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Mapping(source) => Some(source),
            Self::CandidateSet(source) => Some(source),
        }
    }
}

/// Candidate construction, composition, ranking, or authorization failure.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CandidateSetError {
    /// Entry limit is zero or exceeds the global process-local bound.
    InvalidLimit,
    /// Input or composed output exceeds its entry bound.
    CapacityExceeded,
    /// A score is NaN or infinite.
    NonFiniteScore,
    /// Duplicate identity/channel values disagree.
    ConflictingScore,
    /// Authorization policy generation zero is reserved.
    InvalidPolicyGeneration,
    /// Authorized sets were produced by different policy generations.
    PolicyGenerationMismatch,
    /// Batch size zero cannot make progress.
    ZeroBatchSize,
    /// Top-K requires a nonzero result count.
    ZeroK,
    /// Weighted score fusion requires at least one channel.
    EmptyScoreFusion,
    /// A score-fusion weight is NaN or infinite.
    NonFiniteWeight,
    /// Weighted rank fusion requires a finite positive rank constant.
    InvalidRankConstant,
    /// Weighted rank fusion requires finite nonnegative weights with positive total.
    InvalidFusionWeight,
    /// Stable rank-source identities must be unique within one fusion.
    DuplicateRankSource,
    /// One ranked source repeated a candidate identity.
    DuplicateRankedIdentity,
}

impl fmt::Display for CandidateSetError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::InvalidLimit => "invalid CandidateSet entry limit",
            Self::CapacityExceeded => "CandidateSet entry capacity exceeded",
            Self::NonFiniteScore => "CandidateSet score is not finite",
            Self::ConflictingScore => "conflicting CandidateSet score channel",
            Self::InvalidPolicyGeneration => "authorization policy generation zero is reserved",
            Self::PolicyGenerationMismatch => "authorization policy generations disagree",
            Self::ZeroBatchSize => "CandidateSet batch size must be nonzero",
            Self::ZeroK => "CandidateSet top-K must be nonzero",
            Self::EmptyScoreFusion => "CandidateSet score fusion must not be empty",
            Self::NonFiniteWeight => "CandidateSet score-fusion weight is not finite",
            Self::InvalidRankConstant => "hybrid rank constant must be finite and positive",
            Self::InvalidFusionWeight => {
                "hybrid fusion weights must be finite and nonnegative with positive total"
            }
            Self::DuplicateRankSource => "hybrid rank-source identity is duplicated",
            Self::DuplicateRankedIdentity => "hybrid ranked source repeats a candidate identity",
        })
    }
}

impl Error for CandidateSetError {}

#[derive(Clone, Copy)]
enum SetOperation {
    Union,
    Intersection,
    Difference,
}

fn validate_limit(limit: usize) -> Result<(), CandidateSetError> {
    if limit == 0 || limit > MAX_CANDIDATES {
        Err(CandidateSetError::InvalidLimit)
    } else {
        Ok(())
    }
}

fn canonicalize_scores(scores: &mut Vec<CandidateScore>) -> Result<(), CandidateSetError> {
    if scores.iter().any(|score| !score.value.is_finite()) {
        return Err(CandidateSetError::NonFiniteScore);
    }
    scores.sort_by_key(|score| score.channel);
    let mut canonical: Vec<CandidateScore> = Vec::with_capacity(scores.len());
    for score in scores.drain(..) {
        if let Some(prior) = canonical.last() {
            if prior.channel == score.channel {
                if prior.value.to_bits() != score.value.to_bits() {
                    return Err(CandidateSetError::ConflictingScore);
                }
                continue;
            }
        }
        canonical.push(score);
    }
    *scores = canonical;
    Ok(())
}

fn merge_candidate<I>(
    target: &mut Candidate<I>,
    source: &Candidate<I>,
) -> Result<(), CandidateSetError> {
    target.evidence = target.evidence.union(source.evidence);
    target.scores.extend_from_slice(&source.scores);
    canonicalize_scores(&mut target.scores)
}

#[allow(clippy::too_many_lines)] // One linear merge implements all three set operations.
fn merge_sets<I: Copy + Ord>(
    left: &CandidateSet<I>,
    right: &CandidateSet<I>,
    operation: SetOperation,
) -> Result<CandidateSet<I>, CandidateSetError> {
    let capacity = match operation {
        SetOperation::Union => left.len().saturating_add(right.len()).min(MAX_CANDIDATES),
        SetOperation::Intersection => left.len().min(right.len()),
        SetOperation::Difference => left.len(),
    };
    let mut output = Vec::with_capacity(capacity);
    let (mut left_index, mut right_index) = (0_usize, 0_usize);
    while left_index < left.len() || right_index < right.len() {
        match (left.entries.get(left_index), right.entries.get(right_index)) {
            (Some(left_entry), Some(right_entry)) => {
                match left_entry.identity.cmp(&right_entry.identity) {
                    std::cmp::Ordering::Less => {
                        if matches!(operation, SetOperation::Union | SetOperation::Difference) {
                            push_bounded(&mut output, left_entry.clone())?;
                        }
                        left_index += 1;
                    }
                    std::cmp::Ordering::Greater => {
                        if matches!(operation, SetOperation::Union) {
                            push_bounded(&mut output, right_entry.clone())?;
                        }
                        right_index += 1;
                    }
                    std::cmp::Ordering::Equal => {
                        if matches!(operation, SetOperation::Union | SetOperation::Intersection) {
                            let mut merged = left_entry.clone();
                            merge_candidate(&mut merged, right_entry)?;
                            push_bounded(&mut output, merged)?;
                        }
                        left_index += 1;
                        right_index += 1;
                    }
                }
            }
            (Some(left_entry), None) => {
                if matches!(operation, SetOperation::Union | SetOperation::Difference) {
                    push_bounded(&mut output, left_entry.clone())?;
                }
                left_index += 1;
            }
            (None, Some(right_entry)) => {
                if matches!(operation, SetOperation::Union) {
                    push_bounded(&mut output, right_entry.clone())?;
                }
                right_index += 1;
            }
            (None, None) => break,
        }
    }
    Ok(CandidateSet { entries: output })
}

fn push_bounded<I>(
    output: &mut Vec<Candidate<I>>,
    candidate: Candidate<I>,
) -> Result<(), CandidateSetError> {
    if output.len() == MAX_CANDIDATES {
        return Err(CandidateSetError::CapacityExceeded);
    }
    output.push(candidate);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    fn candidate(identity: u64, evidence: CandidateEvidence) -> Candidate<u64> {
        Candidate::new(identity, evidence)
    }

    #[test]
    fn canonical_set_algebra_merges_evidence_and_preserves_order() {
        let left = CandidateSet::new(vec![
            candidate(3, CandidateEvidence::HEAP_SCAN),
            candidate(1, CandidateEvidence::HEAP_SCAN),
            candidate(2, CandidateEvidence::HEAP_SCAN),
        ])
        .unwrap();
        let right = CandidateSet::new(vec![
            candidate(4, CandidateEvidence::BTREE),
            candidate(2, CandidateEvidence::BTREE),
        ])
        .unwrap();
        assert_eq!(
            left.union(&right).unwrap().identities().collect::<Vec<_>>(),
            vec![1, 2, 3, 4]
        );
        let intersection = left.intersection(&right).unwrap();
        assert_eq!(intersection.identities().collect::<Vec<_>>(), vec![2]);
        assert!(intersection.entries()[0]
            .evidence
            .contains(CandidateEvidence::HEAP_SCAN.union(CandidateEvidence::BTREE)));
        assert_eq!(
            left.difference(&right)
                .unwrap()
                .identities()
                .collect::<Vec<_>>(),
            vec![1, 3]
        );
    }

    #[test]
    fn authorization_precedes_mapping_and_batches_are_equivalent() {
        let authored = CandidateSet::new(
            (1..=10)
                .map(|identity| candidate(identity, CandidateEvidence::BTREE))
                .collect(),
        )
        .unwrap();
        let mut policy_calls = Vec::new();
        let authorized = authored
            .authorize(7, |entry| {
                policy_calls.push(entry.identity);
                entry.identity % 2 == 0
            })
            .unwrap();
        assert_eq!(policy_calls, (1..=10).collect::<Vec<_>>());
        let mut mapping_calls = Vec::new();
        let mapped = authorized
            .try_filter_map(|entry| {
                mapping_calls.push(entry.identity);
                Ok::<_, CandidateSetError>(Some(entry.identity * 10))
            })
            .unwrap();
        assert_eq!(mapping_calls, vec![2, 4, 6, 8, 10]);
        assert_eq!(mapped.policy_generation(), 7);
        let retained = mapped.retain(|entry| entry.identity >= 60);
        assert_eq!(retained.policy_generation(), 7);
        assert_eq!(retained.identities().collect::<Vec<_>>(), vec![60, 80, 100]);
        assert!(retained
            .entries()
            .iter()
            .all(|entry| entry.evidence.contains(CandidateEvidence::SECURITY_POLICY)));
        let batched: Vec<_> = mapped
            .batches(2)
            .unwrap()
            .flat_map(|batch| batch.iter().map(|entry| entry.identity))
            .collect();
        assert_eq!(batched, vec![20, 40, 60, 80, 100]);
        assert!(matches!(
            mapped.batches(0),
            Err(CandidateSetError::ZeroBatchSize)
        ));
    }

    #[test]
    fn scoring_rejects_conflicts_and_ranks_by_stable_identity() {
        let channel = ScoreChannelId::new(1).unwrap();
        let second_channel = ScoreChannelId::new(2).unwrap();
        let set = CandidateSet::new(vec![
            candidate(2, CandidateEvidence::HNSW)
                .with_score(CandidateScore::new(channel, 0.5).unwrap())
                .with_score(CandidateScore::new(second_channel, 0.0).unwrap()),
            candidate(1, CandidateEvidence::HNSW)
                .with_score(CandidateScore::new(channel, 0.5).unwrap())
                .with_score(CandidateScore::new(second_channel, 1.0).unwrap()),
            candidate(3, CandidateEvidence::HNSW)
                .with_score(CandidateScore::new(channel, 0.25).unwrap())
                .with_score(CandidateScore::new(second_channel, 2.0).unwrap()),
        ])
        .unwrap();
        assert_eq!(
            set.top_k(channel, 3)
                .unwrap()
                .into_iter()
                .map(|entry| entry.identity)
                .collect::<Vec<_>>(),
            vec![3, 1, 2]
        );
        assert_eq!(
            set.top_k_weighted(&[(channel, 1.0), (second_channel, -1.0)], 3)
                .unwrap()
                .into_iter()
                .map(|entry| entry.identity)
                .collect::<Vec<_>>(),
            vec![3, 1, 2]
        );
        assert!(matches!(
            CandidateSet::new(vec![
                candidate(1, CandidateEvidence::HNSW)
                    .with_score(CandidateScore::new(channel, 1.0).unwrap()),
                candidate(1, CandidateEvidence::EXACT_VECTOR)
                    .with_score(CandidateScore::new(channel, 2.0).unwrap()),
            ]),
            Err(CandidateSetError::ConflictingScore)
        ));
        assert!(matches!(
            CandidateScore::new(channel, f64::NAN),
            Err(CandidateSetError::NonFiniteScore)
        ));
    }

    #[test]
    fn weighted_reciprocal_rank_fusion_matches_formula_and_is_source_order_independent() {
        let text = vec![
            candidate(1, CandidateEvidence::FULL_TEXT)
                .with_score(CandidateScore::new(BM25_SCORE_CHANNEL, -4.0).unwrap()),
            candidate(2, CandidateEvidence::FULL_TEXT)
                .with_score(CandidateScore::new(BM25_SCORE_CHANNEL, -2.0).unwrap()),
        ];
        let vector = vec![
            candidate(2, CandidateEvidence::HNSW)
                .with_score(CandidateScore::new(VECTOR_DISTANCE_CHANNEL, 0.1).unwrap()),
            candidate(3, CandidateEvidence::HNSW)
                .with_score(CandidateScore::new(VECTOR_DISTANCE_CHANNEL, 0.2).unwrap()),
        ];
        let authored = vec![
            RankedCandidateSource {
                source_id: VECTOR_RANK_SOURCE,
                weight: 0.75,
                candidates: &vector,
            },
            RankedCandidateSource {
                source_id: FULL_TEXT_RANK_SOURCE,
                weight: 0.25,
                candidates: &text,
            },
        ];
        let first = reciprocal_rank_fusion(authored.clone(), 60.0, 3).unwrap();
        let second = reciprocal_rank_fusion(authored.into_iter().rev().collect(), 60.0, 3).unwrap();
        assert_eq!(first, second);
        assert_eq!(
            first
                .top_k
                .iter()
                .map(|entry| entry.identity)
                .collect::<Vec<_>>(),
            vec![2, 3, 1]
        );
        assert_eq!(first.contributions, 4);
        assert_eq!(first.sources[0].source_id, FULL_TEXT_RANK_SOURCE);
        assert_eq!(
            first.sources[0].normalized_weight.to_bits(),
            0.25_f64.to_bits()
        );
        assert_eq!(
            first.sources[1].normalized_weight.to_bits(),
            0.75_f64.to_bits()
        );
        assert_eq!(
            first
                .candidates
                .get(2)
                .unwrap()
                .score(HYBRID_RRF_SCORE_CHANNEL)
                .unwrap()
                .to_bits(),
            (-(0.25 / 62.0 + 0.75 / 61.0_f64)).to_bits()
        );
        assert!(first
            .candidates
            .get(2)
            .unwrap()
            .evidence
            .contains(CandidateEvidence::FULL_TEXT.union(CandidateEvidence::HNSW)));
        assert!(first
            .candidates
            .get(1)
            .unwrap()
            .score(VECTOR_DISTANCE_CHANNEL)
            .is_none());
    }

    #[test]
    fn reciprocal_rank_fusion_rejects_invalid_or_ambiguous_inputs() {
        let repeated = vec![
            candidate(1, CandidateEvidence::FULL_TEXT),
            candidate(1, CandidateEvidence::FULL_TEXT),
        ];
        assert!(matches!(
            reciprocal_rank_fusion(
                vec![RankedCandidateSource {
                    source_id: FULL_TEXT_RANK_SOURCE,
                    weight: 1.0,
                    candidates: &repeated,
                }],
                60.0,
                2,
            ),
            Err(CandidateSetError::DuplicateRankedIdentity)
        ));
        let empty = Vec::<Candidate<u64>>::new();
        let duplicated_sources = vec![
            RankedCandidateSource {
                source_id: VECTOR_RANK_SOURCE,
                weight: 1.0,
                candidates: &empty,
            },
            RankedCandidateSource {
                source_id: VECTOR_RANK_SOURCE,
                weight: 1.0,
                candidates: &empty,
            },
        ];
        assert!(matches!(
            reciprocal_rank_fusion(duplicated_sources, 60.0, 1),
            Err(CandidateSetError::DuplicateRankSource)
        ));
        assert!(matches!(
            reciprocal_rank_fusion(
                vec![RankedCandidateSource {
                    source_id: FULL_TEXT_RANK_SOURCE,
                    weight: -1.0,
                    candidates: &empty,
                }],
                60.0,
                1,
            ),
            Err(CandidateSetError::InvalidFusionWeight)
        ));
    }

    #[test]
    fn generated_set_algebra_matches_ordered_reference_model() {
        for seed in 0_u64..64 {
            let left_model: BTreeSet<_> = (0_u64..96)
                .filter(|value| value.wrapping_mul(17).wrapping_add(seed) % 5 < 2)
                .collect();
            let right_model: BTreeSet<_> = (0_u64..96)
                .filter(|value| value.wrapping_mul(29).wrapping_add(seed * 3) % 7 < 3)
                .collect();
            let left = CandidateSet::new(
                left_model
                    .iter()
                    .map(|identity| candidate(*identity, CandidateEvidence::HEAP_SCAN))
                    .collect(),
            )
            .unwrap();
            let right = CandidateSet::new(
                right_model
                    .iter()
                    .map(|identity| candidate(*identity, CandidateEvidence::BTREE))
                    .collect(),
            )
            .unwrap();
            assert_eq!(
                left.union(&right).unwrap().identities().collect::<Vec<_>>(),
                left_model.union(&right_model).copied().collect::<Vec<_>>()
            );
            assert_eq!(
                left.intersection(&right)
                    .unwrap()
                    .identities()
                    .collect::<Vec<_>>(),
                left_model
                    .intersection(&right_model)
                    .copied()
                    .collect::<Vec<_>>()
            );
            assert_eq!(
                left.difference(&right)
                    .unwrap()
                    .identities()
                    .collect::<Vec<_>>(),
                left_model
                    .difference(&right_model)
                    .copied()
                    .collect::<Vec<_>>()
            );
        }
    }

    #[test]
    fn authorized_composition_rejects_policy_generation_mismatch() {
        let source = CandidateSet::new(vec![candidate(1, CandidateEvidence::BTREE)]).unwrap();
        let first = source.authorize(1, |_| true).unwrap();
        let second = source.authorize(2, |_| true).unwrap();
        assert!(matches!(
            first.union(&second),
            Err(CandidateSetError::PolicyGenerationMismatch)
        ));
    }

    #[test]
    fn unscored_authorized_mapping_safely_collapses_semantic_references() {
        let source = CandidateSet::new(vec![
            candidate(1, CandidateEvidence::BTREE)
                .with_score(CandidateScore::new(BM25_SCORE_CHANNEL, -2.0).unwrap()),
            candidate(2, CandidateEvidence::BTREE)
                .with_score(CandidateScore::new(BM25_SCORE_CHANNEL, -1.0).unwrap()),
        ])
        .unwrap()
        .authorize(9, |_| true)
        .unwrap();
        let mapped = source
            .try_filter_map_unscored(|_| Ok::<_, CandidateSetError>(Some(77)))
            .unwrap();
        assert_eq!(mapped.policy_generation(), 9);
        assert_eq!(mapped.identities().collect::<Vec<_>>(), vec![77]);
        assert!(mapped.entries()[0]
            .evidence
            .contains(CandidateEvidence::BTREE.union(CandidateEvidence::SECURITY_POLICY)));
        assert!(mapped.entries()[0].scores.is_empty());
    }
}
