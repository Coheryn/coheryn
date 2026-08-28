use coheryn_candidate::{CandidateSet, ReciprocalRankFusionReport};
use coheryn_catalog::{FullTextIndexState, HnswIndexState, ObjectId};
use coheryn_fulltext::FullTextSearchReport;
use coheryn_hnsw::HnswSearchReport;
use coheryn_maintenance::MaintenanceReport;
use coheryn_page::PageId;
use coheryn_sql::TableStatistics;
use coheryn_table::VacuumReport;
use coheryn_types::RowId;
use coheryn_vector::{ExactScanReport, ScoredVector, VectorReference};

/// Bounds and durability policy for one governed logical/physical vacuum pass.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct VacuumOptions {
    /// Maximum heap pages scanned in each table.
    pub pages_per_table: usize,
    /// Maximum allocated pages considered for global reclamation afterward.
    pub reclamation_page_budget: usize,
    /// Whether the concluding clean checkpoint recycles the WAL prefix.
    pub recycle_wal: bool,
}

impl Default for VacuumOptions {
    fn default() -> Self {
        Self {
            pages_per_table: 128,
            reclamation_page_budget: 128,
            recycle_wal: true,
        }
    }
}

/// Per-table counts from one governed vacuum pass.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TableVacuumReport {
    /// Stable table name.
    pub table_name: String,
    /// Heap and row-directory reclamation counts.
    pub heap: VacuumReport,
    /// Obsolete versions removed from this table's secondary indexes.
    pub index_entries_reclaimed: usize,
}

/// Result of vacuuming all catalog tables and publishing refreshed ownership.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RuntimeVacuumReport {
    /// Stable per-table reports in catalog object order.
    pub tables: Vec<TableVacuumReport>,
    /// Clean checkpoint, optional WAL recycling, and global reclamation result.
    pub maintenance: MaintenanceReport,
}

/// Statistics collected from one transactionally consistent database snapshot.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AnalyzeReport {
    /// Exact table/schema statistics installed in the runtime planner cache.
    pub tables: Vec<TableStatistics>,
}

/// Result of rebuilding one secondary index and atomically switching its root.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ReindexReport {
    /// Stable index name.
    pub index_name: String,
    /// Previously published stable root.
    pub previous_root: PageId,
    /// Newly published stable root.
    pub new_root: PageId,
    /// Visible table rows inserted into the replacement tree.
    pub rows_indexed: u64,
}

/// Result of snapshot-safe immutable vector-segment compaction.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct VectorCompactionReport {
    /// Physical heap tuple versions conservatively inspected for references.
    pub physical_rows_scanned: usize,
    /// Authoritative segment roots replaced atomically through the catalog.
    pub segments_rewritten: usize,
    /// Record generations present before compaction.
    pub records_before: usize,
    /// Record generations retained after compaction.
    pub records_after: usize,
    /// Unreferenced non-latest generations removed from authoritative segments.
    pub generations_reclaimed: usize,
}

/// Result of publishing one immutable HNSW persistence-foundation graph.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HnswBuildReport {
    /// Stable HNSW catalog object identity.
    pub index_id: ObjectId,
    /// Indexed authoritative vector segment identity.
    pub segment_id: ObjectId,
    /// Newly published graph root.
    pub root: PageId,
    /// Graph build generation.
    pub build_generation: u64,
    /// Generation-qualified graph node count.
    pub node_count: usize,
    /// Complete graph page count.
    pub page_count: usize,
}

/// Result of removing one rebuildable HNSW catalog generation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HnswDropReport {
    /// Removed stable HNSW object identity.
    pub index_id: ObjectId,
    /// Authoritative segment that remains intact and exactly searchable.
    pub segment_id: ObjectId,
    /// Former graph root, now reclaimable after the ownership switch.
    pub previous_root: PageId,
    /// Graph pages made eligible for governed reclamation.
    pub pages_unowned: usize,
}

/// Result of publishing one immutable full-text segment generation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FullTextBuildReport {
    /// Stable full-text catalog object identity.
    pub index_id: ObjectId,
    /// Indexed source table identity.
    pub table_id: ObjectId,
    /// Newly published segment root.
    pub root: PageId,
    /// Immutable build generation.
    pub build_generation: u64,
    /// Indexed visible document count.
    pub document_count: usize,
    /// Complete segment page count.
    pub page_count: usize,
}

/// Result of removing one rebuildable full-text generation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FullTextDropReport {
    /// Removed stable full-text object identity.
    pub index_id: ObjectId,
    /// Source table that remains authoritative.
    pub table_id: ObjectId,
    /// Former segment root.
    pub previous_root: PageId,
    /// Segment pages made eligible for governed reclamation.
    pub pages_unowned: usize,
}

/// Observable reason persisted full-text acceleration was bypassed.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FullTextFallbackReason {
    /// No segment descriptor matches the requested table/column.
    Missing,
    /// Persisted lifecycle state is not queryable.
    NonCurrent(FullTextIndexState),
    /// Query snapshot or schema differs from the build source boundary.
    StaleSource,
    /// Segment bytes, ownership, or metadata are corrupt.
    Corrupt,
}

/// Governed full-text result with explicit persisted/fallback evidence.
#[derive(Clone, Debug, PartialEq)]
pub struct GovernedFullTextSearchReport {
    /// Authorized BM25 result from persisted or authoritative rebuilt state.
    pub search: FullTextSearchReport,
    /// Reason persisted acceleration was bypassed, if any.
    pub fallback: Option<FullTextFallbackReason>,
}

/// Observable reason ANN acceleration was not used.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HnswFallbackReason {
    /// No graph descriptor matches the requested vector space.
    Missing,
    /// Persisted lifecycle state is not queryable.
    NonCurrent(HnswIndexState),
    /// Source segment root differs from the graph build source.
    StaleSource,
    /// Graph bytes, topology, ownership, or source references are corrupt.
    Corrupt,
    /// Authorization selected a proper subset that cannot safely traverse HNSW.
    FilteredScope,
}

/// Authorization evidence attached to one sensitive retrieval result.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CandidateAuthorizationReport {
    /// Nonzero policy generation that certified the input.
    pub policy_generation: u64,
    /// Candidate identities accepted before semantic scoring.
    pub candidates_authorized: usize,
}

/// Governed vector result with explicit ANN or authoritative fallback evidence.
#[derive(Clone, Debug, PartialEq)]
pub struct GovernedVectorSearchReport {
    /// Canonically ordered nearest records from the selected path.
    pub matches: Vec<ScoredVector>,
    /// Typed candidate output with producer evidence and distance scores.
    pub candidates: CandidateSet<VectorReference>,
    /// Per-segment ANN traversal evidence; empty on exact fallback.
    pub hnsw: Vec<HnswSearchReport>,
    /// Authoritative exact execution evidence when fallback was required.
    pub exact: Option<ExactScanReport>,
    /// Observable reason acceleration was bypassed, if any.
    pub fallback: Option<HnswFallbackReason>,
    /// Authorization evidence, absent only for explicitly unfiltered APIs.
    pub authorization: Option<CandidateAuthorizationReport>,
}

/// Bounded deterministic planning controls for one hybrid retrieval.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HybridSearchOptions {
    /// Final number of fused rows requested.
    pub k: usize,
    /// Maximum rank depth requested from each enabled semantic producer.
    pub candidate_depth: usize,
    /// Bounded HNSW search breadth when vector acceleration is eligible.
    pub ef_search: usize,
    /// Nonnegative authored full-text rank weight.
    pub text_weight: f64,
    /// Nonnegative authored vector rank weight.
    pub vector_weight: f64,
    /// Positive weighted reciprocal-rank denominator constant.
    pub rank_constant: f64,
}

impl Default for HybridSearchOptions {
    fn default() -> Self {
        Self {
            k: 10,
            candidate_depth: 100,
            ef_search: 100,
            text_weight: 0.5,
            vector_weight: 0.5,
            rank_constant: 60.0,
        }
    }
}

/// Governed authorization-safe text/vector hybrid retrieval result.
#[derive(Clone, Debug, PartialEq)]
pub struct GovernedHybridSearchReport {
    /// Policy generation and authorized row count preceding both producers.
    pub authorization: CandidateAuthorizationReport,
    /// Full-text producer evidence; absent only when its weight is zero.
    pub full_text: Option<GovernedFullTextSearchReport>,
    /// Vector producer evidence; absent only when its weight is zero.
    pub vector: Option<GovernedVectorSearchReport>,
    /// Canonical weighted reciprocal-rank fusion and final row top-K.
    pub fusion: ReciprocalRankFusionReport<RowId>,
}

/// Non-mutating validation summary for the currently open runtime.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DeepIntegrityReport {
    /// Allocated physical pages examined; derived-index damage is counted below.
    pub pages_checked: u64,
    /// Catalog tables whose heap/directory graphs were validated.
    pub tables_checked: usize,
    /// Secondary indexes whose complete B+Tree graphs were validated.
    pub indexes_checked: usize,
    /// Authoritative vector record chains validated against catalog ownership.
    pub vector_segments_checked: usize,
    /// Valid rebuildable HNSW graph generations checked.
    pub hnsw_indexes_checked: usize,
    /// Corrupt rebuildable HNSW graphs quarantined from query use.
    pub corrupt_hnsw_indexes: usize,
    /// Valid rebuildable full-text segments checked.
    pub full_text_indexes_checked: usize,
    /// Corrupt rebuildable full-text segments quarantined from query use.
    pub corrupt_full_text_indexes: usize,
    /// Visible index entries cross-checked against their heap rows.
    pub index_entries_checked: u64,
    /// Published database checkpoint found in the UUID-bound WAL.
    pub checkpoint_lsn: u64,
    /// Allocated pages not named by the current catalog or free-space snapshot.
    ///
    /// Copy-on-write and failed builds may leave these safe candidates until
    /// the next governed maintenance pass.
    pub reclaimable_orphan_pages: usize,
}
