//! Coheryn's stable embedded API.
//!
//! The current foundation release exposes portable database lifecycle and
//! integrity operations. Transactional SQL and AI-native facilities will be
//! layered behind this same facade without changing file ownership semantics.

use std::error::Error;
use std::fmt;
use std::path::Path;
use std::sync::{Mutex, MutexGuard};

mod admin;
mod ai_jobs;
mod backup;
mod runtime;
mod secondary_index;

pub use admin::{
    AnalyzeReport, CandidateAuthorizationReport, DeepIntegrityReport, FullTextBuildReport,
    FullTextDropReport, FullTextFallbackReason, GovernedFullTextSearchReport,
    GovernedHybridSearchReport, GovernedVectorSearchReport, HnswBuildReport, HnswDropReport,
    HnswFallbackReason, HybridSearchOptions, ReindexReport, RuntimeVacuumReport, TableVacuumReport,
    VacuumOptions, VectorCompactionReport,
};
pub use ai_jobs::{
    InferenceJob, InferenceJobError, InferenceJobFailure, InferenceJobLease, InferenceJobState,
};
pub use backup::{BackupError, BackupReport, RestoreReport};
pub use coheryn_ai::{
    DataEgressPolicy, DenySecretResolver, ExactModelIdentity, ExecutionLocation, InferenceBudget,
    InferenceCancellationToken, InferenceError, InferenceExecution, InferenceReport,
    InferenceUsage, ModelProvider, ProviderCapabilities, ProviderFailure, ProviderRequest,
    ProviderResponse, ResolvedSecret, SecretResolutionError, SecretResolver,
    MAX_PROVIDER_MODEL_KINDS,
};
pub use coheryn_candidate::{
    AuthorizedCandidateSet, Candidate, CandidateBatches, CandidateEvidence, CandidateMapError,
    CandidateScore, CandidateSet, CandidateSetError, RankFusionSourceReport, RankSourceId,
    RankedCandidateSource, ReciprocalRankFusionReport, ScoreChannelId, BM25_SCORE_CHANNEL,
    FULL_TEXT_RANK_SOURCE, HYBRID_RRF_SCORE_CHANNEL, MAX_CANDIDATES, VECTOR_DISTANCE_CHANNEL,
    VECTOR_RANK_SOURCE,
};
pub use coheryn_catalog::{
    AiCatalogObject, ColumnDescriptor, ColumnId, ColumnStatisticsDescriptor, ContentHash,
    FullTextIndexDescriptor, FullTextIndexState, GeneratedValueDescriptor, GeneratedValueSource,
    GeneratedValueState, GeneratedValueValidation, HnswIndexDescriptor, HnswIndexState,
    IndexDescriptor, InferenceJobQueueDescriptor, LogicalType, ModelDescriptor, ModelKind,
    ModelProviderDescriptor, ModelProviderKind, ObjectId, ObjectKind, OwnedObject,
    OwnershipCatalog, PromptDescriptor, ReclamationReport, SystemCatalog, SystemCatalogSnapshot,
    TableDescriptor, TableStatisticsDescriptor, VectorSegmentDescriptor,
};
pub use coheryn_fulltext::{
    open_full_text_segment, publish_full_text_segment, Bm25Parameters, FieldId,
    FullTextBuildMetadata, FullTextDocument, FullTextError, FullTextField, FullTextIndex,
    FullTextPersistenceError, FullTextQuery, FullTextSearchReport, FullTextSegment, Posting,
    PublishedFullTextSegment, SearchMode, TermKey, Token, Tokenizer, TokenizerVersion,
    UnicodeAlphanumericTokenizer,
};
pub use coheryn_heap::{RowMetadata, RowRecord, StoredValue};
pub use coheryn_hnsw::{
    HnswBuildMetadata, HnswError, HnswGraph, HnswNode, HnswParameters, HnswSearchReport,
    PublishedHnswGraph, MAX_SEARCH_EF,
};
pub use coheryn_maintenance::{
    MaintenanceCoordinator, MaintenanceError, MaintenanceOptions, MaintenanceReport,
};
pub use coheryn_mvcc::{
    CommitSequence, IsolationLevel, Snapshot, Transaction, TransactionError, TransactionStatus,
};
pub use coheryn_sql::{
    AdministrationCommand, AggregateFunction, AggregateMethod, BatchResult, CancellationToken,
    CardinalityEstimate, ColumnStatistics, ColumnVector, CostComparison, CostEstimate,
    Diagnostic as SqlDiagnostic, ExecutionBudget, ExecutionError, ExecutionMode,
    FunctionVolatility, HybridCandidateStrategy, HybridPlanningEvidence, HybridSearchMethod,
    IndexEvidence, JoinKind, JoinMethod, LogicalOperator, LogicalOutput, LogicalPlan, NoStatistics,
    NormalizationReport, NormalizedPlan, NullOrdering, Parameters, PhysicalOperator, PhysicalPlan,
    PlanCost, PlanningError, QueryResult, RecordBatch, ResultRow, ScalarFunction,
    ScalarFunctionMetadata, ScalarValue, SortDirection, SortMethod, SqlStage, StatisticsError,
    StatisticsProvider, TableAccessMethod, TableStatistics, TransactionAction,
};
pub use coheryn_table::{TransactionalHeap, TransactionalHeapError, VacuumReport};
pub use runtime::{
    ColumnDefinition, EmbeddedStore, GeneratedPromptReference, GeneratedValueMaterialization,
    GeneratedValueRegistration, GeneratedValueSourceRegistration, GovernedInferenceRequest,
    InferenceJobRegistration, ModelProviderRegistration, ModelRegistration, PhysicalQueryResult,
    PromptRegistration, RuntimeError, RuntimeIndex, RuntimeTable, TransactionalRuntime,
};
pub use secondary_index::IndexCodecError;

pub use coheryn_storage::{
    CreateOptions, DatabaseMetadata, FormatVersion, IntegrityReport, PageSize, StorageError,
};
pub use coheryn_types::{RowId, Value};
pub use coheryn_vector::{
    DenseVector, DistanceMetric, ExactKernel, ExactScanReport, NormalizationPolicy,
    PublishedVectorRecord, PublishedVectorSegment, ScoredVector, VectorElementType, VectorError,
    VectorId, VectorRecord, VectorReference, VectorScanError, VectorSegmentError, VectorSpaceId,
    VectorType,
};

/// An open embedded Coheryn database.
///
/// A database handle is safe to share between threads. Storage operations are
/// serialized during the foundation milestone; transaction-level concurrency
/// will replace this coarse boundary when MVCC lands.
pub struct Database {
    file: Mutex<coheryn_storage::DatabaseFile>,
}

impl Database {
    /// Creates a new database using the recommended 8 KiB page size.
    ///
    /// # Errors
    ///
    /// Returns [`CoherynError`] when creation, locking, or durable
    /// initialization fails.
    pub fn create(path: impl AsRef<Path>) -> Result<Self, CoherynError> {
        Self::create_with_options(path, CreateOptions::default())
    }

    /// Creates a new database with explicit persistent options.
    ///
    /// # Errors
    ///
    /// Returns [`CoherynError`] when the destination exists or the database
    /// cannot be locked, encoded, written, and synchronized.
    pub fn create_with_options(
        path: impl AsRef<Path>,
        options: CreateOptions,
    ) -> Result<Self, CoherynError> {
        Ok(Self {
            file: Mutex::new(coheryn_storage::DatabaseFile::create(path, options)?),
        })
    }

    /// Opens and validates an existing database.
    ///
    /// # Errors
    ///
    /// Returns [`CoherynError`] when the file is inaccessible, locked by
    /// another writer, incompatible, truncated, or lacks a valid superblock.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, CoherynError> {
        Ok(Self {
            file: Mutex::new(coheryn_storage::DatabaseFile::open(path)?),
        })
    }

    /// Returns an owned snapshot of the selected superblock metadata.
    ///
    /// # Errors
    ///
    /// Returns [`CoherynError`] if a previous panic poisoned the internal
    /// synchronization boundary.
    pub fn metadata(&self) -> Result<DatabaseMetadata, CoherynError> {
        Ok(self.lock()?.metadata().clone())
    }

    /// Durably advances the checkpoint boundary.
    ///
    /// # Errors
    ///
    /// Returns [`CoherynError`] when synchronization is poisoned or the new
    /// superblock cannot be written and durably synchronized.
    pub fn checkpoint(&self, checkpoint_lsn: u64) -> Result<(), CoherynError> {
        self.lock()?.checkpoint(checkpoint_lsn)?;
        Ok(())
    }

    /// Checks every allocated page and both redundant superblocks.
    ///
    /// # Errors
    ///
    /// Returns [`CoherynError`] on synchronization failure, I/O failure, or
    /// detected physical corruption.
    pub fn integrity_check(&self) -> Result<IntegrityReport, CoherynError> {
        Ok(self.lock()?.integrity_check()?)
    }

    fn lock(&self) -> Result<MutexGuard<'_, coheryn_storage::DatabaseFile>, CoherynError> {
        self.file.lock().map_err(|_| CoherynError::Poisoned)
    }
}

/// Error returned by the public Coheryn API.
#[derive(Debug)]
pub enum CoherynError {
    /// Persistent storage or file integrity failure.
    Storage(StorageError),
    /// A previous panic poisoned the database's synchronization boundary.
    Poisoned,
}

impl fmt::Display for CoherynError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Storage(source) => source.fmt(formatter),
            Self::Poisoned => write!(formatter, "database synchronization state is poisoned"),
        }
    }
}

impl Error for CoherynError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Storage(source) => Some(source),
            Self::Poisoned => None,
        }
    }
}

impl From<StorageError> for CoherynError {
    fn from(value: StorageError) -> Self {
        Self::Storage(value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn public_lifecycle_is_coherent() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("public.coh");
        let database = Database::create(&path).unwrap();
        let uuid = database.metadata().unwrap().database_uuid;
        database.checkpoint(100).unwrap();
        assert_eq!(database.integrity_check().unwrap().pages_checked, 2);
        drop(database);

        let reopened = Database::open(path).unwrap();
        assert_eq!(reopened.metadata().unwrap().database_uuid, uuid);
        assert_eq!(reopened.metadata().unwrap().checkpoint_lsn, 100);
    }
}
