use coheryn_ai::{
    execute_inference, DataEgressPolicy, InferenceBudget, InferenceCancellationToken,
    InferenceError, InferenceExecution, InferenceReport, ModelProvider, SecretResolver,
};
use coheryn_btree::{BPlusTree, BTreeError};
use coheryn_buffer::{BufferError, BufferPool};
use coheryn_candidate::{
    reciprocal_rank_fusion, AuthorizedCandidateSet, Candidate, CandidateEvidence,
    CandidateMapError, CandidateScore, CandidateSet, CandidateSetError, RankedCandidateSource,
    FULL_TEXT_RANK_SOURCE, MAX_CANDIDATES, VECTOR_DISTANCE_CHANNEL, VECTOR_RANK_SOURCE,
};
use coheryn_catalog::{
    AiCatalogObject, CatalogError, ColumnDescriptor, ColumnId, ColumnStatisticsDescriptor,
    ContentHash, FullTextIndexDescriptor, FullTextIndexState, GeneratedValueDescriptor,
    GeneratedValueSource, GeneratedValueState, GeneratedValueValidation, HnswIndexDescriptor,
    HnswIndexState, IndexDescriptor, InferenceJobQueueDescriptor, LogicalType, ModelDescriptor,
    ModelKind, ModelProviderDescriptor, ModelProviderKind, ObjectId, ObjectKind, OwnedObject,
    OwnershipCatalog, PromptDescriptor, SystemCatalog, SystemCatalogSnapshot, TableDescriptor,
    TableStatisticsDescriptor, VectorSegmentDescriptor,
};
use coheryn_fulltext::{
    open_full_text_segment, publish_full_text_segment, Bm25Parameters, FieldId,
    FullTextBuildMetadata, FullTextDocument, FullTextError, FullTextField, FullTextIndex,
    FullTextPersistenceError, FullTextQuery, FullTextSegment, SearchMode,
};
use coheryn_heap::{RowMetadata, StoredValue};
use coheryn_hnsw::{
    build_graph, open_graph, publish_graph, search_graph, HnswBuildMetadata, HnswError, HnswGraph,
    HnswParameters, MAX_SEARCH_EF,
};
use coheryn_maintenance::{
    MaintenanceCoordinator, MaintenanceError, MaintenanceOptions, MaintenanceReport,
};
use coheryn_mvcc::{
    execute_recovery, IsolationLevel, RecoveryExecutionError, Snapshot, Transaction,
    TransactionManager, WalProtectedStore,
};
use coheryn_page::PageId;
use coheryn_sql::{
    bind, execute_batch as execute_adaptive_batch, execute_direct, execute_physical_batch,
    execute_physical_direct, lower, parse, physicalize_with_statistics, AdministrationCommand,
    BatchResult, BoundColumnDefinition, BoundHybridSearch, BoundTargetColumn, CancellationToken,
    CardinalityEstimate, ColumnStatistics, Diagnostic, DirectContext, DirectIndexDefinition,
    DirectRow, ExecutionBudget, ExecutionError, ExecutionMode, IndexEvidence, LogicalPlan,
    Parameters, PhysicalPlan, PlanningError, QueryResult, ScalarValue, StatisticsError,
    StatisticsProvider, TableStatistics,
};
use coheryn_storage::{CreateOptions, DatabaseFile, StorageError};
use coheryn_table::{TransactionalHeap, TransactionalHeapError};
use coheryn_types::RowId;
use coheryn_vector::{
    exact_scan_records, open_segment, publish_segment, selected_exact_kernel, DenseVector,
    ExactScanReport, ExactTopK, PublishedVectorRecord, TypedVector, VectorCandidate, VectorId,
    VectorRecord, VectorReference, VectorScanError, VectorSegmentError, VectorType,
};
use coheryn_wal::{RecordType, Wal, WalError, WalOptions};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::error::Error;
use std::ffi::OsString;
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use crate::admin::{
    AnalyzeReport, CandidateAuthorizationReport, DeepIntegrityReport, FullTextBuildReport,
    FullTextDropReport, FullTextFallbackReason, GovernedFullTextSearchReport,
    GovernedHybridSearchReport, GovernedVectorSearchReport, HnswBuildReport, HnswDropReport,
    HnswFallbackReason, HybridSearchOptions, ReindexReport, RuntimeVacuumReport, TableVacuumReport,
    VacuumOptions, VectorCompactionReport,
};
use crate::ai_jobs::{
    decode_job, encode_job, InferenceJob, InferenceJobError, InferenceJobFailure,
    InferenceJobLease, InferenceJobState, JOB_SCHEMA_VERSION,
};
use crate::backup::{
    create_bundle, ensure_bundle_destination, restore_bundle, BackupError, BackupReport,
    RestoreReport,
};
use crate::secondary_index::{decode_row_id, encode_key, encode_row_id, IndexCodecError};

/// Concrete embedded page store with write-ahead enforcement.
pub type EmbeddedStore = WalProtectedStore<DatabaseFile>;

/// Shared handle to one runtime-owned transactional table.
pub type RuntimeTable = Arc<TransactionalHeap<EmbeddedStore>>;

/// Shared handle to one runtime-owned secondary index.
pub type RuntimeIndex = Arc<BPlusTree<EmbeddedStore>>;

type RuntimeStatistics = HashMap<(ObjectId, u32), TableStatistics>;
type RuntimeModelProviders = HashMap<ObjectId, Arc<dyn ModelProvider>>;

#[derive(Clone)]
struct RuntimeJobQueue {
    descriptor: InferenceJobQueueDescriptor,
    heap: RuntimeTable,
    idempotency_index: RuntimeIndex,
}

/// Result family selected by a physical query plan.
pub enum PhysicalQueryResult<'a> {
    /// Materialized low-overhead direct result.
    Direct(QueryResult),
    /// Pull-based adaptive batch result.
    Batch(BatchResult<'a>),
}

/// User-authored column definition for catalog-backed table creation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ColumnDefinition {
    /// Authored column name.
    pub name: String,
    /// Persistent logical scalar type.
    pub logical_type: LogicalType,
    /// Whether SQL NULL is accepted.
    pub nullable: bool,
}

/// Non-secret provider metadata accepted by the M5A catalog lifecycle.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ModelProviderRegistration {
    /// Provider name under deterministic unquoted lookup semantics.
    pub name: String,
    /// Runtime adapter family.
    pub kind: ModelProviderKind,
    /// Optional local location or remote base endpoint without credentials.
    pub endpoint: Option<String>,
    /// Opaque external secret reference; raw credentials are forbidden.
    pub secret_reference: Option<String>,
}

/// Immutable model-version metadata accepted by the M5A catalog lifecycle.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ModelRegistration {
    /// Logical model family name.
    pub name: String,
    /// Semantic model role.
    pub kind: ModelKind,
    /// Immutable authored version label.
    pub version: String,
    /// SHA-256 identity of the exact artifact or remote contract.
    pub artifact_hash: ContentHash,
    /// Registered provider name.
    pub provider_name: String,
    /// External location, embedded key, or remote model identifier.
    pub location: String,
    /// Canonical provider-neutral input schema.
    pub input_schema: String,
    /// Canonical provider-neutral output schema.
    pub output_schema: String,
    /// Required dense output dimensions for embedding models.
    pub embedding_dimensions: Option<u32>,
    /// Semantic space produced by embedding models.
    pub vector_space_id: Option<coheryn_vector::VectorSpaceId>,
    /// Optional SPDX-style model license identifier.
    pub license_identifier: Option<String>,
}

/// Immutable prompt-version metadata accepted by the M5A catalog lifecycle.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PromptRegistration {
    /// Logical prompt family name.
    pub name: String,
    /// Immutable authored version label.
    pub version: String,
    /// Exact UTF-8 prompt template.
    pub content: String,
    /// Unique template input names in deterministic order.
    pub input_variables: Vec<String>,
    /// Canonical expected output schema.
    pub expected_output_schema: String,
}

/// Exact source dependency accepted when registering generated-value state.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GeneratedValueSourceRegistration {
    /// Source table name.
    pub table_name: String,
    /// Stable nonzero logical row identity.
    pub row_id: u64,
    /// Source column name.
    pub column_name: String,
    /// Nonzero application/source version observed by inference.
    pub source_version: u64,
    /// SHA-256 of canonical source bytes at that version.
    pub source_hash: ContentHash,
}

/// Exact optional prompt version used by one generated value.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GeneratedPromptReference {
    /// Prompt family name.
    pub name: String,
    /// Exact immutable version label.
    pub version: String,
}

/// Initial durable dependency metadata for one pending generated value.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GeneratedValueRegistration {
    /// Table containing the application-owned materialized output.
    pub output_table_name: String,
    /// Stable nonzero logical output row identity.
    pub output_row_id: u64,
    /// Output column name.
    pub output_column_name: String,
    /// Nonempty exact source dependency set.
    pub sources: Vec<GeneratedValueSourceRegistration>,
    /// Model family name.
    pub model_name: String,
    /// Exact immutable model version.
    pub model_version: String,
    /// Optional exact prompt version.
    pub prompt: Option<GeneratedPromptReference>,
    /// SHA-256 of canonical inference parameters.
    pub parameters_hash: ContentHash,
}

/// Completed generated-output identity and validation evidence.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GeneratedValueMaterialization {
    /// SHA-256 of canonical materialized output bytes.
    pub value_hash: ContentHash,
    /// Nonzero UTC Unix timestamp in microseconds.
    pub generated_at_unix_micros: u64,
    /// Successful or failed output validation outcome.
    pub validation: GeneratedValueValidation,
}

/// Durable inference obligation accepted inside an existing transaction.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct InferenceJobRegistration {
    /// Generated-value identity this work must produce.
    pub generated_value_id: ObjectId,
    /// Caller-derived SHA-256 idempotency key.
    pub idempotency_key: ContentHash,
    /// Maximum lease attempts from 1 through 100.
    pub max_attempts: u32,
    /// Nonzero creation time in UTC Unix microseconds.
    pub created_at_unix_micros: u64,
    /// Earliest eligible execution time, not earlier than creation.
    pub next_attempt_unix_micros: u64,
}

/// One exact, governed model invocation selected from the durable catalog.
#[derive(Clone, Copy, Debug)]
pub struct GovernedInferenceRequest<'a> {
    /// Model family name under deterministic unquoted lookup semantics.
    pub model_name: &'a str,
    /// Exact, case-sensitive immutable version label.
    pub model_version: &'a str,
    /// Canonically encoded provider-neutral input.
    pub input: &'a [u8],
    /// Explicit invocation resource limits.
    pub budget: InferenceBudget,
    /// Authorization for local-only or remote execution.
    pub egress_policy: DataEgressPolicy,
}

/// Cohesive transactional storage runtime for embedded applications.
pub struct TransactionalRuntime {
    database_path: PathBuf,
    pool: Arc<BufferPool<EmbeddedStore>>,
    transactions: Arc<TransactionManager>,
    wal: Arc<Mutex<Wal>>,
    maintenance: MaintenanceCoordinator<EmbeddedStore>,
    catalog: Mutex<Option<SystemCatalogSnapshot>>,
    tables: Mutex<HashMap<ObjectId, RuntimeTable>>,
    indexes: Mutex<HashMap<ObjectId, RuntimeIndex>>,
    statistics: Mutex<RuntimeStatistics>,
    model_providers: Mutex<RuntimeModelProviders>,
    job_queue: Mutex<Option<RuntimeJobQueue>>,
    catalog_serial: Mutex<()>,
    checkpoint_lsn: AtomicU64,
    legacy_catalog: bool,
}

impl TransactionalRuntime {
    /// Creates a database and its UUID-bound sibling WAL.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError`] when either durable file cannot be created.
    pub fn create(path: impl AsRef<Path>) -> Result<Self, RuntimeError> {
        Self::create_with_options(path, CreateOptions::default())
    }

    /// Creates a transactional runtime with explicit database and WAL options.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError`] for storage, WAL, buffer, or transaction initialization failure.
    pub fn create_with_options(
        path: impl AsRef<Path>,
        database_options: CreateOptions,
    ) -> Result<Self, RuntimeError> {
        let path = path.as_ref();
        let database = DatabaseFile::create(path, database_options)?;
        let wal = Arc::new(Mutex::new(Wal::create(
            wal_path(path),
            database.metadata().database_uuid,
            WalOptions::default(),
        )?));
        Self::assemble(path.to_path_buf(), database, wal)
    }

    /// Opens, recovers, and restores one transactional database/WAL pair.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError`] for incompatible/corrupt storage or WAL,
    /// recovery failure, or invalid restored transaction state.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, RuntimeError> {
        let path = path.as_ref();
        let mut database = DatabaseFile::open(path)?;
        let (mut wal, _) = Wal::open(wal_path(path), database.metadata().database_uuid)?;
        execute_recovery(&mut database, &mut wal)?;
        Self::assemble(path.to_path_buf(), database, Arc::new(Mutex::new(wal)))
    }

    /// Returns the shared buffer pool for transactional structures.
    pub fn buffer_pool(&self) -> Arc<BufferPool<EmbeddedStore>> {
        Arc::clone(&self.pool)
    }

    /// Returns the shared transaction manager.
    pub fn transactions(&self) -> Arc<TransactionManager> {
        Arc::clone(&self.transactions)
    }

    /// Opens the current durable ownership catalog, if initialized.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError`] for corrupt allocation metadata or catalog bytes.
    pub fn ownership_catalog(
        &self,
    ) -> Result<Option<OwnershipCatalog<EmbeddedStore>>, RuntimeError> {
        let root = self.pool.allocation_snapshot()?.catalog_root;
        if root.0 == 0 {
            Ok(None)
        } else {
            Ok(Some(OwnershipCatalog::open(Arc::clone(&self.pool), root)?))
        }
    }

    /// Opens the current relational system catalog, if initialized.
    ///
    /// A valid ownership-only M2 catalog returns `None` and remains available
    /// through [`Self::ownership_catalog`].
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError`] for corrupt allocation or catalog bytes.
    pub fn system_catalog(&self) -> Result<Option<SystemCatalog<EmbeddedStore>>, RuntimeError> {
        let root = self.pool.allocation_snapshot()?.catalog_root;
        if root.0 == 0 {
            Ok(None)
        } else {
            Ok(SystemCatalog::open_if_system(Arc::clone(&self.pool), root)?)
        }
    }

    /// Creates and durably registers a new table.
    ///
    /// The operation requires a clean transaction boundary. Publication is
    /// copy-on-write: failure before the catalog root switch leaves only safe,
    /// reclaimable orphan pages.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError`] for active transactions, invalid/duplicate
    /// schema metadata, identity exhaustion, or durable publication failure.
    pub fn create_table(
        &self,
        name: impl Into<String>,
        columns: Vec<ColumnDefinition>,
    ) -> Result<RuntimeTable, RuntimeError> {
        let _serial = self.lock_catalog_serial()?;
        let _clean = self.transactions.begin_clean_maintenance()?;
        if self.legacy_catalog {
            return Err(RuntimeError::LegacyCatalogRequiresMigration);
        }
        let mut catalog = self.lock_catalog()?;
        let mut next = catalog.clone().unwrap_or_else(empty_catalog);
        let object_id =
            ObjectId::new(next.next_object_id).ok_or(RuntimeError::IdentityExhausted)?;
        let next_object_id = next
            .next_object_id
            .checked_add(1)
            .ok_or(RuntimeError::IdentityExhausted)?;
        let table = Arc::new(TransactionalHeap::create(
            Arc::clone(&self.pool),
            Arc::clone(&self.transactions),
        )?);
        let descriptor = build_table_descriptor(
            &mut next,
            object_id,
            table.directory_root(),
            name.into(),
            columns,
        )?;
        next.generation = next
            .generation
            .checked_add(1)
            .ok_or(RuntimeError::IdentityExhausted)?;
        next.next_object_id = next_object_id;
        next.objects.push(table.ownership_descriptor(object_id)?);
        next.tables.push(descriptor);
        next.validate()?;
        table.flush()?;
        SystemCatalog::publish(Arc::clone(&self.pool), next.clone())?;
        self.lock_tables()?.insert(object_id, Arc::clone(&table));
        *catalog = Some(next);
        Ok(table)
    }

    /// Returns a shared table handle using deterministic unquoted-name lookup.
    ///
    /// Indexed tables reject raw handles because their mutations must pass
    /// through runtime-governed transactional SQL to maintain every index.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError::TableNotFound`] or a synchronization failure.
    pub fn open_table(&self, name: &str) -> Result<RuntimeTable, RuntimeError> {
        let _serial = self.lock_catalog_serial()?;
        let catalog = self.lock_catalog()?;
        let descriptor = catalog
            .as_ref()
            .and_then(|snapshot| snapshot.table(name))
            .ok_or_else(|| RuntimeError::TableNotFound(name.to_owned()))?;
        if catalog.as_ref().is_some_and(|snapshot| {
            snapshot
                .indexes
                .iter()
                .any(|index| index.table_id == descriptor.object_id)
                || snapshot
                    .full_text_indexes
                    .iter()
                    .any(|index| index.table_id == descriptor.object_id)
        }) {
            return Err(RuntimeError::TableRequiresGovernedAccess(name.to_owned()));
        }
        self.lock_tables()?
            .get(&descriptor.object_id)
            .cloned()
            .ok_or_else(|| RuntimeError::TableNotFound(name.to_owned()))
    }

    /// Returns all current table descriptors in stable object-ID order.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError`] if catalog synchronization was poisoned.
    pub fn list_tables(&self) -> Result<Vec<TableDescriptor>, RuntimeError> {
        Ok(self
            .lock_catalog()?
            .as_ref()
            .map_or_else(Vec::new, |snapshot| snapshot.tables.clone()))
    }

    /// Durably registers one provider identity without storing credentials.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError`] for invalid metadata, duplicate names, active
    /// transactions, identity exhaustion, or catalog publication failure.
    pub fn register_model_provider(
        &self,
        registration: ModelProviderRegistration,
    ) -> Result<ModelProviderDescriptor, RuntimeError> {
        self.publish_ai_mutation(move |snapshot| {
            let object_id = allocate_catalog_object_id(snapshot)?;
            let descriptor = ModelProviderDescriptor {
                object_id,
                name: registration.name,
                kind: registration.kind,
                endpoint: registration.endpoint,
                secret_reference: registration.secret_reference,
            };
            snapshot
                .ai_objects
                .push(AiCatalogObject::Provider(descriptor.clone()));
            Ok(descriptor)
        })
    }

    /// Durably registers one immutable model version against a provider identity.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError`] for a missing provider, invalid or duplicate
    /// metadata, active transactions, or catalog publication failure.
    pub fn register_model(
        &self,
        registration: ModelRegistration,
    ) -> Result<ModelDescriptor, RuntimeError> {
        self.publish_ai_mutation(move |snapshot| {
            let provider_id = snapshot
                .ai_objects
                .iter()
                .find_map(|object| match object {
                    AiCatalogObject::Provider(provider)
                        if provider
                            .name
                            .eq_ignore_ascii_case(&registration.provider_name) =>
                    {
                        Some(provider.object_id)
                    }
                    _ => None,
                })
                .ok_or_else(|| {
                    RuntimeError::AiObjectNotFound(registration.provider_name.clone())
                })?;
            let object_id = allocate_catalog_object_id(snapshot)?;
            let descriptor = ModelDescriptor {
                object_id,
                name: registration.name,
                kind: registration.kind,
                version: registration.version,
                artifact_hash: registration.artifact_hash,
                provider_id,
                location: registration.location,
                input_schema: registration.input_schema,
                output_schema: registration.output_schema,
                embedding_dimensions: registration.embedding_dimensions,
                vector_space_id: registration.vector_space_id,
                license_identifier: registration.license_identifier,
            };
            snapshot
                .ai_objects
                .push(AiCatalogObject::Model(descriptor.clone()));
            Ok(descriptor)
        })
    }

    /// Durably registers one immutable prompt version and computes its SHA-256 identity.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError`] for invalid or duplicate metadata, active
    /// transactions, identity exhaustion, or catalog publication failure.
    pub fn register_prompt(
        &self,
        registration: PromptRegistration,
    ) -> Result<PromptDescriptor, RuntimeError> {
        self.publish_ai_mutation(move |snapshot| {
            let object_id = allocate_catalog_object_id(snapshot)?;
            let content_hash = ContentHash::sha256(registration.content.as_bytes());
            let descriptor = PromptDescriptor {
                object_id,
                name: registration.name,
                version: registration.version,
                content: registration.content,
                content_hash,
                input_variables: registration.input_variables,
                expected_output_schema: registration.expected_output_schema,
            };
            snapshot
                .ai_objects
                .push(AiCatalogObject::Prompt(descriptor.clone()));
            Ok(descriptor)
        })
    }

    /// Returns providers in stable catalog identity order.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError`] if catalog synchronization is poisoned.
    pub fn list_model_providers(&self) -> Result<Vec<ModelProviderDescriptor>, RuntimeError> {
        Ok(self
            .lock_catalog()?
            .as_ref()
            .map_or_else(Vec::new, |catalog| {
                catalog
                    .ai_objects
                    .iter()
                    .filter_map(|object| match object {
                        AiCatalogObject::Provider(provider) => Some(provider.clone()),
                        _ => None,
                    })
                    .collect()
            }))
    }

    /// Returns immutable model versions in stable catalog identity order.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError`] if catalog synchronization is poisoned.
    pub fn list_models(&self) -> Result<Vec<ModelDescriptor>, RuntimeError> {
        Ok(self
            .lock_catalog()?
            .as_ref()
            .map_or_else(Vec::new, |catalog| {
                catalog
                    .ai_objects
                    .iter()
                    .filter_map(|object| match object {
                        AiCatalogObject::Model(model) => Some(model.clone()),
                        _ => None,
                    })
                    .collect()
            }))
    }

    /// Returns immutable prompt versions in stable catalog identity order.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError`] if catalog synchronization is poisoned.
    pub fn list_prompts(&self) -> Result<Vec<PromptDescriptor>, RuntimeError> {
        Ok(self
            .lock_catalog()?
            .as_ref()
            .map_or_else(Vec::new, |catalog| {
                catalog
                    .ai_objects
                    .iter()
                    .filter_map(|object| match object {
                        AiCatalogObject::Prompt(prompt) => Some(prompt.clone()),
                        _ => None,
                    })
                    .collect()
            }))
    }

    /// Durably registers one pending generated-value dependency identity.
    ///
    /// This metadata binds an application-owned output location to exact
    /// source, model, optional prompt, and parameter identities. It does not
    /// copy application payload bytes into the catalog.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError`] for missing names, duplicate active outputs,
    /// invalid dependencies, active transactions, or publication failure.
    pub fn register_generated_value(
        &self,
        registration: GeneratedValueRegistration,
    ) -> Result<GeneratedValueDescriptor, RuntimeError> {
        self.publish_ai_mutation(move |snapshot| {
            let (output_table_id, output_column_id) = resolve_named_column(
                snapshot,
                &registration.output_table_name,
                &registration.output_column_name,
            )?;
            let mut sources = registration
                .sources
                .into_iter()
                .map(|source| {
                    let (table_id, column_id) =
                        resolve_named_column(snapshot, &source.table_name, &source.column_name)?;
                    Ok(GeneratedValueSource {
                        table_id,
                        row_id: source.row_id,
                        column_id,
                        source_version: source.source_version,
                        source_hash: source.source_hash,
                    })
                })
                .collect::<Result<Vec<_>, RuntimeError>>()?;
            sources
                .sort_unstable_by_key(|source| (source.table_id, source.row_id, source.column_id));
            let model_id = resolve_model_id(
                snapshot,
                &registration.model_name,
                &registration.model_version,
            )?;
            let prompt_id = registration
                .prompt
                .as_ref()
                .map(|prompt| resolve_prompt_id(snapshot, &prompt.name, &prompt.version))
                .transpose()?;
            let descriptor = GeneratedValueDescriptor {
                object_id: allocate_catalog_object_id(snapshot)?,
                output_table_id,
                output_row_id: registration.output_row_id,
                output_column_id,
                sources,
                model_id,
                prompt_id,
                parameters_hash: registration.parameters_hash,
                state: GeneratedValueState::Pending,
                validation: GeneratedValueValidation::Pending,
                value_hash: None,
                generated_at_unix_micros: None,
            };
            snapshot
                .ai_objects
                .push(AiCatalogObject::GeneratedValue(descriptor.clone()));
            Ok(descriptor)
        })
    }

    /// Returns all generated-value descriptors in stable object-ID order.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError`] if catalog synchronization is poisoned.
    pub fn list_generated_values(&self) -> Result<Vec<GeneratedValueDescriptor>, RuntimeError> {
        Ok(self
            .lock_catalog()?
            .as_ref()
            .map_or_else(Vec::new, |catalog| {
                catalog
                    .ai_objects
                    .iter()
                    .filter_map(|object| match object {
                        AiCatalogObject::GeneratedValue(value) => Some(value.clone()),
                        _ => None,
                    })
                    .collect()
            }))
    }

    /// Moves a pending or retryable generated value to `RUNNING`.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError`] when the identity is absent, its transition is
    /// illegal, active transactions exist, or publication fails.
    pub fn begin_generated_value(
        &self,
        object_id: ObjectId,
    ) -> Result<GeneratedValueDescriptor, RuntimeError> {
        self.mutate_generated_value(object_id, |value| {
            if !matches!(
                value.state,
                GeneratedValueState::Pending | GeneratedValueState::FailedRetryable
            ) {
                return Err(invalid_generated_transition(
                    value,
                    GeneratedValueState::Running,
                ));
            }
            value.state = GeneratedValueState::Running;
            value.validation = GeneratedValueValidation::Pending;
            value.value_hash = None;
            value.generated_at_unix_micros = None;
            Ok(())
        })
    }

    /// Completes a running value as `CURRENT` or `QUARANTINED`.
    ///
    /// `Valid` and `NotRequired` validation publish `CURRENT`; `Invalid`
    /// publishes `QUARANTINED`. `Pending` is never a completed outcome.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError`] for invalid evidence or transition, missing
    /// identity, active transactions, or publication failure.
    pub fn complete_generated_value(
        &self,
        object_id: ObjectId,
        materialization: GeneratedValueMaterialization,
    ) -> Result<GeneratedValueDescriptor, RuntimeError> {
        self.mutate_generated_value(object_id, |value| {
            let next = match materialization.validation {
                GeneratedValueValidation::Valid | GeneratedValueValidation::NotRequired => {
                    GeneratedValueState::Current
                }
                GeneratedValueValidation::Invalid => GeneratedValueState::Quarantined,
                GeneratedValueValidation::Pending => {
                    return Err(RuntimeError::InvalidGeneratedValueMaterialization)
                }
            };
            if value.state != GeneratedValueState::Running {
                return Err(invalid_generated_transition(value, next));
            }
            if materialization.generated_at_unix_micros == 0 {
                return Err(RuntimeError::InvalidGeneratedValueMaterialization);
            }
            value.state = next;
            value.validation = materialization.validation;
            value.value_hash = Some(materialization.value_hash);
            value.generated_at_unix_micros = Some(materialization.generated_at_unix_micros);
            Ok(())
        })
    }

    /// Records a retryable or permanent failure for a running generated value.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError`] for an absent identity, illegal transition,
    /// active transactions, or publication failure.
    pub fn fail_generated_value(
        &self,
        object_id: ObjectId,
        retryable: bool,
    ) -> Result<GeneratedValueDescriptor, RuntimeError> {
        self.mutate_generated_value(object_id, |value| {
            let next = if retryable {
                GeneratedValueState::FailedRetryable
            } else {
                GeneratedValueState::Failed
            };
            if value.state != GeneratedValueState::Running {
                return Err(invalid_generated_transition(value, next));
            }
            value.state = next;
            value.validation = GeneratedValueValidation::Pending;
            value.value_hash = None;
            value.generated_at_unix_micros = None;
            Ok(())
        })
    }

    /// Permanently supersedes one generated-value identity.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError`] for an absent/already superseded identity,
    /// active transactions, or publication failure.
    pub fn supersede_generated_value(
        &self,
        object_id: ObjectId,
    ) -> Result<GeneratedValueDescriptor, RuntimeError> {
        self.mutate_generated_value(object_id, |value| {
            if value.state == GeneratedValueState::Superseded {
                return Err(invalid_generated_transition(
                    value,
                    GeneratedValueState::Superseded,
                ));
            }
            value.state = GeneratedValueState::Superseded;
            Ok(())
        })
    }

    /// Invalidates generated values that depend on one source location.
    ///
    /// Materialized values become `STALE_SOURCE`; nonmaterialized active work
    /// becomes `SUPERSEDED`. Already superseded records remain unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError`] for missing names, active transactions, or publication failure.
    pub fn invalidate_generated_values_for_source(
        &self,
        table_name: &str,
        row_id: u64,
        column_name: &str,
    ) -> Result<usize, RuntimeError> {
        let table_name = table_name.to_owned();
        let column_name = column_name.to_owned();
        self.publish_ai_mutation(move |snapshot| {
            let (table_id, column_id) = resolve_named_column(snapshot, &table_name, &column_name)?;
            Ok(invalidate_generated_values(
                snapshot,
                |value| {
                    value.sources.iter().any(|source| {
                        source.table_id == table_id
                            && source.row_id == row_id
                            && source.column_id == column_id
                    })
                },
                GeneratedValueState::StaleSource,
            ))
        })
    }

    /// Invalidates generated values selected through one exact model version.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError`] for a missing model, active transactions, or publication failure.
    pub fn invalidate_generated_values_for_model(
        &self,
        name: &str,
        version: &str,
    ) -> Result<usize, RuntimeError> {
        let name = name.to_owned();
        let version = version.to_owned();
        self.publish_ai_mutation(move |snapshot| {
            let model_id = resolve_model_id(snapshot, &name, &version)?;
            Ok(invalidate_generated_values(
                snapshot,
                |value| value.model_id == model_id,
                GeneratedValueState::StaleModel,
            ))
        })
    }

    /// Invalidates generated values selected through one exact prompt version.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError`] for a missing prompt, active transactions, or publication failure.
    pub fn invalidate_generated_values_for_prompt(
        &self,
        name: &str,
        version: &str,
    ) -> Result<usize, RuntimeError> {
        let name = name.to_owned();
        let version = version.to_owned();
        self.publish_ai_mutation(move |snapshot| {
            let prompt_id = resolve_prompt_id(snapshot, &name, &version)?;
            Ok(invalidate_generated_values(
                snapshot,
                |value| value.prompt_id == Some(prompt_id),
                GeneratedValueState::StalePrompt,
            ))
        })
    }

    /// Creates the singleton transactional inference queue and idempotency index.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError`] for an existing queue, active transactions,
    /// storage/catalog failure, or poisoned synchronization.
    pub fn initialize_inference_job_queue(
        &self,
    ) -> Result<InferenceJobQueueDescriptor, RuntimeError> {
        let _serial = self.lock_catalog_serial()?;
        let probe = self.transactions.begin_clean_maintenance()?;
        drop(probe);
        if self.legacy_catalog {
            return Err(RuntimeError::LegacyCatalogRequiresMigration);
        }
        if self.lock_job_queue()?.is_some() {
            return Err(RuntimeError::InferenceJobQueueAlreadyInitialized);
        }
        let heap = Arc::new(TransactionalHeap::create(
            Arc::clone(&self.pool),
            Arc::clone(&self.transactions),
        )?);
        let idempotency_index = Arc::new(BPlusTree::create(
            Arc::clone(&self.pool),
            Arc::clone(&self.transactions),
        )?);
        heap.flush()?;
        idempotency_index.flush()?;
        let _clean = self.transactions.begin_clean_maintenance()?;
        let mut catalog = self.lock_catalog()?;
        let mut next = catalog.clone().unwrap_or_else(empty_catalog);
        let object_id = allocate_catalog_object_id(&mut next)?;
        let storage_id = allocate_catalog_object_id(&mut next)?;
        let descriptor = InferenceJobQueueDescriptor {
            object_id,
            storage_id,
            heap_root: heap.directory_root(),
            idempotency_index_root: idempotency_index.root_page(),
        };
        let mut pages = heap.reachable_pages()?;
        pages.extend(idempotency_index.reachable_pages()?);
        pages.sort_unstable();
        pages.dedup();
        next.objects.push(OwnedObject {
            object_id: storage_id,
            kind: ObjectKind::AiJobQueue,
            root: descriptor.heap_root,
            pages,
        });
        next.ai_objects.push(AiCatalogObject::JobQueue(descriptor));
        next.objects.sort_by_key(|object| object.object_id);
        next.ai_objects.sort_by_key(AiCatalogObject::object_id);
        next.generation = next
            .generation
            .checked_add(1)
            .ok_or(RuntimeError::IdentityExhausted)?;
        next.validate()?;
        SystemCatalog::publish(Arc::clone(&self.pool), next.clone())?;
        *catalog = Some(next);
        *self.lock_job_queue()? = Some(RuntimeJobQueue {
            descriptor,
            heap,
            idempotency_index,
        });
        Ok(descriptor)
    }

    /// Enqueues an idempotent obligation inside the caller's active transaction.
    ///
    /// Source/application mutations performed through the same transaction and
    /// this job become visible or disappear together at commit/abort.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError`] for invalid timing/attempts, missing generated
    /// identity or queue, duplicate idempotency key, or transactional failure.
    pub fn enqueue_inference_job(
        &self,
        transaction: Transaction,
        registration: InferenceJobRegistration,
    ) -> Result<InferenceJob, RuntimeError> {
        if registration.max_attempts == 0
            || registration.max_attempts > 100
            || registration.created_at_unix_micros == 0
            || registration.next_attempt_unix_micros < registration.created_at_unix_micros
        {
            return Err(RuntimeError::InvalidInferenceJobTiming);
        }
        let dependency_hash = {
            let catalog = self.lock_catalog()?;
            let generated =
                find_generated_value(catalog.as_ref(), registration.generated_value_id)?;
            if generated.state != GeneratedValueState::Pending {
                return Err(invalid_generated_transition(
                    generated,
                    GeneratedValueState::Pending,
                ));
            }
            generated_dependency_hash(generated)
        };
        let queue = self.open_job_queue()?;
        if !queue
            .idempotency_index
            .get(transaction.snapshot, &registration.idempotency_key.bytes())?
            .is_empty()
        {
            return Err(RuntimeError::InferenceJobAlreadyExists);
        }
        let mut job = InferenceJob {
            job_id: RowId::new(1).ok_or(RuntimeError::IdentityExhausted)?,
            generated_value_id: registration.generated_value_id,
            idempotency_key: registration.idempotency_key,
            dependency_hash,
            state: InferenceJobState::Pending,
            lease_owner: None,
            lease_epoch: 0,
            lease_expires_unix_micros: 0,
            attempts: 0,
            max_attempts: registration.max_attempts,
            next_attempt_unix_micros: registration.next_attempt_unix_micros,
            last_failure: None,
            created_at_unix_micros: registration.created_at_unix_micros,
            updated_at_unix_micros: registration.created_at_unix_micros,
        };
        let values = encode_job(&job)?;
        let job_id = queue.heap.insert(
            transaction,
            RowMetadata {
                schema_version: JOB_SCHEMA_VERSION,
                ..RowMetadata::default()
            },
            &values,
        )?;
        queue.idempotency_index.insert(
            transaction,
            &registration.idempotency_key.bytes(),
            &job_id.get().to_le_bytes(),
        )?;
        job.job_id = job_id;
        Ok(job)
    }

    /// Lists jobs visible at one explicit MVCC snapshot.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError`] for an absent queue or corrupt job row.
    pub fn list_inference_jobs(
        &self,
        snapshot: Snapshot,
    ) -> Result<Vec<InferenceJob>, RuntimeError> {
        self.open_job_queue()?
            .heap
            .scan(snapshot)?
            .into_iter()
            .map(|(row_id, record)| decode_job(row_id, &record).map_err(RuntimeError::from))
            .collect()
    }

    /// Claims the first eligible job with a fenced, expiring lease.
    ///
    /// Expired running jobs are reclaimed after restart. Exhausted expired jobs
    /// become permanently failed instead of remaining stuck.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError`] for invalid time/worker data or transactional failure.
    pub fn claim_inference_job(
        &self,
        worker_id: &str,
        now_unix_micros: u64,
        lease_duration_micros: u64,
    ) -> Result<Option<InferenceJobLease>, RuntimeError> {
        if !valid_job_worker(worker_id) || now_unix_micros == 0 || lease_duration_micros == 0 {
            return Err(RuntimeError::InvalidInferenceJobTiming);
        }
        let lease_expires = now_unix_micros
            .checked_add(lease_duration_micros)
            .ok_or(RuntimeError::InvalidInferenceJobTiming)?;
        let queue = self.open_job_queue()?;
        let transaction = self.transactions.begin(IsolationLevel::Snapshot)?;
        let result = (|| {
            let mut selected = None;
            for (job_id, record) in queue.heap.scan(transaction.snapshot)? {
                let mut job = decode_job(job_id, &record)?;
                let eligible = matches!(
                    job.state,
                    InferenceJobState::Pending | InferenceJobState::FailedRetryable
                ) && job.next_attempt_unix_micros <= now_unix_micros
                    || job.state == InferenceJobState::Running
                        && job.lease_expires_unix_micros <= now_unix_micros;
                if !eligible {
                    continue;
                }
                if job.attempts >= job.max_attempts {
                    job.state = InferenceJobState::FailedPermanent;
                    job.lease_owner = None;
                    job.lease_expires_unix_micros = 0;
                    job.next_attempt_unix_micros = 0;
                    job.last_failure = Some(InferenceJobFailure::Internal);
                    job.updated_at_unix_micros = now_unix_micros;
                    update_job(&queue, transaction, &job)?;
                    continue;
                }
                job.state = InferenceJobState::Running;
                job.lease_owner = Some(worker_id.to_owned());
                job.lease_epoch = job
                    .lease_epoch
                    .checked_add(1)
                    .ok_or(RuntimeError::IdentityExhausted)?;
                job.lease_expires_unix_micros = lease_expires;
                job.attempts += 1;
                job.next_attempt_unix_micros = 0;
                job.last_failure = None;
                job.updated_at_unix_micros = now_unix_micros;
                update_job(&queue, transaction, &job)?;
                selected = Some(InferenceJobLease {
                    worker_id: worker_id.to_owned(),
                    lease_epoch: job.lease_epoch,
                    job,
                });
                break;
            }
            Ok::<_, RuntimeError>(selected)
        })();
        finish_internal_transaction(&self.transactions, transaction, result)
    }

    /// Renews one unexpired fenced lease.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError`] when the lease is stale/expired or persistence fails.
    pub fn renew_inference_job_lease(
        &self,
        lease: &InferenceJobLease,
        now_unix_micros: u64,
        lease_duration_micros: u64,
    ) -> Result<InferenceJobLease, RuntimeError> {
        let expires = now_unix_micros
            .checked_add(lease_duration_micros)
            .filter(|_| now_unix_micros != 0 && lease_duration_micros != 0)
            .ok_or(RuntimeError::InvalidInferenceJobTiming)?;
        let job = self.mutate_leased_job(lease, now_unix_micros, |job| {
            job.lease_expires_unix_micros = expires;
            Ok(())
        })?;
        Ok(InferenceJobLease {
            worker_id: lease.worker_id.clone(),
            lease_epoch: lease.lease_epoch,
            job,
        })
    }

    /// Completes a leased job after exact dependency/source validation.
    ///
    /// A mismatch durably marks the job `SUPERSEDED`; no stale result is accepted.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError`] for a stale lease, absent identity, or persistence failure.
    pub fn complete_inference_job(
        &self,
        lease: &InferenceJobLease,
        observed_dependency_hash: ContentHash,
        now_unix_micros: u64,
    ) -> Result<InferenceJob, RuntimeError> {
        let catalog_hash = {
            let catalog = self.lock_catalog()?;
            find_generated_value(catalog.as_ref(), lease.job.generated_value_id)
                .ok()
                .filter(|value| value.state == GeneratedValueState::Pending)
                .map(generated_dependency_hash)
        };
        self.mutate_leased_job(lease, now_unix_micros, |job| {
            job.state = if catalog_hash == Some(job.dependency_hash)
                && observed_dependency_hash == job.dependency_hash
            {
                InferenceJobState::Succeeded
            } else {
                InferenceJobState::Superseded
            };
            clear_job_lease(job);
            Ok(())
        })
    }

    /// Records retryable/backoff or permanent failure for a leased job.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError`] for a stale lease, invalid retry timing, or persistence failure.
    pub fn fail_inference_job(
        &self,
        lease: &InferenceJobLease,
        failure: InferenceJobFailure,
        retry_delay_micros: Option<u64>,
        now_unix_micros: u64,
    ) -> Result<InferenceJob, RuntimeError> {
        self.mutate_leased_job(lease, now_unix_micros, |job| {
            clear_job_lease(job);
            job.last_failure = Some(failure);
            if let Some(delay) =
                retry_delay_micros.filter(|delay| *delay != 0 && job.attempts < job.max_attempts)
            {
                job.state = InferenceJobState::FailedRetryable;
                job.next_attempt_unix_micros = now_unix_micros
                    .checked_add(delay)
                    .ok_or(RuntimeError::InvalidInferenceJobTiming)?;
            } else {
                job.state = InferenceJobState::FailedPermanent;
                job.next_attempt_unix_micros = 0;
            }
            Ok(())
        })
    }

    /// Administratively cancels one nonterminal obligation.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError`] for an absent/terminal job or persistence failure.
    pub fn cancel_inference_job(
        &self,
        job_id: RowId,
        now_unix_micros: u64,
    ) -> Result<InferenceJob, RuntimeError> {
        self.transition_inference_job(job_id, now_unix_micros, |job| {
            if matches!(
                job.state,
                InferenceJobState::Succeeded
                    | InferenceJobState::FailedPermanent
                    | InferenceJobState::Cancelled
                    | InferenceJobState::Superseded
            ) {
                return Err(RuntimeError::InvalidInferenceJobTransition);
            }
            job.state = InferenceJobState::Cancelled;
            job.last_failure = None;
            clear_job_lease(job);
            Ok(())
        })
    }

    /// Supersedes every nonterminal obligation for one generated-value identity.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError`] for invalid time, missing queue, or persistence failure.
    pub fn supersede_inference_jobs(
        &self,
        generated_value_id: ObjectId,
        now_unix_micros: u64,
    ) -> Result<usize, RuntimeError> {
        if now_unix_micros == 0 {
            return Err(RuntimeError::InvalidInferenceJobTiming);
        }
        let queue = self.open_job_queue()?;
        let transaction = self.transactions.begin(IsolationLevel::Snapshot)?;
        let result = (|| {
            let mut changed = 0;
            for (job_id, record) in queue.heap.scan(transaction.snapshot)? {
                let mut job = decode_job(job_id, &record)?;
                if job.generated_value_id != generated_value_id
                    || matches!(
                        job.state,
                        InferenceJobState::Succeeded
                            | InferenceJobState::FailedPermanent
                            | InferenceJobState::Cancelled
                            | InferenceJobState::Superseded
                    )
                {
                    continue;
                }
                job.state = InferenceJobState::Superseded;
                job.last_failure = None;
                job.updated_at_unix_micros = now_unix_micros;
                clear_job_lease(&mut job);
                update_job(&queue, transaction, &job)?;
                changed += 1;
            }
            Ok(changed)
        })();
        finish_internal_transaction(&self.transactions, transaction, result)
    }

    fn transition_inference_job(
        &self,
        job_id: RowId,
        now_unix_micros: u64,
        mutation: impl FnOnce(&mut InferenceJob) -> Result<(), RuntimeError>,
    ) -> Result<InferenceJob, RuntimeError> {
        if now_unix_micros == 0 {
            return Err(RuntimeError::InvalidInferenceJobTiming);
        }
        let queue = self.open_job_queue()?;
        let transaction = self.transactions.begin(IsolationLevel::Snapshot)?;
        let result = (|| {
            let record = queue
                .heap
                .get(transaction.snapshot, job_id)
                .map_err(|_| RuntimeError::InferenceJobNotFound(job_id))?;
            let mut job = decode_job(job_id, &record)?;
            mutation(&mut job)?;
            job.updated_at_unix_micros = now_unix_micros;
            update_job(&queue, transaction, &job)?;
            Ok(job)
        })();
        finish_internal_transaction(&self.transactions, transaction, result)
    }

    /// Attaches a process-local adapter to one durable provider identity.
    ///
    /// Adapter instances and credentials are intentionally not durable. A
    /// reopened runtime must attach its adapters again before inference.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError`] when the provider is absent, capabilities are
    /// invalid, the adapter family disagrees with its catalog identity, or
    /// synchronization is poisoned.
    pub fn attach_model_provider(
        &self,
        provider_name: &str,
        provider: Arc<dyn ModelProvider>,
    ) -> Result<(), RuntimeError> {
        let _serial = self.lock_catalog_serial()?;
        let descriptor = self
            .lock_catalog()?
            .as_ref()
            .and_then(|catalog| {
                catalog.ai_objects.iter().find_map(|object| match object {
                    AiCatalogObject::Provider(descriptor)
                        if descriptor.name.eq_ignore_ascii_case(provider_name) =>
                    {
                        Some(descriptor.clone())
                    }
                    _ => None,
                })
            })
            .ok_or_else(|| RuntimeError::AiObjectNotFound(provider_name.to_owned()))?;
        let capabilities = provider.capabilities();
        capabilities.validate()?;
        if capabilities.provider_kind != descriptor.kind {
            return Err(RuntimeError::Inference(
                InferenceError::ProviderKindMismatch,
            ));
        }
        self.lock_model_providers()?
            .insert(descriptor.object_id, provider);
        Ok(())
    }

    /// Detaches a process-local adapter without changing durable metadata.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError`] when the provider is absent or synchronization is poisoned.
    pub fn detach_model_provider(&self, provider_name: &str) -> Result<(), RuntimeError> {
        let descriptor = self
            .lock_catalog()?
            .as_ref()
            .and_then(|catalog| {
                catalog.ai_objects.iter().find_map(|object| match object {
                    AiCatalogObject::Provider(descriptor)
                        if descriptor.name.eq_ignore_ascii_case(provider_name) =>
                    {
                        Some(descriptor.clone())
                    }
                    _ => None,
                })
            })
            .ok_or_else(|| RuntimeError::AiObjectNotFound(provider_name.to_owned()))?;
        self.lock_model_providers()?.remove(&descriptor.object_id);
        Ok(())
    }

    /// Executes one exact catalog model through an attached governed adapter.
    ///
    /// Catalog and adapter locks are released before secret resolution and
    /// inference. The call does not hold database latches or a write lock and
    /// does not create a transactional AI obligation.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError`] for missing identities/adapters or any governed
    /// capability, egress, secret, limit, cancellation, identity, or provider failure.
    pub fn infer_model(
        &self,
        request: GovernedInferenceRequest<'_>,
        secret_resolver: &dyn SecretResolver,
        cancellation: &InferenceCancellationToken,
    ) -> Result<InferenceReport, RuntimeError> {
        let (model, provider_descriptor) = {
            let catalog = self.lock_catalog()?;
            let catalog = catalog.as_ref().ok_or_else(|| {
                RuntimeError::AiObjectNotFound(format!(
                    "{}@{}",
                    request.model_name, request.model_version
                ))
            })?;
            let model = catalog
                .ai_objects
                .iter()
                .find_map(|object| match object {
                    AiCatalogObject::Model(model)
                        if model.name.eq_ignore_ascii_case(request.model_name)
                            && model.version == request.model_version =>
                    {
                        Some(model.clone())
                    }
                    _ => None,
                })
                .ok_or_else(|| {
                    RuntimeError::AiObjectNotFound(format!(
                        "{}@{}",
                        request.model_name, request.model_version
                    ))
                })?;
            let provider_descriptor = catalog
                .ai_objects
                .iter()
                .find_map(|object| match object {
                    AiCatalogObject::Provider(provider)
                        if provider.object_id == model.provider_id =>
                    {
                        Some(provider.clone())
                    }
                    _ => None,
                })
                .ok_or(RuntimeError::IntegrityViolation(
                    "model provider identity is absent",
                ))?;
            (model, provider_descriptor)
        };
        let provider = self
            .lock_model_providers()?
            .get(&provider_descriptor.object_id)
            .cloned()
            .ok_or_else(|| {
                RuntimeError::ModelProviderNotAttached(provider_descriptor.name.clone())
            })?;
        Ok(execute_inference(
            provider.as_ref(),
            InferenceExecution {
                provider_descriptor: &provider_descriptor,
                model: &model,
                input: request.input,
                budget: request.budget,
                egress_policy: request.egress_policy,
                secret_resolver,
                cancellation,
            },
        )?)
    }

    /// Drops one exact immutable model version.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError`] when the version is absent or publication fails.
    pub fn drop_model(&self, name: &str, version: &str) -> Result<(), RuntimeError> {
        let name = name.to_owned();
        let version = version.to_owned();
        self.publish_ai_mutation(move |snapshot| {
            let model_id = resolve_model_id(snapshot, &name, &version)?;
            if snapshot.ai_objects.iter().any(
                |object| matches!(object, AiCatalogObject::GeneratedValue(value) if value.model_id == model_id),
            ) {
                return Err(RuntimeError::AiObjectInUse(format!("{name}@{version}")));
            }
            snapshot.ai_objects.retain(|object| {
                !matches!(object, AiCatalogObject::Model(model)
                    if model.name.eq_ignore_ascii_case(&name) && model.version == version)
            });
            Ok(())
        })
    }

    /// Drops one exact immutable prompt version.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError`] when the version is absent or publication fails.
    pub fn drop_prompt(&self, name: &str, version: &str) -> Result<(), RuntimeError> {
        let name = name.to_owned();
        let version = version.to_owned();
        self.publish_ai_mutation(move |snapshot| {
            let prompt_id = resolve_prompt_id(snapshot, &name, &version)?;
            if snapshot.ai_objects.iter().any(
                |object| matches!(object, AiCatalogObject::GeneratedValue(value) if value.prompt_id == Some(prompt_id)),
            ) {
                return Err(RuntimeError::AiObjectInUse(format!("{name}@{version}")));
            }
            snapshot.ai_objects.retain(|object| {
                !matches!(object, AiCatalogObject::Prompt(prompt)
                    if prompt.name.eq_ignore_ascii_case(&name) && prompt.version == version)
            });
            Ok(())
        })
    }

    /// Drops one provider only when no model version references it.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError`] when the provider is absent, referenced, or publication fails.
    pub fn drop_model_provider(&self, name: &str) -> Result<(), RuntimeError> {
        let name = name.to_owned();
        let provider_id = self.publish_ai_mutation(move |snapshot| {
            let provider_id = snapshot
                .ai_objects
                .iter()
                .find_map(|object| match object {
                    AiCatalogObject::Provider(provider)
                        if provider.name.eq_ignore_ascii_case(&name) =>
                    {
                        Some(provider.object_id)
                    }
                    _ => None,
                })
                .ok_or_else(|| RuntimeError::AiObjectNotFound(name.clone()))?;
            if snapshot.ai_objects.iter().any(
                |object| matches!(object, AiCatalogObject::Model(model) if model.provider_id == provider_id),
            ) {
                return Err(RuntimeError::AiObjectInUse(name));
            }
            snapshot
                .ai_objects
                .retain(|object| object.object_id() != provider_id);
            Ok(provider_id)
        })?;
        self.lock_model_providers()?.remove(&provider_id);
        Ok(())
    }

    /// Creates, synchronizes, and catalog-registers one authoritative vector record.
    ///
    /// The returned reference is issued only after both the immutable segment
    /// chain and its ownership/type descriptor are durable. A later transaction
    /// may therefore store the reference without exposing partial vector bytes.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError`] for active transactions, identity exhaustion,
    /// vector/type mismatch, segment I/O, or catalog publication failure.
    #[allow(clippy::too_many_lines)] // One ordered copy-on-write publication transaction.
    pub fn create_vector_record(
        &self,
        vector_type: VectorType,
        source_hash: [u8; 32],
        vector: DenseVector,
    ) -> Result<PublishedVectorRecord, RuntimeError> {
        let _serial = self.lock_catalog_serial()?;
        let _clean = self.transactions.begin_clean_maintenance()?;
        if self.legacy_catalog {
            return Err(RuntimeError::LegacyCatalogRequiresMigration);
        }
        let mut catalog = self.lock_catalog()?;
        let mut next = catalog.clone().unwrap_or_else(empty_catalog);
        let existing = next
            .vector_segments
            .iter()
            .rposition(|segment| segment.vector_type == vector_type);
        let (object_id, reference, published, replacing) = if let Some(position) = existing {
            let descriptor = next.vector_segments[position];
            let (mut records, _) = open_segment(&self.pool, descriptor.root)?;
            let next_vector_id = records
                .iter()
                .map(|record| record.reference().vector_id().get())
                .max()
                .unwrap_or(0)
                .checked_add(1)
                .and_then(VectorId::new)
                .ok_or(RuntimeError::IdentityExhausted)?;
            let reference = VectorReference::new(descriptor.object_id.get(), next_vector_id, 1)
                .ok_or(RuntimeError::IdentityExhausted)?;
            let record = VectorRecord::new(reference, vector_type, source_hash, vector.clone())
                .map_err(VectorSegmentError::Record)?;
            records.push(record);
            match publish_segment(&self.pool, descriptor.object_id.get(), &records) {
                Ok(published) => (descriptor.object_id, reference, published, Some(position)),
                Err(VectorSegmentError::SegmentTooLarge | VectorSegmentError::TooManyRecords) => {
                    let object_id = ObjectId::new(next.next_object_id)
                        .ok_or(RuntimeError::IdentityExhausted)?;
                    next.next_object_id = next
                        .next_object_id
                        .checked_add(1)
                        .ok_or(RuntimeError::IdentityExhausted)?;
                    let reference = VectorReference::new(
                        object_id.get(),
                        VectorId::new(1).ok_or(RuntimeError::IdentityExhausted)?,
                        1,
                    )
                    .ok_or(RuntimeError::IdentityExhausted)?;
                    let record = VectorRecord::new(reference, vector_type, source_hash, vector)
                        .map_err(VectorSegmentError::Record)?;
                    let published = publish_segment(&self.pool, object_id.get(), &[record])?;
                    (object_id, reference, published, None)
                }
                Err(error) => return Err(error.into()),
            }
        } else {
            let object_id =
                ObjectId::new(next.next_object_id).ok_or(RuntimeError::IdentityExhausted)?;
            next.next_object_id = next
                .next_object_id
                .checked_add(1)
                .ok_or(RuntimeError::IdentityExhausted)?;
            let reference = VectorReference::new(
                object_id.get(),
                VectorId::new(1).ok_or(RuntimeError::IdentityExhausted)?,
                1,
            )
            .ok_or(RuntimeError::IdentityExhausted)?;
            let record = VectorRecord::new(reference, vector_type, source_hash, vector)
                .map_err(VectorSegmentError::Record)?;
            let published = publish_segment(&self.pool, object_id.get(), &[record])?;
            (object_id, reference, published, None)
        };
        let mut ownership_pages = published.pages.clone();
        ownership_pages.sort_unstable();
        next.generation = next
            .generation
            .checked_add(1)
            .ok_or(RuntimeError::IdentityExhausted)?;
        if let Some(position) = replacing {
            next.vector_segments[position].root = published.root;
            let owner = next
                .objects
                .iter_mut()
                .find(|owner| owner.object_id == object_id)
                .ok_or(RuntimeError::IntegrityViolation(
                    "vector segment has no ownership descriptor",
                ))?;
            owner.root = published.root;
            owner.pages = ownership_pages;
        } else {
            next.objects.push(OwnedObject {
                object_id,
                kind: ObjectKind::VectorSegment,
                root: published.root,
                pages: ownership_pages,
            });
            next.vector_segments.push(VectorSegmentDescriptor {
                object_id,
                root: published.root,
                vector_type,
            });
        }
        next.validate()?;
        SystemCatalog::publish(Arc::clone(&self.pool), next.clone())?;
        *catalog = Some(next);
        Ok(PublishedVectorRecord {
            root: published.root,
            pages: published.pages,
            reference,
        })
    }

    /// Resolves and fully validates one catalog-owned vector reference.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError`] when the segment is absent, its catalog type or
    /// root disagrees, or any page/record validation fails.
    pub fn open_vector_record(
        &self,
        reference: VectorReference,
    ) -> Result<VectorRecord, RuntimeError> {
        let object_id = ObjectId::new(reference.segment_id())
            .ok_or(RuntimeError::VectorNotFound(reference.segment_id()))?;
        let descriptor = self
            .lock_catalog()?
            .as_ref()
            .and_then(|catalog| {
                catalog
                    .vector_segments
                    .iter()
                    .find(|segment| segment.object_id == object_id)
                    .copied()
            })
            .ok_or(RuntimeError::VectorNotFound(reference.segment_id()))?;
        let (records, _) = open_segment(&self.pool, descriptor.root)?;
        let record = records
            .into_iter()
            .find(|record| record.reference() == reference)
            .ok_or(RuntimeError::VectorGenerationNotFound(reference))?;
        if record.vector_type() != descriptor.vector_type {
            return Err(RuntimeError::IntegrityViolation(
                "vector record disagrees with catalog metadata",
            ));
        }
        Ok(record)
    }

    /// Appends a new immutable generation for one stable logical vector.
    ///
    /// The current segment is decoded and copied with the replacement into a
    /// new synchronized root. The catalog root switches only after that root
    /// is complete; every older generation remains resolvable until governed
    /// compaction proves it is no longer referenced by any physical row version.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError`] when `current` is absent or not the latest
    /// generation, the replacement violates the segment type, capacity is
    /// exhausted, or durable publication fails.
    pub fn replace_vector_record(
        &self,
        current: VectorReference,
        source_hash: [u8; 32],
        vector: DenseVector,
    ) -> Result<PublishedVectorRecord, RuntimeError> {
        let _serial = self.lock_catalog_serial()?;
        let _clean = self.transactions.begin_clean_maintenance()?;
        if self.legacy_catalog {
            return Err(RuntimeError::LegacyCatalogRequiresMigration);
        }
        let object_id = ObjectId::new(current.segment_id())
            .ok_or(RuntimeError::VectorNotFound(current.segment_id()))?;
        let mut catalog = self.lock_catalog()?;
        let mut next = catalog.clone().unwrap_or_else(empty_catalog);
        let position = next
            .vector_segments
            .iter()
            .position(|segment| segment.object_id == object_id)
            .ok_or(RuntimeError::VectorNotFound(current.segment_id()))?;
        let descriptor = next.vector_segments[position];
        let (mut records, _) = open_segment(&self.pool, descriptor.root)?;
        let latest = records
            .iter()
            .filter(|record| record.reference().vector_id() == current.vector_id())
            .map(VectorRecord::reference)
            .max()
            .ok_or(RuntimeError::VectorGenerationNotFound(current))?;
        if latest != current {
            return Err(RuntimeError::StaleVectorGeneration {
                requested: current,
                latest,
            });
        }
        let generation = current
            .generation()
            .checked_add(1)
            .ok_or(RuntimeError::IdentityExhausted)?;
        let reference = VectorReference::new(current.segment_id(), current.vector_id(), generation)
            .ok_or(RuntimeError::IdentityExhausted)?;
        records.push(
            VectorRecord::new(reference, descriptor.vector_type, source_hash, vector)
                .map_err(VectorSegmentError::Record)?,
        );
        records.sort_unstable_by_key(VectorRecord::reference);
        let published = publish_segment(&self.pool, object_id.get(), &records)?;
        let mut ownership_pages = published.pages.clone();
        ownership_pages.sort_unstable();
        next.vector_segments[position].root = published.root;
        let owner = next
            .objects
            .iter_mut()
            .find(|owner| owner.object_id == object_id)
            .ok_or(RuntimeError::IntegrityViolation(
                "vector segment has no ownership descriptor",
            ))?;
        owner.root = published.root;
        owner.pages = ownership_pages;
        next.generation = next
            .generation
            .checked_add(1)
            .ok_or(RuntimeError::IdentityExhausted)?;
        next.validate()?;
        SystemCatalog::publish(Arc::clone(&self.pool), next.clone())?;
        *catalog = Some(next);
        Ok(PublishedVectorRecord {
            root: published.root,
            pages: published.pages,
            reference,
        })
    }

    /// Rewrites vector segments without obsolete unreferenced generations.
    ///
    /// A clean-maintenance guard freezes transaction starts while every retained
    /// physical heap tuple version is inspected. Compaction preserves every
    /// referenced generation plus the latest generation of each logical vector.
    /// Replacement roots are fully synchronized before one catalog publication
    /// switches ownership, so interruption leaves the prior roots authoritative.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError`] for active transactions, malformed physical
    /// rows, dangling vector references, segment corruption/capacity, or catalog
    /// publication failure.
    #[allow(clippy::too_many_lines)] // Retention proof and root switch remain one audit unit.
    pub fn compact_vector_segments(&self) -> Result<VectorCompactionReport, RuntimeError> {
        let _serial = self.lock_catalog_serial()?;
        let _clean = self.transactions.begin_clean_maintenance()?;
        if self.legacy_catalog {
            return Err(RuntimeError::LegacyCatalogRequiresMigration);
        }
        let catalog = self.lock_catalog()?.clone().unwrap_or_else(empty_catalog);
        let mut retained_references = HashSet::new();
        let mut physical_rows_scanned = 0_usize;
        {
            let tables = self.lock_tables()?;
            for descriptor in &catalog.tables {
                let table = tables
                    .get(&descriptor.object_id)
                    .ok_or_else(|| RuntimeError::TableNotFound(descriptor.name.clone()))?;
                let visited = table.visit_physical_records(|record| {
                    retained_references.extend(record.values.iter().filter_map(|value| {
                        if let StoredValue::Vector(reference) = value {
                            Some(*reference)
                        } else {
                            None
                        }
                    }));
                })?;
                physical_rows_scanned = physical_rows_scanned
                    .checked_add(visited)
                    .ok_or(RuntimeError::IdentityExhausted)?;
            }
        }

        let mut available_references = HashSet::new();
        let mut replacements = Vec::new();
        let mut report = VectorCompactionReport {
            physical_rows_scanned,
            ..VectorCompactionReport::default()
        };
        for (position, descriptor) in catalog.vector_segments.iter().copied().enumerate() {
            let (records, _) = open_segment(&self.pool, descriptor.root)?;
            report.records_before = report
                .records_before
                .checked_add(records.len())
                .ok_or(RuntimeError::IdentityExhausted)?;
            available_references.extend(records.iter().map(VectorRecord::reference));
            let mut latest = HashMap::new();
            for record in &records {
                latest
                    .entry(record.reference().vector_id())
                    .and_modify(|generation: &mut u64| {
                        *generation = (*generation).max(record.reference().generation());
                    })
                    .or_insert(record.reference().generation());
            }
            let retained: Vec<_> = records
                .iter()
                .filter(|record| {
                    retained_references.contains(&record.reference())
                        || latest.get(&record.reference().vector_id())
                            == Some(&record.reference().generation())
                })
                .cloned()
                .collect();
            report.records_after = report
                .records_after
                .checked_add(retained.len())
                .ok_or(RuntimeError::IdentityExhausted)?;
            if retained.len() != records.len() {
                let published = publish_segment(&self.pool, descriptor.object_id.get(), &retained)?;
                replacements.push((position, published));
            }
        }
        if let Some(reference) = retained_references
            .difference(&available_references)
            .next()
            .copied()
        {
            return Err(RuntimeError::VectorGenerationNotFound(reference));
        }
        report.generations_reclaimed = report
            .records_before
            .checked_sub(report.records_after)
            .ok_or(RuntimeError::IntegrityViolation(
                "vector compaction retained more records than it scanned",
            ))?;
        report.segments_rewritten = replacements.len();
        if replacements.is_empty() {
            return Ok(report);
        }

        let mut next = catalog.clone();
        for (position, published) in replacements {
            let object_id = next.vector_segments[position].object_id;
            next.vector_segments[position].root = published.root;
            let owner = next
                .objects
                .iter_mut()
                .find(|owner| owner.object_id == object_id)
                .ok_or(RuntimeError::IntegrityViolation(
                    "vector segment has no ownership descriptor",
                ))?;
            owner.root = published.root;
            owner.pages = published.pages;
            owner.pages.sort_unstable();
        }
        next.generation = next
            .generation
            .checked_add(1)
            .ok_or(RuntimeError::IdentityExhausted)?;
        next.validate()?;
        SystemCatalog::publish(Arc::clone(&self.pool), next.clone())?;
        *self.lock_catalog()? = Some(next);
        Ok(report)
    }

    /// Executes an authoritative exact flat search over one semantic space.
    ///
    /// Catalog descriptors select only records whose complete vector type is
    /// equal to `vector_type`. Records are decoded and validated directly from
    /// their authoritative page chains; no derived index participates.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError`] for an invalid query, zero `k`, poisoned
    /// catalog access, record corruption/I/O, or exact-distance failure.
    pub fn exact_vector_search(
        &self,
        vector_type: VectorType,
        query: &DenseVector,
        k: usize,
    ) -> Result<ExactScanReport, RuntimeError> {
        let query = TypedVector::new(vector_type, query).map_err(VectorScanError::Search)?;
        let roots: Vec<_> = self
            .lock_catalog()?
            .as_ref()
            .map(|catalog| {
                catalog
                    .vector_segments
                    .iter()
                    .filter(|segment| segment.vector_type == vector_type)
                    .map(|segment| segment.root)
                    .collect()
            })
            .unwrap_or_default();
        Ok(exact_scan_records(&self.pool, &roots, query, k)?)
    }

    /// Builds and atomically catalogs one immutable multilayer HNSW graph.
    ///
    /// Construction is deterministic for the same source and build metadata,
    /// uses bounded `ef_construction` search, and publishes through one durable
    /// catalog-root switch after the complete graph has synchronized.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError`] for active transactions, absent/corrupt source
    /// segments, invalid parameters, identity exhaustion, graph persistence, or
    /// catalog publication failure.
    #[allow(clippy::too_many_lines)] // One ordered graph and catalog publication transaction.
    pub fn build_hnsw_index(
        &self,
        segment_id: u64,
        parameters: HnswParameters,
    ) -> Result<HnswBuildReport, RuntimeError> {
        let _serial = self.lock_catalog_serial()?;
        let _clean = self.transactions.begin_clean_maintenance()?;
        if self.legacy_catalog {
            return Err(RuntimeError::LegacyCatalogRequiresMigration);
        }
        let segment_id =
            ObjectId::new(segment_id).ok_or(RuntimeError::VectorNotFound(segment_id))?;
        let mut catalog = self.lock_catalog()?;
        let mut next = catalog.clone().unwrap_or_else(empty_catalog);
        let segment = next
            .vector_segments
            .iter()
            .find(|segment| segment.object_id == segment_id)
            .copied()
            .ok_or(RuntimeError::VectorNotFound(segment_id.get()))?;
        let (records, _) = open_segment(&self.pool, segment.root)?;
        let existing = next
            .hnsw_indexes
            .iter()
            .position(|index| index.segment_id == segment_id);
        let (index_id, build_generation) = if let Some(position) = existing {
            let descriptor = next.hnsw_indexes[position];
            (
                descriptor.object_id,
                descriptor
                    .build_generation
                    .checked_add(1)
                    .ok_or(RuntimeError::IdentityExhausted)?,
            )
        } else {
            let index_id =
                ObjectId::new(next.next_object_id).ok_or(RuntimeError::IdentityExhausted)?;
            next.next_object_id = next
                .next_object_id
                .checked_add(1)
                .ok_or(RuntimeError::IdentityExhausted)?;
            (index_id, 1)
        };
        let graph = build_graph(
            HnswBuildMetadata {
                index_id: index_id.get(),
                segment_id: segment_id.get(),
                source_root: segment.root,
                vector_type: segment.vector_type,
                parameters,
                build_generation,
                applied_commit_sequence: 0,
            },
            &records,
        )?;
        let published = publish_graph(&self.pool, &graph)?;
        let descriptor = HnswIndexDescriptor {
            object_id: index_id,
            segment_id,
            root: published.root,
            source_root: segment.root,
            vector_type: segment.vector_type,
            m: parameters.m,
            ef_construction: parameters.ef_construction,
            build_generation,
            applied_commit_sequence: 0,
            state: HnswIndexState::Current,
        };
        let mut pages = published.pages.clone();
        pages.sort_unstable();
        if let Some(position) = existing {
            next.hnsw_indexes[position] = descriptor;
            let owner = next
                .objects
                .iter_mut()
                .find(|owner| owner.object_id == index_id)
                .ok_or(RuntimeError::IntegrityViolation(
                    "HNSW index has no ownership descriptor",
                ))?;
            owner.root = published.root;
            owner.pages = pages;
        } else {
            next.objects.push(OwnedObject {
                object_id: index_id,
                kind: ObjectKind::HnswIndex,
                root: published.root,
                pages,
            });
            next.hnsw_indexes.push(descriptor);
        }
        next.generation = next
            .generation
            .checked_add(1)
            .ok_or(RuntimeError::IdentityExhausted)?;
        next.validate()?;
        SystemCatalog::publish(Arc::clone(&self.pool), next.clone())?;
        *catalog = Some(next);
        Ok(HnswBuildReport {
            index_id,
            segment_id,
            root: published.root,
            build_generation,
            node_count: graph.nodes.len(),
            page_count: published.pages.len(),
        })
    }

    /// Compatibility alias for the M4F graph-build entry point.
    ///
    /// This now builds the complete M4G multilayer topology.
    ///
    /// # Errors
    ///
    /// Propagates [`Self::build_hnsw_index`] failures.
    pub fn build_hnsw_foundation(
        &self,
        segment_id: u64,
        parameters: HnswParameters,
    ) -> Result<HnswBuildReport, RuntimeError> {
        self.build_hnsw_index(segment_id, parameters)
    }

    /// Removes one rebuildable HNSW index without changing authoritative vectors.
    ///
    /// The catalog and ownership switch is atomic. Former graph pages become
    /// ordinary reclaimable orphans and are reused only by governed maintenance.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError`] for active transactions, legacy catalogs,
    /// absent source/index identities, or catalog publication failure.
    pub fn drop_hnsw_index(&self, segment_id: u64) -> Result<HnswDropReport, RuntimeError> {
        let _serial = self.lock_catalog_serial()?;
        let _clean = self.transactions.begin_clean_maintenance()?;
        if self.legacy_catalog {
            return Err(RuntimeError::LegacyCatalogRequiresMigration);
        }
        let segment_id =
            ObjectId::new(segment_id).ok_or(RuntimeError::VectorNotFound(segment_id))?;
        let mut catalog = self.lock_catalog()?;
        let mut next = catalog.clone().unwrap_or_else(empty_catalog);
        if !next
            .vector_segments
            .iter()
            .any(|segment| segment.object_id == segment_id)
        {
            return Err(RuntimeError::VectorNotFound(segment_id.get()));
        }
        let position = next
            .hnsw_indexes
            .iter()
            .position(|index| index.segment_id == segment_id)
            .ok_or(RuntimeError::HnswIndexNotFound(segment_id.get()))?;
        let descriptor = next.hnsw_indexes.remove(position);
        let owner_position = next
            .objects
            .iter()
            .position(|owner| owner.object_id == descriptor.object_id)
            .ok_or(RuntimeError::IntegrityViolation(
                "HNSW index has no ownership descriptor",
            ))?;
        let owner = next.objects.remove(owner_position);
        next.generation = next
            .generation
            .checked_add(1)
            .ok_or(RuntimeError::IdentityExhausted)?;
        next.validate()?;
        SystemCatalog::publish(Arc::clone(&self.pool), next.clone())?;
        *catalog = Some(next);
        Ok(HnswDropReport {
            index_id: descriptor.object_id,
            segment_id,
            previous_root: descriptor.root,
            pages_unowned: owner.pages.len(),
        })
    }

    /// Rebuilds and atomically publishes one immutable full-text index.
    ///
    /// Source rows are read through a serializable transaction. The published
    /// segment is usable only at that transaction's commit-sequence boundary;
    /// later or older snapshots use authoritative source-text fallback.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError`] for missing/non-text columns, source conflicts,
    /// malformed text, persistence failure, or catalog publication failure.
    #[allow(clippy::too_many_lines)] // One ordered source/build/publication transaction.
    pub fn build_full_text_index(
        &self,
        table_name: &str,
        column_name: &str,
    ) -> Result<FullTextBuildReport, RuntimeError> {
        let _serial = self.lock_catalog_serial()?;
        let clean_probe = self.transactions.begin_clean_maintenance()?;
        drop(clean_probe);
        if self.legacy_catalog {
            return Err(RuntimeError::LegacyCatalogRequiresMigration);
        }
        let mut catalog = self.lock_catalog()?;
        let mut next = catalog.clone().unwrap_or_else(empty_catalog);
        let table_descriptor = next
            .table(table_name)
            .cloned()
            .ok_or_else(|| RuntimeError::TableNotFound(table_name.to_owned()))?;
        let column = table_descriptor
            .columns
            .iter()
            .find(|column| column.name.eq_ignore_ascii_case(column_name))
            .cloned()
            .ok_or_else(|| RuntimeError::ColumnNotFound(column_name.to_owned()))?;
        if column.logical_type != LogicalType::Text {
            return Err(RuntimeError::FullTextRequiresTextColumn(column.name));
        }
        let field_id =
            FieldId::new(column.column_id.get()).ok_or(RuntimeError::IdentityExhausted)?;
        let table = self
            .lock_tables()?
            .get(&table_descriptor.object_id)
            .cloned()
            .ok_or_else(|| RuntimeError::TableNotFound(table_name.to_owned()))?;
        let existing = next.full_text_indexes.iter().position(|index| {
            index.table_id == table_descriptor.object_id && index.column_id == column.column_id
        });
        let (index_id, build_generation) = if let Some(position) = existing {
            let descriptor = next.full_text_indexes[position];
            (
                descriptor.object_id,
                descriptor
                    .build_generation
                    .checked_add(1)
                    .ok_or(RuntimeError::IdentityExhausted)?,
            )
        } else {
            let identity =
                ObjectId::new(next.next_object_id).ok_or(RuntimeError::IdentityExhausted)?;
            next.next_object_id = next
                .next_object_id
                .checked_add(1)
                .ok_or(RuntimeError::IdentityExhausted)?;
            (identity, 1)
        };
        let build_transaction = self.transactions.begin(IsolationLevel::Serializable)?;
        let index_result = (|| -> Result<FullTextIndex, RuntimeError> {
            let ordinal =
                usize::try_from(column.ordinal).map_err(|_| RuntimeError::IdentityExhausted)?;
            let mut documents = Vec::new();
            for (row_id, row) in table.scan(build_transaction.snapshot)? {
                let fields = match row.values.get(ordinal) {
                    Some(StoredValue::Text(text)) => vec![FullTextField {
                        field_id,
                        text: text.clone(),
                    }],
                    Some(StoredValue::Null) if column.nullable => Vec::new(),
                    _ => {
                        return Err(RuntimeError::FullTextRequiresTextColumn(
                            column.name.clone(),
                        ))
                    }
                };
                documents.push(FullTextDocument { row_id, fields });
            }
            Ok(FullTextIndex::build_v1(documents)?)
        })();
        let index = match index_result {
            Ok(index) => index,
            Err(error) => {
                self.transactions.abort(build_transaction)?;
                return Err(error);
            }
        };
        let applied = self.transactions.commit(build_transaction)?.0;
        let document_count = index.document_count();
        let segment = FullTextSegment {
            metadata: FullTextBuildMetadata {
                index_id: index_id.get(),
                table_id: table_descriptor.object_id.get(),
                column_id: column.column_id.get(),
                schema_version: table_descriptor.schema_version,
                build_generation,
                applied_commit_sequence: applied,
            },
            index,
        };
        let published = publish_full_text_segment(&self.pool, &segment)?;
        let _clean = self.transactions.begin_clean_maintenance()?;
        let descriptor = FullTextIndexDescriptor {
            object_id: index_id,
            table_id: table_descriptor.object_id,
            column_id: column.column_id,
            root: published.root,
            schema_version: table_descriptor.schema_version,
            tokenizer_version: segment.index.tokenizer_version(),
            build_generation,
            applied_commit_sequence: applied,
            state: FullTextIndexState::Current,
        };
        let mut pages = published.pages.clone();
        pages.sort_unstable();
        if let Some(position) = existing {
            next.full_text_indexes[position] = descriptor;
            let owner = next
                .objects
                .iter_mut()
                .find(|owner| owner.object_id == index_id)
                .ok_or(RuntimeError::IntegrityViolation(
                    "full-text index has no ownership descriptor",
                ))?;
            owner.root = published.root;
            owner.pages = pages;
        } else {
            next.objects.push(OwnedObject {
                object_id: index_id,
                kind: ObjectKind::FullTextIndex,
                root: published.root,
                pages,
            });
            next.full_text_indexes.push(descriptor);
        }
        next.generation = next
            .generation
            .checked_add(1)
            .ok_or(RuntimeError::IdentityExhausted)?;
        next.validate()?;
        SystemCatalog::publish(Arc::clone(&self.pool), next.clone())?;
        *catalog = Some(next);
        Ok(FullTextBuildReport {
            index_id,
            table_id: table_descriptor.object_id,
            root: published.root,
            build_generation,
            document_count,
            page_count: published.pages.len(),
        })
    }

    /// Removes one rebuildable full-text index without changing source text.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError`] for missing identities, active transactions,
    /// legacy catalogs, or publication failure.
    pub fn drop_full_text_index(
        &self,
        table_name: &str,
        column_name: &str,
    ) -> Result<FullTextDropReport, RuntimeError> {
        let _serial = self.lock_catalog_serial()?;
        let _clean = self.transactions.begin_clean_maintenance()?;
        let mut catalog = self.lock_catalog()?;
        let mut next = catalog.clone().unwrap_or_else(empty_catalog);
        let table = next
            .table(table_name)
            .cloned()
            .ok_or_else(|| RuntimeError::TableNotFound(table_name.to_owned()))?;
        let column = table
            .columns
            .iter()
            .find(|column| column.name.eq_ignore_ascii_case(column_name))
            .ok_or_else(|| RuntimeError::ColumnNotFound(column_name.to_owned()))?;
        let position = next
            .full_text_indexes
            .iter()
            .position(|index| {
                index.table_id == table.object_id && index.column_id == column.column_id
            })
            .ok_or_else(|| RuntimeError::FullTextIndexNotFound(column_name.to_owned()))?;
        let descriptor = next.full_text_indexes.remove(position);
        let owner_position = next
            .objects
            .iter()
            .position(|owner| owner.object_id == descriptor.object_id)
            .ok_or(RuntimeError::IntegrityViolation(
                "full-text index has no ownership descriptor",
            ))?;
        let owner = next.objects.remove(owner_position);
        next.generation = next
            .generation
            .checked_add(1)
            .ok_or(RuntimeError::IdentityExhausted)?;
        next.validate()?;
        SystemCatalog::publish(Arc::clone(&self.pool), next.clone())?;
        *catalog = Some(next);
        Ok(FullTextDropReport {
            index_id: descriptor.object_id,
            table_id: table.object_id,
            previous_root: descriptor.root,
            pages_unowned: owner.pages.len(),
        })
    }

    /// Searches a text column with persisted acceleration or authoritative fallback.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError`] for source mismatch, snapshot/table failure, or
    /// full-text query failure. Derived corruption becomes observable fallback.
    pub fn search_full_text(
        &self,
        table_name: &str,
        column_name: &str,
        snapshot: Snapshot,
        query: &FullTextQuery,
        authorized: &AuthorizedCandidateSet<RowId>,
    ) -> Result<GovernedFullTextSearchReport, RuntimeError> {
        let catalog = self.lock_catalog()?.clone().unwrap_or_else(empty_catalog);
        let table_descriptor = catalog
            .table(table_name)
            .cloned()
            .ok_or_else(|| RuntimeError::TableNotFound(table_name.to_owned()))?;
        let column = table_descriptor
            .columns
            .iter()
            .find(|column| column.name.eq_ignore_ascii_case(column_name))
            .cloned()
            .ok_or_else(|| RuntimeError::ColumnNotFound(column_name.to_owned()))?;
        let field_id =
            FieldId::new(column.column_id.get()).ok_or(RuntimeError::IdentityExhausted)?;
        if column.logical_type != LogicalType::Text || query.field_id != field_id {
            return Err(RuntimeError::FullTextSourceMismatch);
        }
        let descriptor = catalog.full_text_indexes.iter().find(|index| {
            index.table_id == table_descriptor.object_id && index.column_id == column.column_id
        });
        let mut fallback = descriptor.map_or(Some(FullTextFallbackReason::Missing), |index| {
            if index.state != FullTextIndexState::Current {
                Some(FullTextFallbackReason::NonCurrent(index.state))
            } else if index.schema_version != table_descriptor.schema_version
                || index.applied_commit_sequence != snapshot.visible_through.0
            {
                Some(FullTextFallbackReason::StaleSource)
            } else {
                None
            }
        });
        if fallback.is_none() {
            if let Some(index) = descriptor {
                if let Ok((segment, mut pages)) = open_full_text_segment(&self.pool, index.root) {
                    pages.sort_unstable();
                    let owner_matches = catalog
                        .objects
                        .iter()
                        .any(|owner| owner.object_id == index.object_id && owner.pages == pages);
                    if owner_matches && full_text_matches_source(&segment, index, &table_descriptor)
                    {
                        return Ok(GovernedFullTextSearchReport {
                            search: segment.index.search_v1_authorized(query, authorized)?,
                            fallback: None,
                        });
                    }
                }
            }
            fallback = Some(FullTextFallbackReason::Corrupt);
        }
        let source = self.authorized_full_text_source(
            &table_descriptor,
            &column,
            field_id,
            snapshot,
            authorized,
        )?;
        Ok(GovernedFullTextSearchReport {
            search: source.search_v1_authorized(query, authorized)?,
            fallback,
        })
    }

    fn authorized_full_text_source(
        &self,
        table_descriptor: &TableDescriptor,
        column: &ColumnDescriptor,
        field_id: FieldId,
        snapshot: Snapshot,
        authorized: &AuthorizedCandidateSet<RowId>,
    ) -> Result<FullTextIndex, RuntimeError> {
        let table = self
            .lock_tables()?
            .get(&table_descriptor.object_id)
            .cloned()
            .ok_or_else(|| RuntimeError::TableNotFound(table_descriptor.name.clone()))?;
        let ordinal =
            usize::try_from(column.ordinal).map_err(|_| RuntimeError::IdentityExhausted)?;
        let mut documents = Vec::new();
        for (row_id, row) in table.scan(snapshot)? {
            if !authorized.contains(row_id) {
                continue;
            }
            let fields = match row.values.get(ordinal) {
                Some(StoredValue::Text(text)) => vec![FullTextField {
                    field_id,
                    text: text.clone(),
                }],
                Some(StoredValue::Null) if column.nullable => Vec::new(),
                _ => {
                    return Err(RuntimeError::FullTextRequiresTextColumn(
                        column.name.clone(),
                    ))
                }
            };
            documents.push(FullTextDocument { row_id, fields });
        }
        FullTextIndex::build_v1(documents).map_err(RuntimeError::FullText)
    }

    /// Searches compatible current HNSW graphs with bounded traversal state.
    ///
    /// Every segment must have a current, source-bound, valid graph. Otherwise
    /// the entire vector space uses authoritative exact search so results are
    /// never silently incomplete. Segment ANN results merge by stable global
    /// distance/reference order.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError`] for invalid query breadth or authoritative
    /// search failure. Derived graph corruption becomes an observable exact
    /// fallback instead of authoritative data corruption.
    #[allow(clippy::too_many_lines)] // Ordered governance precedes all ANN output.
    pub fn search_vectors_with_hnsw(
        &self,
        vector_type: VectorType,
        query: &DenseVector,
        k: usize,
        ef_search: usize,
    ) -> Result<GovernedVectorSearchReport, RuntimeError> {
        if k == 0 || ef_search < k || ef_search > MAX_SEARCH_EF {
            return Err(HnswError::InvalidSearchParameters.into());
        }
        let catalog = self.lock_catalog()?.clone().unwrap_or_else(empty_catalog);
        let segments: Vec<_> = catalog
            .vector_segments
            .iter()
            .filter(|segment| segment.vector_type == vector_type)
            .copied()
            .collect();
        let mut fallback = None;
        let mut traversals = Vec::with_capacity(segments.len());
        let mut matches = Vec::new();
        for segment in &segments {
            let Some(index) = catalog
                .hnsw_indexes
                .iter()
                .find(|index| index.segment_id == segment.object_id)
            else {
                fallback = Some(HnswFallbackReason::Missing);
                break;
            };
            if index.state != HnswIndexState::Current {
                fallback = Some(HnswFallbackReason::NonCurrent(index.state));
                break;
            }
            if index.source_root != segment.root || index.vector_type != segment.vector_type {
                fallback = Some(HnswFallbackReason::StaleSource);
                break;
            }
            let Ok((graph, _)) = open_graph(&self.pool, index.root) else {
                fallback = Some(HnswFallbackReason::Corrupt);
                break;
            };
            let (records, _) = open_segment(&self.pool, segment.root)?;
            if !hnsw_matches_source(&graph, index, segment, &records) {
                fallback = Some(HnswFallbackReason::Corrupt);
                break;
            }
            match search_graph(&graph, &records, query, k, ef_search) {
                Ok(report) => {
                    matches.extend(report.matches.iter().copied());
                    traversals.push(report);
                }
                Err(HnswError::Search(error)) => return Err(HnswError::Search(error).into()),
                Err(_) => {
                    fallback = Some(HnswFallbackReason::Corrupt);
                    break;
                }
            }
        }
        if segments.is_empty() {
            fallback = Some(HnswFallbackReason::Missing);
        }
        if let Some(reason) = fallback {
            let exact = self.exact_vector_search(vector_type, query, k)?;
            let candidates = vector_candidate_set(&exact.matches, CandidateEvidence::EXACT_VECTOR)?;
            return Ok(GovernedVectorSearchReport {
                matches: exact.matches.clone(),
                candidates,
                hnsw: Vec::new(),
                exact: Some(exact),
                fallback: Some(reason),
                authorization: None,
            });
        }
        matches.sort_by(|left, right| {
            left.distance
                .total_cmp(&right.distance)
                .then_with(|| left.reference.cmp(&right.reference))
        });
        matches.truncate(k.min(matches.len()));
        let candidates = vector_candidate_set(&matches, CandidateEvidence::HNSW)?;
        Ok(GovernedVectorSearchReport {
            matches,
            candidates,
            hnsw: traversals,
            exact: None,
            fallback: None,
            authorization: None,
        })
    }

    /// Searches with a conservative default HNSW breadth and exact fallback.
    ///
    /// # Errors
    ///
    /// Propagates [`Self::search_vectors_with_hnsw`] failures.
    pub fn search_vectors_with_hnsw_fallback(
        &self,
        vector_type: VectorType,
        query: &DenseVector,
        k: usize,
    ) -> Result<GovernedVectorSearchReport, RuntimeError> {
        self.search_vectors_with_hnsw(vector_type, query, k, k.max(64))
    }

    /// Resolves authorization-certified visible rows into vector references.
    ///
    /// Only rows accepted by the caller's policy are accessed. Mapping retains
    /// the policy generation and candidate evidence, and NULL vector values are
    /// omitted. The explicit snapshot remains authoritative for visibility.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError`] for absent table/column metadata, storage
    /// failure, a non-vector target column, or `CandidateSet` mapping failure.
    pub fn resolve_authorized_vector_candidates(
        &self,
        table_name: &str,
        column_name: &str,
        snapshot: Snapshot,
        rows: &AuthorizedCandidateSet<RowId>,
    ) -> Result<AuthorizedCandidateSet<VectorReference>, RuntimeError> {
        let catalog = self.lock_catalog()?.clone().unwrap_or_else(empty_catalog);
        let descriptor = catalog
            .table(table_name)
            .cloned()
            .ok_or_else(|| RuntimeError::TableNotFound(table_name.to_owned()))?;
        let column = descriptor
            .columns
            .iter()
            .find(|column| column.name.eq_ignore_ascii_case(column_name))
            .ok_or_else(|| RuntimeError::ColumnNotFound(column_name.to_owned()))?;
        if !matches!(column.logical_type, LogicalType::Vector(_)) {
            return Err(RuntimeError::CandidateSourceMismatch);
        }
        let ordinal =
            usize::try_from(column.ordinal).map_err(|_| RuntimeError::IdentityExhausted)?;
        let table = self
            .lock_tables()?
            .get(&descriptor.object_id)
            .cloned()
            .ok_or_else(|| RuntimeError::TableNotFound(table_name.to_owned()))?;
        rows.try_filter_map(|entry| {
            let row = table.get(snapshot, entry.identity)?;
            match row.values.get(ordinal) {
                Some(StoredValue::Vector(reference)) => Ok(Some(*reference)),
                Some(StoredValue::Null) => Ok(None),
                _ => Err(RuntimeError::CandidateSourceMismatch),
            }
        })
        .map_err(|error| match error {
            CandidateMapError::Mapping(error) => error,
            CandidateMapError::CandidateSet(error) => error.into(),
        })
    }

    /// Searches only authorization-certified vector references.
    ///
    /// A complete authorized vector space may use governed HNSW. A proper
    /// subset uses exact distance only for authorized references, preventing
    /// unauthorized records from entering graph navigation or metric scoring.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError`] for invalid query bounds, dangling or
    /// incompatible authorized references, source corruption, or metric failure.
    #[allow(clippy::too_many_lines)] // Security ordering and source proof remain one audit unit.
    pub fn search_authorized_vectors(
        &self,
        vector_type: VectorType,
        query: &DenseVector,
        k: usize,
        ef_search: usize,
        authorized: &AuthorizedCandidateSet<VectorReference>,
    ) -> Result<GovernedVectorSearchReport, RuntimeError> {
        if k == 0 || ef_search < k || ef_search > MAX_SEARCH_EF {
            return Err(HnswError::InvalidSearchParameters.into());
        }
        let typed_query = TypedVector::new(vector_type, query).map_err(HnswError::Search)?;
        let catalog = self.lock_catalog()?.clone().unwrap_or_else(empty_catalog);
        let segments: Vec<_> = catalog
            .vector_segments
            .iter()
            .filter(|segment| segment.vector_type == vector_type)
            .copied()
            .collect();
        let mut source_records = Vec::new();
        let mut pages_scanned = 0_usize;
        for segment in &segments {
            let (records, pages) = open_segment(&self.pool, segment.root)?;
            pages_scanned = pages_scanned
                .checked_add(pages.len())
                .ok_or(RuntimeError::IdentityExhausted)?;
            source_records.extend(records);
        }
        let source_references: Vec<_> =
            source_records.iter().map(VectorRecord::reference).collect();
        let authorized_references: Vec<_> = authorized.identities().collect();
        if authorized_references
            .iter()
            .any(|reference| source_references.binary_search(reference).is_err())
        {
            return Err(RuntimeError::CandidateSourceMismatch);
        }
        let authorization = Some(CandidateAuthorizationReport {
            policy_generation: authorized.policy_generation(),
            candidates_authorized: authorized.len(),
        });
        if authorized_references == source_references {
            let mut report = self.search_vectors_with_hnsw(vector_type, query, k, ef_search)?;
            let producer = if report.exact.is_some() {
                CandidateEvidence::EXACT_VECTOR
            } else {
                CandidateEvidence::HNSW
            };
            report.candidates =
                authorized_vector_candidate_set(&report.matches, producer, authorized)?;
            report.authorization = authorization;
            return Ok(report);
        }
        let allowed: HashSet<_> = authorized_references.iter().copied().collect();
        let mut top_k = ExactTopK::new(typed_query, k).map_err(HnswError::Search)?;
        let mut records_scored = 0_usize;
        for record in &source_records {
            if allowed.contains(&record.reference()) {
                let candidate =
                    TypedVector::new(vector_type, record.vector()).map_err(HnswError::Search)?;
                top_k
                    .consider(VectorCandidate::new(record.reference(), candidate))
                    .map_err(HnswError::Search)?;
                records_scored += 1;
            }
        }
        if records_scored != authorized.len() {
            return Err(RuntimeError::CandidateSourceMismatch);
        }
        let matches = top_k.finish();
        let exact = ExactScanReport {
            kernel: selected_exact_kernel(vector_type),
            matches: matches.clone(),
            records_scanned: records_scored,
            pages_scanned,
        };
        let candidates =
            authorized_vector_candidate_set(&matches, CandidateEvidence::EXACT_VECTOR, authorized)?;
        Ok(GovernedVectorSearchReport {
            matches,
            candidates,
            hnsw: Vec::new(),
            exact: Some(exact),
            fallback: Some(HnswFallbackReason::FilteredScope),
            authorization,
        })
    }

    /// Searches authorized visible rows through native text/vector producers
    /// and combines their stable rank lists with weighted reciprocal-rank fusion.
    ///
    /// A zero producer weight disables that producer before it reads semantic
    /// values. Existing full-text and HNSW fallback reasons remain observable
    /// in the returned producer reports.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError`] for invalid bounds/weights, source mismatch,
    /// dangling references, producer failures, or fusion invariant violations.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn search_hybrid(
        &self,
        table_name: &str,
        text_column_name: &str,
        vector_column_name: &str,
        snapshot: Snapshot,
        text_query: &FullTextQuery,
        vector_type: VectorType,
        vector_query: &DenseVector,
        authorized: &AuthorizedCandidateSet<RowId>,
        options: HybridSearchOptions,
    ) -> Result<GovernedHybridSearchReport, RuntimeError> {
        validate_hybrid_options(options)?;
        let full_text = if options.text_weight > 0.0 {
            let mut bounded_query = text_query.clone();
            bounded_query.k = options.candidate_depth;
            let report = self.search_full_text(
                table_name,
                text_column_name,
                snapshot,
                &bounded_query,
                authorized,
            )?;
            Some(report)
        } else {
            None
        };
        let ranked_text = full_text
            .as_ref()
            .map_or_else(Vec::new, |report| report.search.top_k.clone());

        let mut ranked_vectors = Vec::new();
        let vector = if options.vector_weight > 0.0 {
            let catalog = self.lock_catalog()?.clone().unwrap_or_else(empty_catalog);
            let descriptor = catalog
                .table(table_name)
                .cloned()
                .ok_or_else(|| RuntimeError::TableNotFound(table_name.to_owned()))?;
            let column = descriptor
                .columns
                .iter()
                .find(|column| column.name.eq_ignore_ascii_case(vector_column_name))
                .cloned()
                .ok_or_else(|| RuntimeError::ColumnNotFound(vector_column_name.to_owned()))?;
            if column.logical_type != LogicalType::Vector(vector_type) {
                return Err(RuntimeError::CandidateSourceMismatch);
            }
            let ordinal =
                usize::try_from(column.ordinal).map_err(|_| RuntimeError::IdentityExhausted)?;
            let table = self
                .lock_tables()?
                .get(&descriptor.object_id)
                .cloned()
                .ok_or_else(|| RuntimeError::TableNotFound(table_name.to_owned()))?;
            let mut rows_by_reference = BTreeMap::<VectorReference, Vec<RowId>>::new();
            let authorized_vectors = authorized
                .try_filter_map_unscored(|entry| {
                    let row = table.get(snapshot, entry.identity)?;
                    match row.values.get(ordinal) {
                        Some(StoredValue::Vector(reference)) => {
                            rows_by_reference
                                .entry(*reference)
                                .or_default()
                                .push(entry.identity);
                            Ok(Some(*reference))
                        }
                        Some(StoredValue::Null) if column.nullable => Ok(None),
                        _ => Err(RuntimeError::CandidateSourceMismatch),
                    }
                })
                .map_err(|error| match error {
                    CandidateMapError::Mapping(error) => error,
                    CandidateMapError::CandidateSet(error) => error.into(),
                })?;
            let report = self.search_authorized_vectors(
                vector_type,
                vector_query,
                options.candidate_depth,
                options.ef_search,
                &authorized_vectors,
            )?;
            for scored in &report.matches {
                let vector_candidate = report
                    .candidates
                    .get(scored.reference)
                    .ok_or(RuntimeError::CandidateSourceMismatch)?;
                let rows = rows_by_reference
                    .get(&scored.reference)
                    .ok_or(RuntimeError::CandidateSourceMismatch)?;
                for row_id in rows {
                    let source = authorized
                        .get(*row_id)
                        .ok_or(RuntimeError::CandidateSourceMismatch)?;
                    let mut scores = source.scores.clone();
                    scores.extend_from_slice(&vector_candidate.scores);
                    ranked_vectors.push(Candidate {
                        identity: *row_id,
                        evidence: source.evidence.union(vector_candidate.evidence),
                        scores,
                    });
                }
            }
            ranked_vectors.truncate(options.candidate_depth.min(ranked_vectors.len()));
            Some(report)
        } else {
            None
        };

        let mut sources = Vec::with_capacity(2);
        if options.text_weight > 0.0 {
            sources.push(RankedCandidateSource {
                source_id: FULL_TEXT_RANK_SOURCE,
                weight: options.text_weight,
                candidates: &ranked_text,
            });
        }
        if options.vector_weight > 0.0 {
            sources.push(RankedCandidateSource {
                source_id: VECTOR_RANK_SOURCE,
                weight: options.vector_weight,
                candidates: &ranked_vectors,
            });
        }
        let fusion = reciprocal_rank_fusion(sources, options.rank_constant, options.k)?;
        Ok(GovernedHybridSearchReport {
            authorization: CandidateAuthorizationReport {
                policy_generation: authorized.policy_generation(),
                candidates_authorized: authorized.len(),
            },
            full_text,
            vector,
            fusion,
        })
    }

    /// Builds a single-column secondary index and publishes it durably.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError`] for invalid names, live raw table handles,
    /// active transactions, duplicate keys, or durable storage failures.
    pub fn create_index(
        &self,
        name: impl Into<String>,
        table_name: &str,
        column_name: &str,
        unique: bool,
    ) -> Result<IndexDescriptor, RuntimeError> {
        let name = name.into();
        let _serial = self.lock_catalog_serial()?;
        let clean_probe = self.transactions.begin_clean_maintenance()?;
        drop(clean_probe);
        if self.legacy_catalog {
            return Err(RuntimeError::LegacyCatalogRequiresMigration);
        }
        let mut catalog = self.lock_catalog()?;
        let mut next = catalog.clone().unwrap_or_else(empty_catalog);
        if next
            .indexes
            .iter()
            .any(|index| index.name.eq_ignore_ascii_case(&name))
        {
            return Err(RuntimeError::IndexAlreadyExists(name));
        }
        let table_descriptor = next
            .table(table_name)
            .cloned()
            .ok_or_else(|| RuntimeError::TableNotFound(table_name.to_owned()))?;
        let column = table_descriptor
            .columns
            .iter()
            .find(|column| column.name.eq_ignore_ascii_case(column_name))
            .cloned()
            .ok_or_else(|| RuntimeError::ColumnNotFound(column_name.to_owned()))?;
        let table = {
            let tables = self.lock_tables()?;
            let table = tables
                .get(&table_descriptor.object_id)
                .ok_or_else(|| RuntimeError::TableNotFound(table_name.to_owned()))?;
            if Arc::strong_count(table) != 1 {
                return Err(RuntimeError::TableInUse(table_name.to_owned()));
            }
            Arc::clone(table)
        };
        let object_id =
            ObjectId::new(next.next_object_id).ok_or(RuntimeError::IdentityExhausted)?;
        next.next_object_id = next
            .next_object_id
            .checked_add(1)
            .ok_or(RuntimeError::IdentityExhausted)?;
        let index = Arc::new(BPlusTree::create(
            Arc::clone(&self.pool),
            Arc::clone(&self.transactions),
        )?);
        let build = self.transactions.begin(IsolationLevel::Snapshot)?;
        let build_result = (|| -> Result<(), RuntimeError> {
            let mut unique_keys = HashSet::new();
            let ordinal =
                usize::try_from(column.ordinal).map_err(|_| RuntimeError::IdentityExhausted)?;
            for (row_id, row) in table.scan(build.snapshot)? {
                let value = row
                    .values
                    .get(ordinal)
                    .cloned()
                    .ok_or_else(|| RuntimeError::ColumnNotFound(column.name.clone()))?;
                let scalar = scalar_value(value).map_err(RuntimeError::Execution)?;
                let key = encode_key(column.logical_type, &scalar)?;
                if unique && key.equality_matchable && !unique_keys.insert(key.bytes.clone()) {
                    return Err(RuntimeError::UniqueIndexBuild(name.clone()));
                }
                index.insert(build, &key.bytes, &encode_row_id(row_id))?;
            }
            Ok(())
        })();
        if let Err(error) = build_result {
            self.transactions.abort(build)?;
            return Err(error);
        }
        self.transactions.commit(build)?;
        index.flush()?;
        let _clean = self.transactions.begin_clean_maintenance()?;
        let descriptor = IndexDescriptor {
            object_id,
            table_id: table_descriptor.object_id,
            name,
            root: index.root_page(),
            unique,
            column_ids: vec![column.column_id],
        };
        next.generation = next
            .generation
            .checked_add(1)
            .ok_or(RuntimeError::IdentityExhausted)?;
        next.objects.push(OwnedObject {
            object_id,
            kind: ObjectKind::Index,
            root: descriptor.root,
            pages: index.reachable_pages()?,
        });
        next.indexes.push(descriptor.clone());
        next.validate()?;
        SystemCatalog::publish(Arc::clone(&self.pool), next.clone())?;
        self.lock_indexes()?.insert(object_id, index);
        *catalog = Some(next);
        Ok(descriptor)
    }

    /// Drops one named secondary index at a clean catalog boundary.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError`] for missing metadata, active transactions,
    /// legacy catalogs, or durable publication failures.
    pub fn drop_index(&self, name: &str) -> Result<(), RuntimeError> {
        let _serial = self.lock_catalog_serial()?;
        let _clean = self.transactions.begin_clean_maintenance()?;
        if self.legacy_catalog {
            return Err(RuntimeError::LegacyCatalogRequiresMigration);
        }
        let mut catalog = self.lock_catalog()?;
        let current = catalog
            .as_ref()
            .ok_or_else(|| RuntimeError::IndexNotFound(name.to_owned()))?;
        let descriptor = current
            .indexes
            .iter()
            .find(|index| index.name.eq_ignore_ascii_case(name))
            .cloned()
            .ok_or_else(|| RuntimeError::IndexNotFound(name.to_owned()))?;
        let mut next = current.clone();
        next.indexes
            .retain(|index| index.object_id != descriptor.object_id);
        next.objects
            .retain(|object| object.object_id != descriptor.object_id);
        next.generation = next
            .generation
            .checked_add(1)
            .ok_or(RuntimeError::IdentityExhausted)?;
        next.validate()?;
        SystemCatalog::publish(Arc::clone(&self.pool), next.clone())?;
        self.lock_indexes()?.remove(&descriptor.object_id);
        *catalog = Some(next);
        Ok(())
    }

    /// Returns all current index descriptors in stable object-ID order.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError`] if catalog synchronization is poisoned.
    pub fn list_indexes(&self) -> Result<Vec<IndexDescriptor>, RuntimeError> {
        Ok(self
            .lock_catalog()?
            .as_ref()
            .map_or_else(Vec::new, |snapshot| snapshot.indexes.clone()))
    }

    /// Looks up visible rows through one named index at an explicit snapshot.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError`] for missing metadata, malformed entries,
    /// heap/index disagreement, or storage and visibility failures.
    pub fn lookup_index(
        &self,
        name: &str,
        snapshot: Snapshot,
        value: &ScalarValue,
    ) -> Result<Vec<DirectRow>, RuntimeError> {
        let index_id = self
            .lock_catalog()?
            .as_ref()
            .and_then(|snapshot| {
                snapshot
                    .indexes
                    .iter()
                    .find(|index| index.name.eq_ignore_ascii_case(name))
                    .map(|index| index.object_id)
            })
            .ok_or_else(|| RuntimeError::IndexNotFound(name.to_owned()))?;
        self.lookup_index_object(index_id, snapshot, value)
    }

    fn lookup_index_object(
        &self,
        index_id: ObjectId,
        snapshot: Snapshot,
        value: &ScalarValue,
    ) -> Result<Vec<DirectRow>, RuntimeError> {
        let (descriptor, table_descriptor) = {
            let catalog = self.lock_catalog()?;
            let snapshot = catalog
                .as_ref()
                .ok_or_else(|| RuntimeError::IndexNotFound(format!("{index_id:?}")))?;
            let index = snapshot
                .indexes
                .iter()
                .find(|index| index.object_id == index_id)
                .cloned()
                .ok_or_else(|| RuntimeError::IndexNotFound(format!("{index_id:?}")))?;
            let table = snapshot
                .tables
                .iter()
                .find(|table| table.object_id == index.table_id)
                .cloned()
                .ok_or_else(|| RuntimeError::IndexNotFound(index.name.clone()))?;
            (index, table)
        };
        let column_id = descriptor.column_ids[0];
        let column = table_descriptor
            .columns
            .iter()
            .find(|column| column.column_id == column_id)
            .ok_or_else(|| RuntimeError::ColumnNotFound(format!("{column_id:?}")))?;
        let key = encode_key(column.logical_type, value)?;
        if !key.equality_matchable {
            return Ok(Vec::new());
        }
        let index = self
            .lock_indexes()?
            .get(&descriptor.object_id)
            .cloned()
            .ok_or_else(|| RuntimeError::IndexNotFound(descriptor.name.clone()))?;
        let table = self
            .lock_tables()?
            .get(&descriptor.table_id)
            .cloned()
            .ok_or_else(|| RuntimeError::TableNotFound(table_descriptor.name.clone()))?;
        let mut rows = Vec::new();
        for encoded_row_id in index.get(snapshot, &key.bytes)? {
            let row_id = decode_row_id(&encoded_row_id)?;
            let row = table.get(snapshot, row_id)?;
            let ordinal =
                usize::try_from(column.ordinal).map_err(|_| RuntimeError::IdentityExhausted)?;
            let stored_value = row
                .values
                .get(ordinal)
                .cloned()
                .ok_or_else(|| RuntimeError::ColumnNotFound(column.name.clone()))?;
            let scalar = scalar_value(stored_value).map_err(RuntimeError::Execution)?;
            if encode_key(column.logical_type, &scalar)?.bytes != key.bytes {
                return Err(RuntimeError::IndexHeapMismatch(descriptor.name.clone()));
            }
            rows.push(DirectRow {
                row_id: row_id.get(),
                values: row
                    .values
                    .into_iter()
                    .map(scalar_value)
                    .collect::<Result<_, _>>()
                    .map_err(RuntimeError::Execution)?,
            });
        }
        Ok(rows)
    }

    /// Parses, binds, and logically plans one SQL statement against the current catalog.
    ///
    /// The returned plan is process-local and carries referenced schema-version
    /// dependencies for compatibility checks immediately before execution.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError`] for lexical, grammar, catalog, name, or type failures.
    pub fn prepare(&self, sql: &str) -> Result<LogicalPlan, RuntimeError> {
        let statement = parse(sql)?;
        let catalog = self.lock_catalog()?.clone().unwrap_or_else(empty_catalog);
        let bound = bind(&statement, &catalog)?;
        Ok(lower(&bound))
    }

    /// Prepares SQL and attaches one authorization-certified table scope.
    ///
    /// The scope is installed immediately above the unique matching table scan,
    /// below structured filters and all semantic operators. This is the public
    /// security boundary required by SQL hybrid retrieval.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError`] when SQL fails, the table is absent, or the plan
    /// does not contain exactly one eligible scan of the selected table.
    pub fn prepare_authorized(
        &self,
        sql: &str,
        table_name: &str,
        candidates: &AuthorizedCandidateSet<RowId>,
    ) -> Result<LogicalPlan, RuntimeError> {
        let table_id = self
            .lock_catalog()?
            .as_ref()
            .and_then(|catalog| catalog.table(table_name))
            .map(|table| table.object_id)
            .ok_or_else(|| RuntimeError::TableNotFound(table_name.to_owned()))?;
        let mut plan = self.prepare(sql)?;
        if attach_authorized_scan(&mut plan.root, table_id, candidates) != 1 {
            return Err(RuntimeError::CandidateSourceMismatch);
        }
        Ok(plan)
    }

    /// Parses, binds, logically plans, and selects physical execution for SQL.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError`] for lexical, grammar, catalog, name, or type failures.
    pub fn prepare_physical(&self, sql: &str) -> Result<PhysicalPlan, RuntimeError> {
        self.prepare_physical_with_statistics(sql, self)
    }

    /// Prepares an authorization-certified physical SQL plan using runtime statistics.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError`] for SQL, authorization-scope, or planning failures.
    pub fn prepare_physical_authorized(
        &self,
        sql: &str,
        table_name: &str,
        candidates: &AuthorizedCandidateSet<RowId>,
    ) -> Result<PhysicalPlan, RuntimeError> {
        self.prepare_physical_authorized_with_statistics(sql, table_name, candidates, self)
    }

    /// Prepares an authorization-certified physical plan with supplied statistics.
    ///
    /// Runtime-owned index evidence remains authoritative; supplied statistics
    /// are accepted only for their exact bound table and schema version.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError`] for SQL, authorization-scope, or malformed-statistics failures.
    pub fn prepare_physical_authorized_with_statistics(
        &self,
        sql: &str,
        table_name: &str,
        candidates: &AuthorizedCandidateSet<RowId>,
        statistics: &impl StatisticsProvider,
    ) -> Result<PhysicalPlan, RuntimeError> {
        let logical = self.prepare_authorized(sql, table_name, candidates)?;
        Ok(physicalize_with_statistics(
            &logical,
            &RuntimePlanningProvider {
                runtime: self,
                statistics,
            },
        )?)
    }

    /// Plans SQL using caller-supplied statistics plus runtime-validated index evidence.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError`] for SQL failures or malformed statistics.
    pub fn prepare_physical_with_statistics(
        &self,
        sql: &str,
        statistics: &impl StatisticsProvider,
    ) -> Result<PhysicalPlan, RuntimeError> {
        let logical = self.prepare(sql)?;
        Ok(physicalize_with_statistics(
            &logical,
            &RuntimePlanningProvider {
                runtime: self,
                statistics,
            },
        )?)
    }

    /// Executes a prepared logical plan through the initial direct path.
    ///
    /// Table reads use the caller's explicit MVCC snapshot. Schema dependencies
    /// are revalidated immediately before execution, so a plan never silently
    /// runs against a changed referenced table.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError`] for a stale plan, cancellation, expression or
    /// parameter failure, missing storage objects, or DDL publication failure.
    pub fn execute(
        &self,
        plan: &LogicalPlan,
        snapshot: Snapshot,
        parameters: &Parameters,
        cancellation: &CancellationToken,
    ) -> Result<QueryResult, RuntimeError> {
        let catalog = self.lock_catalog()?.clone().unwrap_or_else(empty_catalog);
        if !plan.is_compatible_with(&catalog) {
            return Err(RuntimeError::StalePlan);
        }
        execute_direct(
            plan,
            &RuntimeDirectContext {
                runtime: self,
                snapshot,
                transaction: None,
            },
            parameters,
            cancellation,
        )
        .map_err(RuntimeError::Execution)
    }

    /// Executes a prepared plan inside an explicit caller-owned transaction.
    ///
    /// Reads observe the transaction snapshot and modifying operators append
    /// versions owned by that transaction. The caller remains responsible for
    /// commit or abort, including after an execution error.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError`] for a stale plan, invalid parameters or values,
    /// cancellation, write conflicts, or storage failure.
    pub fn execute_in_transaction(
        &self,
        plan: &LogicalPlan,
        transaction: Transaction,
        parameters: &Parameters,
        cancellation: &CancellationToken,
    ) -> Result<QueryResult, RuntimeError> {
        let modifying = logical_operator_modifies(&plan.root);
        let _data_serial = modifying.then(|| self.lock_catalog_serial()).transpose()?;
        self.transactions.validate_active(transaction)?;
        let catalog = self.lock_catalog()?.clone().unwrap_or_else(empty_catalog);
        if !plan.is_compatible_with(&catalog) {
            return Err(RuntimeError::StalePlan);
        }
        let result = execute_direct(
            plan,
            &RuntimeDirectContext {
                runtime: self,
                snapshot: transaction.snapshot,
                transaction: Some(transaction),
            },
            parameters,
            cancellation,
        );
        if result.is_err() && modifying {
            self.transactions.mark_failed(transaction)?;
        }
        result.map_err(RuntimeError::Execution)
    }

    /// Executes a prepared read plan and exposes adaptive columnar batches.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError`] for stale plans, invalid budgets, cancellation,
    /// expression/storage failures, or exhausted query memory.
    pub fn execute_batch<'a>(
        &'a self,
        plan: &'a LogicalPlan,
        snapshot: Snapshot,
        parameters: &'a Parameters,
        cancellation: &CancellationToken,
        budget: ExecutionBudget,
    ) -> Result<BatchResult<'a>, RuntimeError> {
        let catalog = self.lock_catalog()?.clone().unwrap_or_else(empty_catalog);
        if !plan.is_compatible_with(&catalog) {
            return Err(RuntimeError::StalePlan);
        }
        let context: Arc<dyn DirectContext + 'a> = Arc::new(RuntimeDirectContext {
            runtime: self,
            snapshot,
            transaction: None,
        });
        execute_adaptive_batch(plan, &context, parameters, cancellation, budget)
            .map_err(RuntimeError::Execution)
    }

    /// Executes a physical plan using its selected direct or batch family.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError`] for stale plans, execution failures, invalid
    /// budgets, cancellation, or storage errors.
    pub fn execute_physical<'a>(
        &'a self,
        plan: &'a PhysicalPlan,
        snapshot: Snapshot,
        parameters: &'a Parameters,
        cancellation: &CancellationToken,
        budget: ExecutionBudget,
    ) -> Result<PhysicalQueryResult<'a>, RuntimeError> {
        let catalog = self.lock_catalog()?.clone().unwrap_or_else(empty_catalog);
        if !plan.is_compatible_with(&catalog) {
            return Err(RuntimeError::StalePlan);
        }
        match plan.execution_mode {
            ExecutionMode::Direct => execute_physical_direct(
                plan,
                &RuntimeDirectContext {
                    runtime: self,
                    snapshot,
                    transaction: None,
                },
                parameters,
                cancellation,
            )
            .map(PhysicalQueryResult::Direct)
            .map_err(RuntimeError::Execution),
            ExecutionMode::Batch => {
                let context: Arc<dyn DirectContext + 'a> = Arc::new(RuntimeDirectContext {
                    runtime: self,
                    snapshot,
                    transaction: None,
                });
                execute_physical_batch(plan, &context, parameters, cancellation, budget)
                    .map(PhysicalQueryResult::Batch)
                    .map_err(RuntimeError::Execution)
            }
        }
    }

    /// Removes a table and its dependent indexes from the durable catalog.
    ///
    /// Physical pages remain unavailable for reuse until later clean
    /// maintenance. Drop fails while any external table handle is live.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError`] for active transactions, live handles, missing
    /// metadata, legacy catalogs, or catalog publication failure.
    pub fn drop_table(&self, name: &str) -> Result<(), RuntimeError> {
        let _serial = self.lock_catalog_serial()?;
        let _clean = self.transactions.begin_clean_maintenance()?;
        if self.legacy_catalog {
            return Err(RuntimeError::LegacyCatalogRequiresMigration);
        }
        let mut catalog = self.lock_catalog()?;
        let current = catalog
            .as_ref()
            .ok_or_else(|| RuntimeError::TableNotFound(name.to_owned()))?;
        let table_id = current
            .table(name)
            .map(|table| table.object_id)
            .ok_or_else(|| RuntimeError::TableNotFound(name.to_owned()))?;
        let mut tables = self.lock_tables()?;
        let mut indexes = self.lock_indexes()?;
        let table = tables
            .get(&table_id)
            .ok_or_else(|| RuntimeError::TableNotFound(name.to_owned()))?;
        if Arc::strong_count(table) != 1 {
            return Err(RuntimeError::TableInUse(name.to_owned()));
        }
        if current.ai_objects.iter().any(|object| {
            matches!(object, AiCatalogObject::GeneratedValue(value)
                if value.output_table_id == table_id
                    || value.sources.iter().any(|source| source.table_id == table_id))
        }) {
            return Err(RuntimeError::AiObjectInUse(name.to_owned()));
        }
        let mut next = current.clone();
        let index_ids: Vec<_> = next
            .indexes
            .iter()
            .filter(|index| index.table_id == table_id)
            .map(|index| index.object_id)
            .collect();
        let full_text_index_ids: Vec<_> = next
            .full_text_indexes
            .iter()
            .filter(|index| index.table_id == table_id)
            .map(|index| index.object_id)
            .collect();
        next.tables.retain(|table| table.object_id != table_id);
        next.statistics
            .retain(|statistics| statistics.table_id != table_id);
        next.indexes.retain(|index| index.table_id != table_id);
        next.full_text_indexes
            .retain(|index| index.table_id != table_id);
        next.objects.retain(|object| {
            object.object_id != table_id
                && !index_ids.contains(&object.object_id)
                && !full_text_index_ids.contains(&object.object_id)
        });
        next.generation = next
            .generation
            .checked_add(1)
            .ok_or(RuntimeError::IdentityExhausted)?;
        next.validate()?;
        SystemCatalog::publish(Arc::clone(&self.pool), next.clone())?;
        tables.remove(&table_id);
        for index_id in index_ids {
            indexes.remove(&index_id);
        }
        *catalog = Some(next);
        Ok(())
    }

    /// Runs the ordered RFC-0027 clean-maintenance lifecycle.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError`] for active work, invalid ownership, durability,
    /// recycling, or reclamation failure.
    pub fn maintain(
        &self,
        objects: Vec<OwnedObject>,
        options: MaintenanceOptions,
    ) -> Result<MaintenanceReport, RuntimeError> {
        let _serial = self.lock_catalog_serial()?;
        if self.lock_catalog()?.is_some() {
            return Err(RuntimeError::UseCatalogMaintenance);
        }
        Ok(self.maintenance.run(objects, options)?)
    }

    /// Runs clean maintenance using ownership discovered from runtime tables.
    ///
    /// The clean transaction guard is acquired before page graphs are
    /// refreshed, so callers cannot publish stale ownership vectors.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError`] for active work, invalid metadata, durability,
    /// WAL recycling, or bounded reclamation failure.
    pub fn maintain_catalog(
        &self,
        options: MaintenanceOptions,
    ) -> Result<MaintenanceReport, RuntimeError> {
        if options.reclamation_page_budget == 0 {
            return Err(MaintenanceError::ZeroReclamationBudget.into());
        }
        let _serial = self.lock_catalog_serial()?;
        self.maintain_catalog_locked(options)
    }

    fn maintain_catalog_locked(
        &self,
        options: MaintenanceOptions,
    ) -> Result<MaintenanceReport, RuntimeError> {
        let clean = self.transactions.begin_clean_maintenance()?;
        let mut catalog_state = self.lock_catalog()?;
        let tables = self.lock_tables()?;
        let indexes = self.lock_indexes()?;
        let job_queue = self.lock_job_queue()?;
        self.pool.flush_all()?;
        let mut next = catalog_state.clone().unwrap_or_else(empty_catalog);
        let mut objects: Vec<_> = std::mem::take(&mut next.objects)
            .into_iter()
            .filter(|object| {
                !matches!(
                    object.kind,
                    ObjectKind::Table | ObjectKind::Index | ObjectKind::AiJobQueue
                )
            })
            .collect();
        for descriptor in &next.tables {
            let table = tables
                .get(&descriptor.object_id)
                .ok_or_else(|| RuntimeError::TableNotFound(descriptor.name.clone()))?;
            objects.push(table.ownership_descriptor(descriptor.object_id)?);
        }
        for descriptor in &next.indexes {
            let index = indexes
                .get(&descriptor.object_id)
                .ok_or_else(|| RuntimeError::IndexNotFound(descriptor.name.clone()))?;
            objects.push(OwnedObject {
                object_id: descriptor.object_id,
                kind: ObjectKind::Index,
                root: descriptor.root,
                pages: index.reachable_pages()?,
            });
        }
        if let Some(queue) = job_queue.as_ref() {
            let mut pages = queue.heap.reachable_pages()?;
            pages.extend(queue.idempotency_index.reachable_pages()?);
            pages.sort_unstable();
            pages.dedup();
            objects.push(OwnedObject {
                object_id: queue.descriptor.storage_id,
                kind: ObjectKind::AiJobQueue,
                root: queue.descriptor.heap_root,
                pages,
            });
        }
        objects.sort_by_key(|object| object.object_id);
        next.objects = objects;
        next.generation = next
            .generation
            .checked_add(1)
            .ok_or(RuntimeError::IdentityExhausted)?;
        next.validate()?;
        let published = SystemCatalog::publish(Arc::clone(&self.pool), next.clone())?;
        *catalog_state = Some(next);
        let checkpoint_lsn = clean.checkpoint_outcomes()?;
        self.pool.publish_checkpoint(checkpoint_lsn.0)?;
        self.checkpoint_lsn
            .store(checkpoint_lsn.0, Ordering::Release);
        let wal_recycled = if options.recycle_wal {
            let recycled = self
                .wal
                .lock()
                .map_err(|_| RuntimeError::Poisoned("write-ahead log"))?
                .recycle_to_clean_checkpoint()?;
            if recycled != checkpoint_lsn {
                return Err(MaintenanceError::CheckpointMismatch {
                    expected: checkpoint_lsn,
                    actual: recycled,
                }
                .into());
            }
            true
        } else {
            false
        };
        let reclamation = published.reclaim_unowned(options.reclamation_page_budget)?;
        Ok(MaintenanceReport {
            checkpoint_lsn,
            catalog_root: published.root_page(),
            wal_recycled,
            reclamation,
        })
    }

    /// Publishes a governed clean checkpoint and refreshes catalog ownership.
    ///
    /// Unlike the low-level storage checkpoint primitive, this operation
    /// orders page flush, outcome durability, superblock publication, and a
    /// bounded ownership sweep through the transactional coordinator.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError`] for active work, corruption, or durability failure.
    pub fn checkpoint(&self) -> Result<MaintenanceReport, RuntimeError> {
        self.maintain_catalog(MaintenanceOptions {
            recycle_wal: false,
            reclamation_page_budget: 1,
        })
    }

    /// Reclaims obsolete heap, row-directory, and secondary-index versions.
    ///
    /// One transaction covers the logical compaction pass. A concluding clean
    /// maintenance boundary refreshes ownership and performs bounded global
    /// reclamation before returning success.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError`] for zero budgets, active/conflicting work,
    /// corrupt objects, or transaction and maintenance failure.
    pub fn vacuum(&self, options: VacuumOptions) -> Result<RuntimeVacuumReport, RuntimeError> {
        if options.pages_per_table == 0 || options.reclamation_page_budget == 0 {
            return Err(RuntimeError::InvalidAdministrationBudget);
        }
        let _serial = self.lock_catalog_serial()?;
        let clean_probe = self.transactions.begin_clean_maintenance()?;
        drop(clean_probe);
        let catalog = self.lock_catalog()?.clone().unwrap_or_else(empty_catalog);
        let transaction = self.transactions.begin(IsolationLevel::Snapshot)?;
        let logical = (|| -> Result<Vec<TableVacuumReport>, RuntimeError> {
            let tables = self.lock_tables()?;
            let indexes = self.lock_indexes()?;
            let mut reports = Vec::with_capacity(catalog.tables.len());
            for descriptor in &catalog.tables {
                let table = tables
                    .get(&descriptor.object_id)
                    .ok_or_else(|| RuntimeError::TableNotFound(descriptor.name.clone()))?;
                let heap = table.vacuum(transaction, options.pages_per_table)?;
                let mut index_entries_reclaimed = 0_usize;
                for index in catalog
                    .indexes
                    .iter()
                    .filter(|index| index.table_id == descriptor.object_id)
                {
                    let tree = indexes
                        .get(&index.object_id)
                        .ok_or_else(|| RuntimeError::IndexNotFound(index.name.clone()))?;
                    index_entries_reclaimed = index_entries_reclaimed
                        .checked_add(tree.compact(transaction)?)
                        .ok_or(RuntimeError::IdentityExhausted)?;
                }
                reports.push(TableVacuumReport {
                    table_name: descriptor.name.clone(),
                    heap,
                    index_entries_reclaimed,
                });
            }
            Ok(reports)
        })();
        let tables = match logical {
            Ok(reports) => {
                self.transactions.commit(transaction)?;
                reports
            }
            Err(error) => {
                self.transactions.abort(transaction)?;
                return Err(error);
            }
        };
        let maintenance = self.maintain_catalog_locked(MaintenanceOptions {
            recycle_wal: options.recycle_wal,
            reclamation_page_budget: options.reclamation_page_budget,
        })?;
        Ok(RuntimeVacuumReport {
            tables,
            maintenance,
        })
    }

    /// Collects and durably publishes exact visible table statistics.
    ///
    /// All tables are read from one MVCC snapshot while catalog mutation and
    /// governed DML are excluded. Statistics are keyed by table identity and
    /// schema version and also cached by the current runtime planner.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError`] for transaction, scan, encoding, or synchronization failure.
    pub fn analyze(&self) -> Result<AnalyzeReport, RuntimeError> {
        let _serial = self.lock_catalog_serial()?;
        let clean_probe = self.transactions.begin_clean_maintenance()?;
        drop(clean_probe);
        let catalog = self.lock_catalog()?.clone().unwrap_or_else(empty_catalog);
        let transaction = self.transactions.begin(IsolationLevel::Snapshot)?;
        let collected = (|| -> Result<Vec<TableStatistics>, RuntimeError> {
            let tables = self.lock_tables()?;
            let mut output = Vec::with_capacity(catalog.tables.len());
            for descriptor in &catalog.tables {
                let table = tables
                    .get(&descriptor.object_id)
                    .ok_or_else(|| RuntimeError::TableNotFound(descriptor.name.clone()))?;
                let rows = table.scan(transaction.snapshot)?;
                output.push(analyze_table(descriptor, &rows)?);
            }
            Ok(output)
        })();
        let tables = match collected {
            Ok(tables) => {
                self.transactions.commit(transaction)?;
                tables
            }
            Err(error) => {
                self.transactions.abort(transaction)?;
                return Err(error);
            }
        };
        let mut catalog_state = self.lock_catalog()?;
        let mut next = catalog_state.clone().unwrap_or_else(empty_catalog);
        next.statistics = tables.iter().map(catalog_statistics).collect();
        next.generation = next
            .generation
            .checked_add(1)
            .ok_or(RuntimeError::IdentityExhausted)?;
        next.validate()?;
        SystemCatalog::publish(Arc::clone(&self.pool), next.clone())?;
        *catalog_state = Some(next);
        let mut statistics = self.lock_statistics()?;
        statistics.clear();
        statistics.extend(
            tables
                .iter()
                .cloned()
                .map(|table| ((table.table_id, table.schema_version), table)),
        );
        Ok(AnalyzeReport { tables })
    }

    /// Rebuilds one secondary index and atomically publishes its replacement root.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError`] for missing metadata, duplicate unique keys,
    /// active work, or build and catalog-publication failure.
    pub fn reindex(&self, name: &str) -> Result<ReindexReport, RuntimeError> {
        let _serial = self.lock_catalog_serial()?;
        let clean_probe = self.transactions.begin_clean_maintenance()?;
        drop(clean_probe);
        let mut catalog_state = self.lock_catalog()?;
        let mut next = catalog_state
            .clone()
            .ok_or_else(|| RuntimeError::IndexNotFound(name.to_owned()))?;
        let position = next
            .indexes
            .iter()
            .position(|index| index.name.eq_ignore_ascii_case(name))
            .ok_or_else(|| RuntimeError::IndexNotFound(name.to_owned()))?;
        let descriptor = next.indexes[position].clone();
        let table_descriptor = next
            .tables
            .iter()
            .find(|table| table.object_id == descriptor.table_id)
            .cloned()
            .ok_or_else(|| RuntimeError::IndexNotFound(name.to_owned()))?;
        let column = table_descriptor
            .columns
            .iter()
            .find(|column| Some(column.column_id) == descriptor.column_ids.first().copied())
            .cloned()
            .ok_or_else(|| RuntimeError::IndexNotFound(name.to_owned()))?;
        let table = self
            .lock_tables()?
            .get(&descriptor.table_id)
            .cloned()
            .ok_or_else(|| RuntimeError::TableNotFound(table_descriptor.name.clone()))?;
        let replacement = Arc::new(BPlusTree::create(
            Arc::clone(&self.pool),
            Arc::clone(&self.transactions),
        )?);
        let build_transaction = self.transactions.begin(IsolationLevel::Snapshot)?;
        let build_result = (|| -> Result<u64, RuntimeError> {
            let mut unique_keys = HashSet::new();
            let mut rows_indexed = 0_u64;
            let ordinal =
                usize::try_from(column.ordinal).map_err(|_| RuntimeError::IdentityExhausted)?;
            for (row_id, row) in table.scan(build_transaction.snapshot)? {
                let value = row
                    .values
                    .get(ordinal)
                    .cloned()
                    .ok_or_else(|| RuntimeError::ColumnNotFound(column.name.clone()))?;
                let scalar = scalar_value(value).map_err(RuntimeError::Execution)?;
                let key = encode_key(column.logical_type, &scalar)?;
                if descriptor.unique
                    && key.equality_matchable
                    && !unique_keys.insert(key.bytes.clone())
                {
                    return Err(RuntimeError::UniqueIndexBuild(descriptor.name.clone()));
                }
                replacement.insert(build_transaction, &key.bytes, &encode_row_id(row_id))?;
                rows_indexed = rows_indexed
                    .checked_add(1)
                    .ok_or(RuntimeError::IdentityExhausted)?;
            }
            Ok(rows_indexed)
        })();
        let rows_indexed = match build_result {
            Ok(count) => {
                self.transactions.commit(build_transaction)?;
                count
            }
            Err(error) => {
                self.transactions.abort(build_transaction)?;
                return Err(error);
            }
        };
        replacement.flush()?;
        let _clean = self.transactions.begin_clean_maintenance()?;
        let previous_root = descriptor.root;
        next.indexes[position].root = replacement.root_page();
        let owner = next
            .objects
            .iter_mut()
            .find(|object| object.object_id == descriptor.object_id)
            .ok_or_else(|| RuntimeError::IndexNotFound(name.to_owned()))?;
        owner.root = replacement.root_page();
        owner.pages = replacement.reachable_pages()?;
        next.generation = next
            .generation
            .checked_add(1)
            .ok_or(RuntimeError::IdentityExhausted)?;
        next.validate()?;
        SystemCatalog::publish(Arc::clone(&self.pool), next.clone())?;
        self.lock_indexes()?
            .insert(descriptor.object_id, Arc::clone(&replacement));
        *catalog_state = Some(next);
        Ok(ReindexReport {
            index_name: descriptor.name,
            previous_root,
            new_root: replacement.root_page(),
            rows_indexed,
        })
    }

    /// Validates physical pages, catalog/object graphs, indexes, visible index
    /// references, and the published WAL checkpoint without modifying storage.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError`] on the first authoritative integrity failure.
    #[allow(clippy::too_many_lines)] // Ordered full-graph validation is intentionally linear.
    pub fn deep_integrity_check(&self) -> Result<DeepIntegrityReport, RuntimeError> {
        let _serial = self.lock_catalog_serial()?;
        let catalog = self.lock_catalog()?.clone().unwrap_or_else(empty_catalog);
        catalog.validate()?;
        let allocation = self.pool.allocation_snapshot()?;
        let derived_pages: HashSet<_> = catalog
            .objects
            .iter()
            .filter(|object| {
                matches!(
                    object.kind,
                    ObjectKind::HnswIndex | ObjectKind::FullTextIndex
                )
            })
            .flat_map(|object| object.pages.iter().copied())
            .collect();
        let mut corrupt_derived_pages = HashSet::new();
        for page_number in 0..allocation.page_count {
            let page_id = PageId(page_number);
            match self.pool.pin(page_id) {
                Ok(page) => drop(page),
                Err(_) if derived_pages.contains(&page_id) => {
                    corrupt_derived_pages.insert(page_id);
                }
                Err(error) => return Err(error.into()),
            }
        }
        let tables = self.lock_tables()?;
        let indexes = self.lock_indexes()?;
        let mut protected: HashSet<_> = if allocation.catalog_root.0 == 0 {
            HashSet::new()
        } else if let Some(system) =
            SystemCatalog::open_if_system(Arc::clone(&self.pool), allocation.catalog_root)?
        {
            system.protected_pages().into_iter().collect()
        } else {
            OwnershipCatalog::open(Arc::clone(&self.pool), allocation.catalog_root)?
                .protected_pages()
                .into_iter()
                .collect()
        };
        protected.insert(PageId(0));
        protected.insert(PageId(1));
        for table in &catalog.tables {
            let runtime_table = tables
                .get(&table.object_id)
                .ok_or_else(|| RuntimeError::TableNotFound(table.name.clone()))?;
            protected.extend(runtime_table.reachable_pages()?);
        }
        for index in &catalog.indexes {
            let runtime_index = indexes
                .get(&index.object_id)
                .ok_or_else(|| RuntimeError::IndexNotFound(index.name.clone()))?;
            runtime_index.check_integrity()?;
            protected.extend(runtime_index.reachable_pages()?);
        }
        for segment in &catalog.vector_segments {
            let owner = catalog
                .objects
                .iter()
                .find(|object| object.object_id == segment.object_id)
                .ok_or(RuntimeError::IntegrityViolation(
                    "vector segment has no ownership descriptor",
                ))?;
            let (records, pages) = open_segment(&self.pool, segment.root)?;
            let mut pages = pages;
            pages.sort_unstable();
            if records.is_empty()
                || records.iter().any(|record| {
                    record.reference().segment_id() != segment.object_id.get()
                        || record.vector_type() != segment.vector_type
                })
                || pages != owner.pages
            {
                return Err(RuntimeError::IntegrityViolation(
                    "vector segment disagrees with catalog ownership",
                ));
            }
        }
        let mut hnsw_indexes_checked = 0;
        let mut corrupt_hnsw_indexes = 0;
        for index in &catalog.hnsw_indexes {
            let owner = catalog
                .objects
                .iter()
                .find(|object| object.object_id == index.object_id)
                .ok_or(RuntimeError::IntegrityViolation(
                    "HNSW index has no ownership descriptor",
                ))?;
            let segment = catalog
                .vector_segments
                .iter()
                .find(|segment| segment.object_id == index.segment_id)
                .ok_or(RuntimeError::IntegrityViolation(
                    "HNSW index has no source vector segment",
                ))?;
            let corrupt = owner
                .pages
                .iter()
                .any(|page| corrupt_derived_pages.contains(page))
                || match open_graph(&self.pool, index.root) {
                    Ok((graph, mut pages)) => {
                        pages.sort_unstable();
                        let source = open_segment(&self.pool, segment.root)?;
                        pages != owner.pages
                            || !hnsw_matches_source(&graph, index, segment, &source.0)
                    }
                    Err(_) => true,
                };
            if corrupt {
                corrupt_hnsw_indexes += 1;
            } else {
                hnsw_indexes_checked += 1;
            }
        }
        let mut full_text_indexes_checked = 0;
        let mut corrupt_full_text_indexes = 0;
        for index in &catalog.full_text_indexes {
            let owner = catalog
                .objects
                .iter()
                .find(|object| object.object_id == index.object_id)
                .ok_or(RuntimeError::IntegrityViolation(
                    "full-text index has no ownership descriptor",
                ))?;
            let table = catalog
                .tables
                .iter()
                .find(|table| table.object_id == index.table_id)
                .ok_or(RuntimeError::IntegrityViolation(
                    "full-text index has no source table",
                ))?;
            let corrupt = owner
                .pages
                .iter()
                .any(|page| corrupt_derived_pages.contains(page))
                || match open_full_text_segment(&self.pool, index.root) {
                    Ok((segment, mut pages)) => {
                        pages.sort_unstable();
                        pages != owner.pages || !full_text_matches_source(&segment, index, table)
                    }
                    Err(_) => true,
                };
            if corrupt {
                corrupt_full_text_indexes += 1;
            } else {
                full_text_indexes_checked += 1;
            }
        }
        if allocation
            .free_pages
            .iter()
            .any(|page| protected.contains(page))
        {
            return Err(RuntimeError::IntegrityViolation(
                "reachable page is also published as free",
            ));
        }
        drop(indexes);
        drop(tables);
        let index_entries_checked = self.cross_check_indexes(&catalog)?;
        let checkpoint_lsn = self.checkpoint_lsn.load(Ordering::Acquire);
        if checkpoint_lsn != 0
            && !self
                .wal
                .lock()
                .map_err(|_| RuntimeError::Poisoned("write-ahead log"))?
                .records()
                .iter()
                .any(|record| {
                    record.record_type == RecordType::Checkpoint && record.lsn.0 == checkpoint_lsn
                })
        {
            return Err(RuntimeError::IntegrityViolation(
                "published checkpoint is absent from the WAL",
            ));
        }
        let free: HashSet<_> = allocation.free_pages.into_iter().collect();
        let reclaimable_orphan_pages = (2..allocation.page_count)
            .map(PageId)
            .filter(|page| !protected.contains(page) && !free.contains(page))
            .count();
        Ok(DeepIntegrityReport {
            pages_checked: allocation.page_count,
            tables_checked: catalog.tables.len(),
            indexes_checked: catalog.indexes.len(),
            vector_segments_checked: catalog.vector_segments.len(),
            hnsw_indexes_checked,
            corrupt_hnsw_indexes,
            full_text_indexes_checked,
            corrupt_full_text_indexes,
            index_entries_checked,
            checkpoint_lsn,
            reclaimable_orphan_pages,
        })
    }

    fn cross_check_indexes(&self, catalog: &SystemCatalogSnapshot) -> Result<u64, RuntimeError> {
        let transaction = self.transactions.begin(IsolationLevel::Snapshot)?;
        let result = (|| -> Result<u64, RuntimeError> {
            let tables = self.lock_tables()?;
            let indexes = self.lock_indexes()?;
            let mut checked = 0_u64;
            for descriptor in &catalog.indexes {
                let index = indexes
                    .get(&descriptor.object_id)
                    .ok_or_else(|| RuntimeError::IndexNotFound(descriptor.name.clone()))?;
                let table_descriptor = catalog
                    .tables
                    .iter()
                    .find(|table| table.object_id == descriptor.table_id)
                    .ok_or_else(|| RuntimeError::IndexNotFound(descriptor.name.clone()))?;
                let table = tables
                    .get(&descriptor.table_id)
                    .ok_or_else(|| RuntimeError::TableNotFound(table_descriptor.name.clone()))?;
                let column = table_descriptor
                    .columns
                    .iter()
                    .find(|column| Some(column.column_id) == descriptor.column_ids.first().copied())
                    .ok_or_else(|| RuntimeError::IndexNotFound(descriptor.name.clone()))?;
                for entry in index.range(transaction.snapshot, None, None)? {
                    let row_id = decode_row_id(&entry.value)?;
                    let row = table.get(transaction.snapshot, row_id)?;
                    let value = row
                        .values
                        .get(column.ordinal as usize)
                        .cloned()
                        .ok_or_else(|| RuntimeError::ColumnNotFound(column.name.clone()))?;
                    let scalar = scalar_value(value).map_err(RuntimeError::Execution)?;
                    if encode_key(column.logical_type, &scalar)?.bytes != entry.key {
                        return Err(RuntimeError::IndexHeapMismatch(descriptor.name.clone()));
                    }
                    checked = checked
                        .checked_add(1)
                        .ok_or(RuntimeError::IdentityExhausted)?;
                }
            }
            Ok(checked)
        })();
        match result {
            Ok(count) => {
                self.transactions.commit(transaction)?;
                Ok(count)
            }
            Err(error) => {
                self.transactions.abort(transaction)?;
                Err(error)
            }
        }
    }

    /// Creates a checksummed, atomically published database/WAL backup bundle.
    ///
    /// The operation establishes a clean transaction boundary, flushes every
    /// data page, publishes a matching outcome checkpoint, and retains the
    /// maintenance guard until both source files have been copied.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError`] for active transactions, durability failure,
    /// an existing destination, or backup publication failure.
    pub fn backup(&self, bundle_path: impl AsRef<Path>) -> Result<BackupReport, RuntimeError> {
        let bundle_path = bundle_path.as_ref();
        ensure_bundle_destination(bundle_path)?;
        let _serial = self.lock_catalog_serial()?;
        let clean = self.transactions.begin_clean_maintenance()?;
        self.pool.flush_all()?;
        let checkpoint_lsn = clean.checkpoint_outcomes()?;
        self.pool.publish_checkpoint(checkpoint_lsn.0)?;
        self.checkpoint_lsn
            .store(checkpoint_lsn.0, Ordering::Release);
        let database_uuid = *self
            .wal
            .lock()
            .map_err(|_| RuntimeError::Poisoned("write-ahead log"))?
            .database_uuid()
            .as_bytes();
        Ok(create_bundle(
            &self.database_path,
            bundle_path,
            database_uuid,
            checkpoint_lsn.0,
        )?)
    }

    /// Restores a validated backup bundle to a new database/WAL pair.
    ///
    /// Both destination paths must be absent. The WAL is durably published
    /// first and the database file last, making database-path existence the
    /// successful restore marker.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError`] for invalid manifests, corruption, UUID or
    /// checkpoint disagreement, existing destinations, or publication failure.
    pub fn restore(
        bundle_path: impl AsRef<Path>,
        database_path: impl AsRef<Path>,
    ) -> Result<RestoreReport, RuntimeError> {
        Ok(restore_bundle(
            bundle_path.as_ref(),
            database_path.as_ref(),
        )?)
    }

    fn assemble(
        database_path: PathBuf,
        database: DatabaseFile,
        wal: Arc<Mutex<Wal>>,
    ) -> Result<Self, RuntimeError> {
        let checkpoint_lsn = database.metadata().checkpoint_lsn;
        let transactions = Arc::new(TransactionManager::new(Arc::clone(&wal))?);
        let pool = Arc::new(BufferPool::new(
            WalProtectedStore::new(database, Arc::clone(&wal)),
            256,
        )?);
        let maintenance = MaintenanceCoordinator::new(
            Arc::clone(&pool),
            Arc::clone(&transactions),
            Arc::clone(&wal),
        );
        let catalog_root = pool.allocation_snapshot()?.catalog_root;
        let (catalog, legacy_catalog) = if catalog_root.0 == 0 {
            (None, false)
        } else {
            match SystemCatalog::open_if_system(Arc::clone(&pool), catalog_root)? {
                Some(catalog) => (Some(catalog.snapshot().clone()), false),
                None => (None, true),
            }
        };
        let mut tables = HashMap::new();
        let mut indexes = HashMap::new();
        if let Some(snapshot) = &catalog {
            for descriptor in &snapshot.tables {
                let table = TransactionalHeap::open_from_directory(
                    Arc::clone(&pool),
                    Arc::clone(&transactions),
                    descriptor.row_directory_root,
                )?;
                tables.insert(descriptor.object_id, Arc::new(table));
            }
            for descriptor in &snapshot.indexes {
                let index = BPlusTree::open(
                    Arc::clone(&pool),
                    Arc::clone(&transactions),
                    descriptor.root,
                )?;
                indexes.insert(descriptor.object_id, Arc::new(index));
            }
        }
        let statistics = catalog
            .as_ref()
            .map(|catalog| {
                catalog
                    .statistics
                    .iter()
                    .map(planner_statistics)
                    .map(|table| ((table.table_id, table.schema_version), table))
                    .collect()
            })
            .unwrap_or_default();
        let job_queue = catalog
            .as_ref()
            .and_then(|catalog| {
                catalog.ai_objects.iter().find_map(|object| match object {
                    AiCatalogObject::JobQueue(descriptor) => Some(*descriptor),
                    _ => None,
                })
            })
            .map(|descriptor| -> Result<RuntimeJobQueue, RuntimeError> {
                Ok(RuntimeJobQueue {
                    descriptor,
                    heap: Arc::new(TransactionalHeap::open_from_directory(
                        Arc::clone(&pool),
                        Arc::clone(&transactions),
                        descriptor.heap_root,
                    )?),
                    idempotency_index: Arc::new(BPlusTree::open(
                        Arc::clone(&pool),
                        Arc::clone(&transactions),
                        descriptor.idempotency_index_root,
                    )?),
                })
            })
            .transpose()?;
        Ok(Self {
            database_path,
            pool,
            transactions,
            wal,
            maintenance,
            catalog: Mutex::new(catalog),
            tables: Mutex::new(tables),
            indexes: Mutex::new(indexes),
            statistics: Mutex::new(statistics),
            model_providers: Mutex::new(HashMap::new()),
            job_queue: Mutex::new(job_queue),
            catalog_serial: Mutex::new(()),
            checkpoint_lsn: AtomicU64::new(checkpoint_lsn),
            legacy_catalog,
        })
    }

    fn lock_catalog(&self) -> Result<MutexGuard<'_, Option<SystemCatalogSnapshot>>, RuntimeError> {
        self.catalog
            .lock()
            .map_err(|_| RuntimeError::Poisoned("system catalog"))
    }

    fn lock_model_providers(&self) -> Result<MutexGuard<'_, RuntimeModelProviders>, RuntimeError> {
        self.model_providers
            .lock()
            .map_err(|_| RuntimeError::Poisoned("model provider registry"))
    }

    fn lock_job_queue(&self) -> Result<MutexGuard<'_, Option<RuntimeJobQueue>>, RuntimeError> {
        self.job_queue
            .lock()
            .map_err(|_| RuntimeError::Poisoned("inference job queue"))
    }

    fn open_job_queue(&self) -> Result<RuntimeJobQueue, RuntimeError> {
        self.lock_job_queue()?
            .clone()
            .ok_or(RuntimeError::InferenceJobQueueNotInitialized)
    }

    fn mutate_leased_job(
        &self,
        lease: &InferenceJobLease,
        now_unix_micros: u64,
        mutation: impl FnOnce(&mut InferenceJob) -> Result<(), RuntimeError>,
    ) -> Result<InferenceJob, RuntimeError> {
        if now_unix_micros == 0 {
            return Err(RuntimeError::InvalidInferenceJobTiming);
        }
        let queue = self.open_job_queue()?;
        let transaction = self.transactions.begin(IsolationLevel::Snapshot)?;
        let result = (|| {
            let record = queue.heap.get(transaction.snapshot, lease.job.job_id)?;
            let mut job = decode_job(lease.job.job_id, &record)?;
            if job.state != InferenceJobState::Running
                || job.lease_owner.as_deref() != Some(lease.worker_id.as_str())
                || job.lease_epoch != lease.lease_epoch
                || job.lease_expires_unix_micros <= now_unix_micros
            {
                return Err(RuntimeError::InferenceJobLeaseRejected);
            }
            mutation(&mut job)?;
            job.updated_at_unix_micros = now_unix_micros;
            update_job(&queue, transaction, &job)?;
            Ok(job)
        })();
        finish_internal_transaction(&self.transactions, transaction, result)
    }

    fn publish_ai_mutation<T>(
        &self,
        mutation: impl FnOnce(&mut SystemCatalogSnapshot) -> Result<T, RuntimeError>,
    ) -> Result<T, RuntimeError> {
        let _serial = self.lock_catalog_serial()?;
        let _clean = self.transactions.begin_clean_maintenance()?;
        if self.legacy_catalog {
            return Err(RuntimeError::LegacyCatalogRequiresMigration);
        }
        let mut catalog = self.lock_catalog()?;
        let mut next = catalog.clone().unwrap_or_else(empty_catalog);
        let result = mutation(&mut next)?;
        next.generation = next
            .generation
            .checked_add(1)
            .ok_or(RuntimeError::IdentityExhausted)?;
        next.ai_objects.sort_by_key(AiCatalogObject::object_id);
        next.validate()?;
        SystemCatalog::publish(Arc::clone(&self.pool), next.clone())?;
        *catalog = Some(next);
        Ok(result)
    }

    fn mutate_generated_value(
        &self,
        object_id: ObjectId,
        mutation: impl FnOnce(&mut GeneratedValueDescriptor) -> Result<(), RuntimeError>,
    ) -> Result<GeneratedValueDescriptor, RuntimeError> {
        self.publish_ai_mutation(move |snapshot| {
            let value = snapshot
                .ai_objects
                .iter_mut()
                .find_map(|object| match object {
                    AiCatalogObject::GeneratedValue(value) if value.object_id == object_id => {
                        Some(value)
                    }
                    _ => None,
                })
                .ok_or_else(|| {
                    RuntimeError::AiObjectNotFound(format!("generated-value:{}", object_id.get()))
                })?;
            mutation(value)?;
            Ok(value.clone())
        })
    }

    fn lock_tables(&self) -> Result<MutexGuard<'_, HashMap<ObjectId, RuntimeTable>>, RuntimeError> {
        self.tables
            .lock()
            .map_err(|_| RuntimeError::Poisoned("runtime table registry"))
    }

    fn lock_indexes(
        &self,
    ) -> Result<MutexGuard<'_, HashMap<ObjectId, RuntimeIndex>>, RuntimeError> {
        self.indexes
            .lock()
            .map_err(|_| RuntimeError::Poisoned("runtime index registry"))
    }

    fn lock_statistics(&self) -> Result<MutexGuard<'_, RuntimeStatistics>, RuntimeError> {
        self.statistics
            .lock()
            .map_err(|_| RuntimeError::Poisoned("runtime statistics cache"))
    }

    fn lock_catalog_serial(&self) -> Result<MutexGuard<'_, ()>, RuntimeError> {
        self.catalog_serial
            .lock()
            .map_err(|_| RuntimeError::Poisoned("catalog mutation"))
    }

    /// Returns the current exclusive WAL durability boundary.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError`] when WAL synchronization is poisoned.
    pub fn durable_wal_lsn(&self) -> Result<u64, RuntimeError> {
        Ok(self
            .wal
            .lock()
            .map_err(|_| RuntimeError::Poisoned("write-ahead log"))?
            .durable_lsn()
            .0)
    }
}

struct RuntimePlanningProvider<'a, P> {
    runtime: &'a TransactionalRuntime,
    statistics: &'a P,
}

impl<P: StatisticsProvider> StatisticsProvider for RuntimePlanningProvider<'_, P> {
    fn table_statistics(&self, table_id: ObjectId, schema_version: u32) -> Option<TableStatistics> {
        self.statistics.table_statistics(table_id, schema_version)
    }

    fn index_for_column(
        &self,
        table_id: ObjectId,
        schema_version: u32,
        column_id: ColumnId,
    ) -> Option<IndexEvidence> {
        let catalog = self.runtime.lock_catalog().ok()?;
        let table =
            catalog.as_ref()?.tables.iter().find(|table| {
                table.object_id == table_id && table.schema_version == schema_version
            })?;
        if !table
            .columns
            .iter()
            .any(|column| column.column_id == column_id)
        {
            return None;
        }
        let descriptor = catalog.as_ref()?.indexes.iter().find(|index| {
            index.table_id == table_id && index.column_ids.as_slice() == [column_id]
        })?;
        if !self
            .runtime
            .lock_indexes()
            .ok()?
            .contains_key(&descriptor.object_id)
        {
            return None;
        }
        Some(IndexEvidence {
            index_id: descriptor.object_id,
            table_id,
            schema_version,
            column_id,
            unique: descriptor.unique,
        })
    }
}

impl StatisticsProvider for TransactionalRuntime {
    fn table_statistics(&self, table_id: ObjectId, schema_version: u32) -> Option<TableStatistics> {
        self.lock_statistics()
            .ok()?
            .get(&(table_id, schema_version))
            .cloned()
    }
}

fn logical_operator_modifies(operator: &coheryn_sql::LogicalOperator) -> bool {
    match operator {
        coheryn_sql::LogicalOperator::Insert { .. }
        | coheryn_sql::LogicalOperator::Update { .. }
        | coheryn_sql::LogicalOperator::Delete { .. } => true,
        coheryn_sql::LogicalOperator::Explain { analyze, plan } => {
            *analyze && logical_operator_modifies(&plan.root)
        }
        _ => false,
    }
}

fn empty_catalog() -> SystemCatalogSnapshot {
    SystemCatalogSnapshot {
        generation: 0,
        next_object_id: 1,
        next_column_id: 1,
        objects: Vec::new(),
        tables: Vec::new(),
        indexes: Vec::new(),
        statistics: Vec::new(),
        vector_segments: Vec::new(),
        hnsw_indexes: Vec::new(),
        full_text_indexes: Vec::new(),
        ai_objects: Vec::new(),
    }
}

fn allocate_catalog_object_id(
    catalog: &mut SystemCatalogSnapshot,
) -> Result<ObjectId, RuntimeError> {
    let object_id = ObjectId::new(catalog.next_object_id).ok_or(RuntimeError::IdentityExhausted)?;
    catalog.next_object_id = catalog
        .next_object_id
        .checked_add(1)
        .ok_or(RuntimeError::IdentityExhausted)?;
    Ok(object_id)
}

fn find_generated_value(
    catalog: Option<&SystemCatalogSnapshot>,
    object_id: ObjectId,
) -> Result<&GeneratedValueDescriptor, RuntimeError> {
    catalog
        .and_then(|catalog| {
            catalog.ai_objects.iter().find_map(|object| match object {
                AiCatalogObject::GeneratedValue(value) if value.object_id == object_id => {
                    Some(value)
                }
                _ => None,
            })
        })
        .ok_or_else(|| {
            RuntimeError::AiObjectNotFound(format!("generated-value:{}", object_id.get()))
        })
}

fn generated_dependency_hash(value: &GeneratedValueDescriptor) -> ContentHash {
    let mut bytes = Vec::with_capacity(128 + value.sources.len() * 64);
    bytes.extend_from_slice(&value.object_id.get().to_le_bytes());
    bytes.extend_from_slice(&value.output_table_id.get().to_le_bytes());
    bytes.extend_from_slice(&value.output_row_id.to_le_bytes());
    bytes.extend_from_slice(&value.output_column_id.get().to_le_bytes());
    bytes.extend_from_slice(&value.model_id.get().to_le_bytes());
    bytes.extend_from_slice(&value.prompt_id.map_or(0, ObjectId::get).to_le_bytes());
    bytes.extend_from_slice(&value.parameters_hash.bytes());
    for source in &value.sources {
        bytes.extend_from_slice(&source.table_id.get().to_le_bytes());
        bytes.extend_from_slice(&source.row_id.to_le_bytes());
        bytes.extend_from_slice(&source.column_id.get().to_le_bytes());
        bytes.extend_from_slice(&source.source_version.to_le_bytes());
        bytes.extend_from_slice(&source.source_hash.bytes());
    }
    ContentHash::sha256(&bytes)
}

fn valid_job_worker(worker_id: &str) -> bool {
    !worker_id.is_empty() && worker_id.len() <= 255 && !worker_id.chars().any(char::is_control)
}

fn clear_job_lease(job: &mut InferenceJob) {
    job.lease_owner = None;
    job.lease_expires_unix_micros = 0;
    job.next_attempt_unix_micros = 0;
}

fn update_job(
    queue: &RuntimeJobQueue,
    transaction: Transaction,
    job: &InferenceJob,
) -> Result<(), RuntimeError> {
    queue.heap.update(
        transaction,
        job.job_id,
        RowMetadata {
            schema_version: JOB_SCHEMA_VERSION,
            ..RowMetadata::default()
        },
        &encode_job(job)?,
    )?;
    Ok(())
}

fn finish_internal_transaction<T>(
    transactions: &TransactionManager,
    transaction: Transaction,
    result: Result<T, RuntimeError>,
) -> Result<T, RuntimeError> {
    match result {
        Ok(value) => {
            transactions.commit(transaction)?;
            Ok(value)
        }
        Err(error) => {
            transactions.abort(transaction)?;
            Err(error)
        }
    }
}

fn resolve_named_column(
    catalog: &SystemCatalogSnapshot,
    table_name: &str,
    column_name: &str,
) -> Result<(ObjectId, ColumnId), RuntimeError> {
    let table = catalog
        .tables
        .iter()
        .find(|table| table.name.eq_ignore_ascii_case(table_name))
        .ok_or_else(|| RuntimeError::TableNotFound(table_name.to_owned()))?;
    let column = table
        .columns
        .iter()
        .find(|column| column.name.eq_ignore_ascii_case(column_name))
        .ok_or_else(|| RuntimeError::ColumnNotFound(column_name.to_owned()))?;
    Ok((table.object_id, column.column_id))
}

fn resolve_model_id(
    catalog: &SystemCatalogSnapshot,
    name: &str,
    version: &str,
) -> Result<ObjectId, RuntimeError> {
    catalog
        .ai_objects
        .iter()
        .find_map(|object| match object {
            AiCatalogObject::Model(model)
                if model.name.eq_ignore_ascii_case(name) && model.version == version =>
            {
                Some(model.object_id)
            }
            _ => None,
        })
        .ok_or_else(|| RuntimeError::AiObjectNotFound(format!("{name}@{version}")))
}

fn resolve_prompt_id(
    catalog: &SystemCatalogSnapshot,
    name: &str,
    version: &str,
) -> Result<ObjectId, RuntimeError> {
    catalog
        .ai_objects
        .iter()
        .find_map(|object| match object {
            AiCatalogObject::Prompt(prompt)
                if prompt.name.eq_ignore_ascii_case(name) && prompt.version == version =>
            {
                Some(prompt.object_id)
            }
            _ => None,
        })
        .ok_or_else(|| RuntimeError::AiObjectNotFound(format!("{name}@{version}")))
}

fn invalid_generated_transition(
    value: &GeneratedValueDescriptor,
    requested: GeneratedValueState,
) -> RuntimeError {
    RuntimeError::InvalidGeneratedValueTransition {
        object_id: value.object_id,
        from: value.state,
        requested,
    }
}

fn invalidate_generated_values(
    snapshot: &mut SystemCatalogSnapshot,
    mut affected: impl FnMut(&GeneratedValueDescriptor) -> bool,
    reason: GeneratedValueState,
) -> usize {
    let mut changed = 0;
    let mut downstream = Vec::new();
    let mut scheduled = HashSet::new();
    for object in &mut snapshot.ai_objects {
        let AiCatalogObject::GeneratedValue(value) = object else {
            continue;
        };
        if !affected(value) || value.state == GeneratedValueState::Superseded {
            continue;
        }
        changed += usize::from(apply_generated_invalidation(value, reason));
        let output = (
            value.output_table_id,
            value.output_row_id,
            value.output_column_id,
        );
        if scheduled.insert(output) {
            downstream.push(output);
        }
    }
    while let Some(output) = downstream.pop() {
        for object in &mut snapshot.ai_objects {
            let AiCatalogObject::GeneratedValue(value) = object else {
                continue;
            };
            if value.state == GeneratedValueState::Superseded
                || !value
                    .sources
                    .iter()
                    .any(|source| (source.table_id, source.row_id, source.column_id) == output)
            {
                continue;
            }
            changed += usize::from(apply_generated_invalidation(
                value,
                GeneratedValueState::StaleSource,
            ));
            let dependent_output = (
                value.output_table_id,
                value.output_row_id,
                value.output_column_id,
            );
            if scheduled.insert(dependent_output) {
                downstream.push(dependent_output);
            }
        }
    }
    changed
}

fn apply_generated_invalidation(
    value: &mut GeneratedValueDescriptor,
    reason: GeneratedValueState,
) -> bool {
    let next = match value.state {
        GeneratedValueState::Current => reason,
        GeneratedValueState::StalePrompt
            if matches!(
                reason,
                GeneratedValueState::StaleModel | GeneratedValueState::StaleSource
            ) =>
        {
            reason
        }
        GeneratedValueState::StaleModel if reason == GeneratedValueState::StaleSource => reason,
        GeneratedValueState::Pending
        | GeneratedValueState::Running
        | GeneratedValueState::FailedRetryable
        | GeneratedValueState::Failed
        | GeneratedValueState::Quarantined => GeneratedValueState::Superseded,
        GeneratedValueState::StaleSource
        | GeneratedValueState::StaleModel
        | GeneratedValueState::StalePrompt
        | GeneratedValueState::Superseded => return false,
    };
    value.state = next;
    true
}

fn validate_hybrid_options(options: HybridSearchOptions) -> Result<(), RuntimeError> {
    if options.k == 0 {
        return Err(CandidateSetError::ZeroK.into());
    }
    if options.candidate_depth < options.k || options.candidate_depth > MAX_CANDIDATES {
        return Err(CandidateSetError::InvalidLimit.into());
    }
    if !options.text_weight.is_finite()
        || options.text_weight < 0.0
        || !options.vector_weight.is_finite()
        || options.vector_weight < 0.0
    {
        return Err(CandidateSetError::InvalidFusionWeight.into());
    }
    let total_weight = options.text_weight + options.vector_weight;
    if !total_weight.is_finite() || total_weight <= 0.0 {
        return Err(CandidateSetError::InvalidFusionWeight.into());
    }
    if !options.rank_constant.is_finite() || options.rank_constant <= 0.0 {
        return Err(CandidateSetError::InvalidRankConstant.into());
    }
    if options.vector_weight > 0.0
        && (options.ef_search < options.candidate_depth || options.ef_search > MAX_SEARCH_EF)
    {
        return Err(HnswError::InvalidSearchParameters.into());
    }
    Ok(())
}

fn hnsw_matches_source(
    graph: &HnswGraph,
    index: &HnswIndexDescriptor,
    segment: &VectorSegmentDescriptor,
    records: &[VectorRecord],
) -> bool {
    graph.index_id == index.object_id.get()
        && graph.segment_id == segment.object_id.get()
        && graph.source_root == segment.root
        && graph.source_root == index.source_root
        && graph.vector_type == segment.vector_type
        && graph.vector_type == index.vector_type
        && graph.parameters.m == index.m
        && graph.parameters.ef_construction == index.ef_construction
        && graph.build_generation == index.build_generation
        && graph.applied_commit_sequence == index.applied_commit_sequence
        && graph.nodes.len() == records.len()
        && graph
            .nodes
            .iter()
            .zip(records)
            .all(|(node, record)| node.reference == record.reference())
}

fn full_text_matches_source(
    segment: &FullTextSegment,
    index: &FullTextIndexDescriptor,
    table: &TableDescriptor,
) -> bool {
    segment.metadata.index_id == index.object_id.get()
        && segment.metadata.table_id == table.object_id.get()
        && segment.metadata.column_id == index.column_id.get()
        && segment.metadata.schema_version == table.schema_version
        && segment.metadata.schema_version == index.schema_version
        && segment.metadata.build_generation == index.build_generation
        && segment.metadata.applied_commit_sequence == index.applied_commit_sequence
        && segment.index.tokenizer_version() == index.tokenizer_version
}

fn vector_candidate_set(
    matches: &[coheryn_vector::ScoredVector],
    evidence: CandidateEvidence,
) -> Result<CandidateSet<VectorReference>, CandidateSetError> {
    CandidateSet::new(
        matches
            .iter()
            .map(|scored| {
                Ok(
                    Candidate::new(scored.reference, evidence).with_score(CandidateScore::new(
                        VECTOR_DISTANCE_CHANNEL,
                        scored.distance,
                    )?),
                )
            })
            .collect::<Result<Vec<_>, CandidateSetError>>()?,
    )
}

fn authorized_vector_candidate_set(
    matches: &[coheryn_vector::ScoredVector],
    producer: CandidateEvidence,
    authorized: &AuthorizedCandidateSet<VectorReference>,
) -> Result<CandidateSet<VectorReference>, CandidateSetError> {
    CandidateSet::new(
        matches
            .iter()
            .map(|scored| {
                let evidence = authorized
                    .entries()
                    .binary_search_by_key(&scored.reference, |entry| entry.identity)
                    .ok()
                    .and_then(|index| authorized.entries().get(index))
                    .map_or(producer, |entry| entry.evidence.union(producer));
                Ok(
                    Candidate::new(scored.reference, evidence).with_score(CandidateScore::new(
                        VECTOR_DISTANCE_CHANNEL,
                        scored.distance,
                    )?),
                )
            })
            .collect::<Result<Vec<_>, CandidateSetError>>()?,
    )
}

fn build_table_descriptor(
    snapshot: &mut SystemCatalogSnapshot,
    object_id: ObjectId,
    row_directory_root: PageId,
    name: String,
    definitions: Vec<ColumnDefinition>,
) -> Result<TableDescriptor, RuntimeError> {
    let mut columns = Vec::with_capacity(definitions.len());
    for (ordinal, definition) in definitions.into_iter().enumerate() {
        let column_id =
            ColumnId::new(snapshot.next_column_id).ok_or(RuntimeError::IdentityExhausted)?;
        snapshot.next_column_id = snapshot
            .next_column_id
            .checked_add(1)
            .ok_or(RuntimeError::IdentityExhausted)?;
        columns.push(ColumnDescriptor {
            column_id,
            ordinal: u32::try_from(ordinal).map_err(|_| RuntimeError::IdentityExhausted)?,
            name: definition.name,
            logical_type: definition.logical_type,
            nullable: definition.nullable,
        });
    }
    Ok(TableDescriptor {
        object_id,
        schema_version: 1,
        name,
        row_directory_root,
        columns,
    })
}

fn analyze_table(
    descriptor: &TableDescriptor,
    rows: &[(RowId, coheryn_heap::RowRecord)],
) -> Result<TableStatistics, RuntimeError> {
    let mut null_counts = vec![0_u64; descriptor.columns.len()];
    let mut distinct: Vec<HashSet<Vec<u8>>> = (0..descriptor.columns.len())
        .map(|_| HashSet::new())
        .collect();
    let mut total_bytes = 0_u64;
    for (_, row) in rows {
        if row.values.len() != descriptor.columns.len() {
            return Err(RuntimeError::IntegrityViolation(
                "row width does not match catalog schema",
            ));
        }
        for (ordinal, (column, value)) in descriptor.columns.iter().zip(&row.values).enumerate() {
            total_bytes = total_bytes
                .checked_add(stored_value_size(value)?)
                .ok_or(RuntimeError::IdentityExhausted)?;
            if matches!(value, StoredValue::Null) {
                null_counts[ordinal] = null_counts[ordinal]
                    .checked_add(1)
                    .ok_or(RuntimeError::IdentityExhausted)?;
            } else {
                let scalar = scalar_value(value.clone()).map_err(RuntimeError::Execution)?;
                distinct[ordinal].insert(encode_key(column.logical_type, &scalar)?.bytes);
            }
        }
    }
    let row_count = u64::try_from(rows.len()).map_err(|_| RuntimeError::IdentityExhausted)?;
    let average_row_bytes = if row_count == 0 {
        None
    } else {
        Some(total_bytes.div_ceil(row_count).max(1))
    };
    let statistics = TableStatistics {
        table_id: descriptor.object_id,
        schema_version: descriptor.schema_version,
        row_count: CardinalityEstimate::Known(row_count),
        average_row_bytes,
        columns: descriptor
            .columns
            .iter()
            .enumerate()
            .map(|(ordinal, column)| {
                Ok(ColumnStatistics {
                    column_id: column.column_id,
                    null_count: CardinalityEstimate::Known(null_counts[ordinal]),
                    distinct_count: CardinalityEstimate::Known(
                        u64::try_from(distinct[ordinal].len())
                            .map_err(|_| RuntimeError::IdentityExhausted)?,
                    ),
                })
            })
            .collect::<Result<Vec<_>, RuntimeError>>()?,
    };
    statistics.validate()?;
    Ok(statistics)
}

fn catalog_statistics(table: &TableStatistics) -> TableStatisticsDescriptor {
    TableStatisticsDescriptor {
        table_id: table.table_id,
        schema_version: table.schema_version,
        row_count: table.row_count.known().unwrap_or(0),
        average_row_bytes: table.average_row_bytes,
        columns: table
            .columns
            .iter()
            .map(|column| ColumnStatisticsDescriptor {
                column_id: column.column_id,
                null_count: column.null_count.known().unwrap_or(0),
                distinct_count: column.distinct_count.known().unwrap_or(0),
            })
            .collect(),
    }
}

fn planner_statistics(table: &TableStatisticsDescriptor) -> TableStatistics {
    TableStatistics {
        table_id: table.table_id,
        schema_version: table.schema_version,
        row_count: CardinalityEstimate::Known(table.row_count),
        average_row_bytes: table.average_row_bytes,
        columns: table
            .columns
            .iter()
            .map(|column| ColumnStatistics {
                column_id: column.column_id,
                null_count: CardinalityEstimate::Known(column.null_count),
                distinct_count: CardinalityEstimate::Known(column.distinct_count),
            })
            .collect(),
    }
}

fn stored_value_size(value: &StoredValue) -> Result<u64, RuntimeError> {
    let size = match value {
        StoredValue::Null => 1,
        StoredValue::Boolean(_) => 2,
        StoredValue::Int64(_) | StoredValue::UInt64(_) | StoredValue::Float64(_) => 9,
        StoredValue::Text(value) => 5_usize
            .checked_add(value.len())
            .ok_or(RuntimeError::IdentityExhausted)?,
        StoredValue::Blob(value) => 5_usize
            .checked_add(value.len())
            .ok_or(RuntimeError::IdentityExhausted)?,
        StoredValue::Overflow(_) => 17,
        StoredValue::Vector(_) => 25,
    };
    u64::try_from(size).map_err(|_| RuntimeError::IdentityExhausted)
}

fn wal_path(database_path: &Path) -> PathBuf {
    let mut value: OsString = database_path.as_os_str().to_os_string();
    value.push("-wal");
    PathBuf::from(value)
}

/// Transactional runtime initialization, recovery, or maintenance failure.
#[derive(Debug)]
pub enum RuntimeError {
    /// Database storage failure.
    Storage(StorageError),
    /// WAL failure.
    Wal(WalError),
    /// Recovery execution failure.
    Recovery(RecoveryExecutionError),
    /// Buffer initialization or access failure.
    Buffer(BufferError),
    /// Transaction restoration failure.
    Transaction(coheryn_mvcc::TransactionError),
    /// Ownership catalog failure.
    Catalog(CatalogError),
    /// Coordinated maintenance failure.
    Maintenance(MaintenanceError),
    /// Transactional table initialization or recovery failure.
    Table(TransactionalHeapError),
    /// Persistent secondary-index failure.
    Index(BTreeError),
    /// Secondary-index key encoding failure.
    IndexCodec(IndexCodecError),
    /// Backup bundle creation or restore failure.
    Backup(BackupError),
    /// Authoritative vector record or segment failure.
    Vector(VectorSegmentError),
    /// Authoritative exact vector scan failure.
    VectorScan(VectorScanError),
    /// HNSW graph construction or persistence failure.
    Hnsw(HnswError),
    /// Full-text tokenization, indexing, or BM25 failure.
    FullText(FullTextError),
    /// Full-text immutable-segment persistence failure.
    FullTextPersistence(FullTextPersistenceError),
    /// Candidate construction, composition, or authorization failure.
    Candidate(CandidateSetError),
    /// Governed inference negotiation or execution failure.
    Inference(InferenceError),
    /// Requested table name is absent from the current catalog.
    TableNotFound(String),
    /// Requested column is absent from its table.
    ColumnNotFound(String),
    /// Requested index name is absent from the current catalog.
    IndexNotFound(String),
    /// Referenced vector segment identity is absent from the current catalog.
    VectorNotFound(u64),
    /// Referenced vector generation is absent from its authoritative segment.
    VectorGenerationNotFound(VectorReference),
    /// Referenced vector segment has no HNSW index to remove.
    HnswIndexNotFound(u64),
    /// Requested table/column has no full-text index to remove.
    FullTextIndexNotFound(String),
    /// Requested provider, model version, or prompt version is absent.
    AiObjectNotFound(String),
    /// A provider cannot be removed while model versions reference it.
    AiObjectInUse(String),
    /// Durable provider exists but has no process-local adapter attached.
    ModelProviderNotAttached(String),
    /// Generated-value lifecycle transition is not legal from the current state.
    InvalidGeneratedValueTransition {
        /// Generated-value identity.
        object_id: ObjectId,
        /// Durable state observed by the mutation.
        from: GeneratedValueState,
        /// Requested destination state.
        requested: GeneratedValueState,
    },
    /// Completed output evidence is missing a timestamp or final validation outcome.
    InvalidGeneratedValueMaterialization,
    /// Durable inference job queue has not been initialized.
    InferenceJobQueueNotInitialized,
    /// Durable inference job queue already exists.
    InferenceJobQueueAlreadyInitialized,
    /// The idempotency key already names a visible obligation.
    InferenceJobAlreadyExists,
    /// Requested job row is absent.
    InferenceJobNotFound(RowId),
    /// Worker, epoch, or expiration does not authorize the mutation.
    InferenceJobLeaseRejected,
    /// Job timing, retry, worker, or attempt bounds are invalid.
    InvalidInferenceJobTiming,
    /// Requested job lifecycle transition is illegal.
    InvalidInferenceJobTransition,
    /// Durable job row codec or invariant failure.
    InferenceJob(InferenceJobError),
    /// Full-text indexing requires a text column.
    FullTextRequiresTextColumn(String),
    /// Full-text query field and selected source column disagree.
    FullTextSourceMismatch,
    /// Authorized candidates disagree with the selected table/vector source.
    CandidateSourceMismatch,
    /// Replacement was based on an obsolete vector generation.
    StaleVectorGeneration {
        /// Caller-provided generation.
        requested: VectorReference,
        /// Latest generation currently published for the logical vector.
        latest: VectorReference,
    },
    /// Index names are unique under unquoted-name semantics.
    IndexAlreadyExists(String),
    /// Existing rows violate a requested unique index.
    UniqueIndexBuild(String),
    /// An index entry did not resolve to the expected heap key.
    IndexHeapMismatch(String),
    /// A table cannot be dropped while shared handles remain live.
    TableInUse(String),
    /// Indexed tables must be mutated through the governed transactional runtime.
    TableRequiresGovernedAccess(String),
    /// Relational DDL requires explicit migration of an M2 ownership catalog.
    LegacyCatalogRequiresMigration,
    /// Caller-supplied ownership maintenance cannot replace a system catalog.
    UseCatalogMaintenance,
    /// Persistent object, column, or catalog generation identity is exhausted.
    IdentityExhausted,
    /// SQL lexing, parsing, binding, or planning failure.
    Sql(Diagnostic),
    /// Physical planning or statistics validation failure.
    Planning(PlanningError),
    /// Collected optimizer statistics violated their consistency bounds.
    Statistics(StatisticsError),
    /// A prepared plan references a table schema that has since changed.
    StalePlan,
    /// Direct physical execution failure.
    Execution(ExecutionError),
    /// An administration operation was configured with a zero work budget.
    InvalidAdministrationBudget,
    /// A deep runtime invariant was violated.
    IntegrityViolation(&'static str),
    /// A synchronization primitive was poisoned.
    Poisoned(&'static str),
}

impl fmt::Display for RuntimeError {
    #[allow(clippy::too_many_lines)] // Exhaustive public error rendering stays in one match.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Storage(source) => source.fmt(formatter),
            Self::Wal(source) => source.fmt(formatter),
            Self::Recovery(source) => source.fmt(formatter),
            Self::Buffer(source) => source.fmt(formatter),
            Self::Transaction(source) => source.fmt(formatter),
            Self::Catalog(source) => source.fmt(formatter),
            Self::Maintenance(source) => source.fmt(formatter),
            Self::Table(source) => source.fmt(formatter),
            Self::Index(source) => source.fmt(formatter),
            Self::IndexCodec(source) => source.fmt(formatter),
            Self::Backup(source) => source.fmt(formatter),
            Self::Vector(source) => source.fmt(formatter),
            Self::VectorScan(source) => source.fmt(formatter),
            Self::Hnsw(source) => source.fmt(formatter),
            Self::FullText(source) => source.fmt(formatter),
            Self::FullTextPersistence(source) => source.fmt(formatter),
            Self::Candidate(source) => source.fmt(formatter),
            Self::Inference(source) => source.fmt(formatter),
            Self::TableNotFound(name) => write!(formatter, "table '{name}' does not exist"),
            Self::ColumnNotFound(name) => write!(formatter, "column '{name}' does not exist"),
            Self::IndexNotFound(name) => write!(formatter, "index '{name}' does not exist"),
            Self::VectorNotFound(segment) => {
                write!(formatter, "vector segment {segment} does not exist")
            }
            Self::VectorGenerationNotFound(reference) => write!(
                formatter,
                "vector {} generation {} is absent from segment {}",
                reference.vector_id().get(),
                reference.generation(),
                reference.segment_id()
            ),
            Self::HnswIndexNotFound(segment) => {
                write!(formatter, "vector segment {segment} has no HNSW index")
            }
            Self::FullTextIndexNotFound(column) => {
                write!(formatter, "column '{column}' has no full-text index")
            }
            Self::AiObjectNotFound(name) => write!(formatter, "AI object '{name}' does not exist"),
            Self::AiObjectInUse(name) => {
                write!(formatter, "AI object '{name}' is still referenced")
            }
            Self::ModelProviderNotAttached(name) => {
                write!(formatter, "model provider '{name}' has no attached adapter")
            }
            Self::InvalidGeneratedValueTransition {
                object_id,
                from,
                requested,
            } => write!(
                formatter,
                "generated value {} cannot transition from {from:?} to {requested:?}",
                object_id.get()
            ),
            Self::InvalidGeneratedValueMaterialization => formatter.write_str(
                "generated-value completion requires a timestamp and final validation outcome",
            ),
            Self::InferenceJobQueueNotInitialized => {
                formatter.write_str("inference job queue is not initialized")
            }
            Self::InferenceJobQueueAlreadyInitialized => {
                formatter.write_str("inference job queue is already initialized")
            }
            Self::InferenceJobAlreadyExists => {
                formatter.write_str("inference job idempotency key already exists")
            }
            Self::InferenceJobNotFound(job_id) => {
                write!(formatter, "inference job {} does not exist", job_id.get())
            }
            Self::InferenceJobLeaseRejected => {
                formatter.write_str("inference job lease is stale or expired")
            }
            Self::InvalidInferenceJobTiming => {
                formatter.write_str("inference job timing or attempt bounds are invalid")
            }
            Self::InvalidInferenceJobTransition => {
                formatter.write_str("invalid inference job lifecycle transition")
            }
            Self::InferenceJob(source) => source.fmt(formatter),
            Self::FullTextRequiresTextColumn(column) => {
                write!(formatter, "column '{column}' is not text-indexable")
            }
            Self::FullTextSourceMismatch => {
                write!(
                    formatter,
                    "full-text query field disagrees with its source column"
                )
            }
            Self::CandidateSourceMismatch => {
                write!(
                    formatter,
                    "authorized candidates disagree with their retrieval source"
                )
            }
            Self::StaleVectorGeneration { requested, latest } => write!(
                formatter,
                "vector {} replacement generation {} is stale; latest is {}",
                requested.vector_id().get(),
                requested.generation(),
                latest.generation()
            ),
            Self::IndexAlreadyExists(name) => write!(formatter, "index '{name}' already exists"),
            Self::UniqueIndexBuild(name) => {
                write!(
                    formatter,
                    "unique index '{name}' found duplicate existing keys"
                )
            }
            Self::IndexHeapMismatch(name) => {
                write!(formatter, "index '{name}' disagrees with its heap row")
            }
            Self::TableInUse(name) => write!(formatter, "table '{name}' is still in use"),
            Self::TableRequiresGovernedAccess(name) => write!(
                formatter,
                "indexed table '{name}' requires governed transactional SQL access"
            ),
            Self::LegacyCatalogRequiresMigration => {
                write!(
                    formatter,
                    "legacy ownership catalog requires migration before DDL"
                )
            }
            Self::UseCatalogMaintenance => {
                write!(formatter, "system catalogs require maintain_catalog")
            }
            Self::IdentityExhausted => write!(formatter, "catalog identity space exhausted"),
            Self::Sql(source) => source.fmt(formatter),
            Self::Planning(source) => source.fmt(formatter),
            Self::Statistics(source) => source.fmt(formatter),
            Self::StalePlan => write!(formatter, "prepared plan is no longer schema-compatible"),
            Self::Execution(source) => source.fmt(formatter),
            Self::InvalidAdministrationBudget => {
                write!(formatter, "administration work budgets must be non-zero")
            }
            Self::IntegrityViolation(reason) => {
                write!(formatter, "deep integrity check failed: {reason}")
            }
            Self::Poisoned(component) => write!(formatter, "{component} is poisoned"),
        }
    }
}

impl Error for RuntimeError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Storage(source) => Some(source),
            Self::Wal(source) => Some(source),
            Self::Recovery(source) => Some(source),
            Self::Buffer(source) => Some(source),
            Self::Transaction(source) => Some(source),
            Self::Catalog(source) => Some(source),
            Self::Maintenance(source) => Some(source),
            Self::Table(source) => Some(source),
            Self::Index(source) => Some(source),
            Self::IndexCodec(source) => Some(source),
            Self::Backup(source) => Some(source),
            Self::Vector(source) => Some(source),
            Self::VectorScan(source) => Some(source),
            Self::Hnsw(source) => Some(source),
            Self::FullText(source) => Some(source),
            Self::FullTextPersistence(source) => Some(source),
            Self::Candidate(source) => Some(source),
            Self::Inference(source) => Some(source),
            Self::InferenceJob(source) => Some(source),
            Self::Sql(source) => Some(source),
            Self::Planning(source) => Some(source),
            Self::Statistics(source) => Some(source),
            Self::Execution(source) => Some(source),
            Self::TableNotFound(_)
            | Self::ColumnNotFound(_)
            | Self::IndexNotFound(_)
            | Self::VectorNotFound(_)
            | Self::VectorGenerationNotFound(_)
            | Self::HnswIndexNotFound(_)
            | Self::FullTextIndexNotFound(_)
            | Self::AiObjectNotFound(_)
            | Self::AiObjectInUse(_)
            | Self::ModelProviderNotAttached(_)
            | Self::InvalidGeneratedValueTransition { .. }
            | Self::InvalidGeneratedValueMaterialization
            | Self::InferenceJobQueueNotInitialized
            | Self::InferenceJobQueueAlreadyInitialized
            | Self::InferenceJobAlreadyExists
            | Self::InferenceJobNotFound(_)
            | Self::InferenceJobLeaseRejected
            | Self::InvalidInferenceJobTiming
            | Self::InvalidInferenceJobTransition
            | Self::FullTextRequiresTextColumn(_)
            | Self::FullTextSourceMismatch
            | Self::CandidateSourceMismatch
            | Self::StaleVectorGeneration { .. }
            | Self::IndexAlreadyExists(_)
            | Self::UniqueIndexBuild(_)
            | Self::IndexHeapMismatch(_)
            | Self::TableInUse(_)
            | Self::TableRequiresGovernedAccess(_)
            | Self::LegacyCatalogRequiresMigration
            | Self::UseCatalogMaintenance
            | Self::IdentityExhausted
            | Self::StalePlan
            | Self::InvalidAdministrationBudget
            | Self::IntegrityViolation(_)
            | Self::Poisoned(_) => None,
        }
    }
}
impl From<InferenceError> for RuntimeError {
    fn from(value: InferenceError) -> Self {
        Self::Inference(value)
    }
}
impl From<InferenceJobError> for RuntimeError {
    fn from(value: InferenceJobError) -> Self {
        Self::InferenceJob(value)
    }
}
impl From<StorageError> for RuntimeError {
    fn from(value: StorageError) -> Self {
        Self::Storage(value)
    }
}
impl From<WalError> for RuntimeError {
    fn from(value: WalError) -> Self {
        Self::Wal(value)
    }
}
impl From<RecoveryExecutionError> for RuntimeError {
    fn from(value: RecoveryExecutionError) -> Self {
        Self::Recovery(value)
    }
}
impl From<BufferError> for RuntimeError {
    fn from(value: BufferError) -> Self {
        Self::Buffer(value)
    }
}
impl From<coheryn_mvcc::TransactionError> for RuntimeError {
    fn from(value: coheryn_mvcc::TransactionError) -> Self {
        Self::Transaction(value)
    }
}
impl From<CatalogError> for RuntimeError {
    fn from(value: CatalogError) -> Self {
        Self::Catalog(value)
    }
}
impl From<MaintenanceError> for RuntimeError {
    fn from(value: MaintenanceError) -> Self {
        Self::Maintenance(value)
    }
}
impl From<TransactionalHeapError> for RuntimeError {
    fn from(value: TransactionalHeapError) -> Self {
        Self::Table(value)
    }
}
impl From<BTreeError> for RuntimeError {
    fn from(value: BTreeError) -> Self {
        Self::Index(value)
    }
}
impl From<IndexCodecError> for RuntimeError {
    fn from(value: IndexCodecError) -> Self {
        Self::IndexCodec(value)
    }
}
impl From<BackupError> for RuntimeError {
    fn from(value: BackupError) -> Self {
        Self::Backup(value)
    }
}
impl From<VectorSegmentError> for RuntimeError {
    fn from(value: VectorSegmentError) -> Self {
        Self::Vector(value)
    }
}
impl From<VectorScanError> for RuntimeError {
    fn from(value: VectorScanError) -> Self {
        Self::VectorScan(value)
    }
}
impl From<HnswError> for RuntimeError {
    fn from(value: HnswError) -> Self {
        Self::Hnsw(value)
    }
}
impl From<FullTextError> for RuntimeError {
    fn from(value: FullTextError) -> Self {
        Self::FullText(value)
    }
}
impl From<FullTextPersistenceError> for RuntimeError {
    fn from(value: FullTextPersistenceError) -> Self {
        Self::FullTextPersistence(value)
    }
}
impl From<CandidateSetError> for RuntimeError {
    fn from(value: CandidateSetError) -> Self {
        Self::Candidate(value)
    }
}
impl From<Diagnostic> for RuntimeError {
    fn from(value: Diagnostic) -> Self {
        Self::Sql(value)
    }
}
impl From<PlanningError> for RuntimeError {
    fn from(value: PlanningError) -> Self {
        Self::Planning(value)
    }
}
impl From<StatisticsError> for RuntimeError {
    fn from(value: StatisticsError) -> Self {
        Self::Statistics(value)
    }
}

struct RuntimeDirectContext<'a> {
    runtime: &'a TransactionalRuntime,
    snapshot: Snapshot,
    transaction: Option<Transaction>,
}

impl DirectContext for RuntimeDirectContext<'_> {
    fn scan(&self, table_id: ObjectId) -> Result<Vec<DirectRow>, ExecutionError> {
        let (table, _) = self.table(table_id)?;
        direct_rows(table.scan(self.snapshot).map_err(execution_context)?)
    }

    fn scan_after(
        &self,
        table_id: ObjectId,
        after_row_id: Option<u64>,
        limit: usize,
    ) -> Result<Vec<DirectRow>, ExecutionError> {
        let (table, _) = self.table(table_id)?;
        let after = after_row_id
            .map(|row_id| RowId::new(row_id).ok_or(ExecutionError::MissingRowIdentity))
            .transpose()?;
        direct_rows(
            table
                .scan_after(self.snapshot, after, limit)
                .map_err(execution_context)?,
        )
    }

    fn lookup_index(
        &self,
        index_id: ObjectId,
        table_id: ObjectId,
        value: &ScalarValue,
    ) -> Result<Vec<DirectRow>, ExecutionError> {
        let matches_table = self
            .runtime
            .lock_catalog()
            .map_err(execution_context)?
            .as_ref()
            .and_then(|catalog| {
                catalog
                    .indexes
                    .iter()
                    .find(|index| index.object_id == index_id)
            })
            .is_some_and(|index| index.table_id == table_id);
        if !matches_table {
            return Err(ExecutionError::Context(format!(
                "index object {index_id:?} does not belong to table {table_id:?}"
            )));
        }
        self.runtime
            .lookup_index_object(index_id, self.snapshot, value)
            .map_err(execution_context)
    }

    fn hybrid_search(
        &self,
        request: &BoundHybridSearch,
        authorized: &AuthorizedCandidateSet<RowId>,
    ) -> Result<Vec<DirectRow>, ExecutionError> {
        let catalog = self
            .runtime
            .lock_catalog()
            .map_err(execution_context)?
            .clone()
            .unwrap_or_else(empty_catalog);
        let table_descriptor = catalog
            .tables
            .iter()
            .find(|table| table.object_id == request.table_id)
            .cloned()
            .ok_or_else(|| ExecutionError::Context("hybrid source table is absent".into()))?;
        let text_column = table_descriptor
            .columns
            .iter()
            .find(|column| column.column_id == request.text_column_id)
            .ok_or_else(|| ExecutionError::Context("hybrid text column is absent".into()))?;
        let vector_column = table_descriptor
            .columns
            .iter()
            .find(|column| column.column_id == request.vector_column_id)
            .ok_or_else(|| ExecutionError::Context("hybrid vector column is absent".into()))?;
        if text_column.logical_type != LogicalType::Text
            || vector_column.logical_type != LogicalType::Vector(request.vector_type)
        {
            return Err(ExecutionError::Context(
                "hybrid source types changed after binding".into(),
            ));
        }
        let query = FullTextQuery {
            field_id: FieldId::new(text_column.column_id.get())
                .ok_or_else(|| ExecutionError::Context("invalid hybrid field identity".into()))?,
            text: request.text_query.clone(),
            mode: SearchMode::Token,
            k: request.candidate_depth,
            bm25: Bm25Parameters::default(),
        };
        let report = self
            .runtime
            .search_hybrid(
                &table_descriptor.name,
                &text_column.name,
                &vector_column.name,
                self.snapshot,
                &query,
                request.vector_type,
                &request.vector_query,
                authorized,
                HybridSearchOptions {
                    k: request.k,
                    candidate_depth: request.candidate_depth,
                    ef_search: request.ef_search,
                    text_weight: request.text_weight,
                    vector_weight: request.vector_weight,
                    rank_constant: request.rank_constant,
                },
            )
            .map_err(execution_context)?;
        let table = self
            .runtime
            .lock_tables()
            .map_err(execution_context)?
            .get(&request.table_id)
            .cloned()
            .ok_or_else(|| ExecutionError::Context("hybrid source table is not open".into()))?;
        report
            .fusion
            .top_k
            .into_iter()
            .map(|candidate| {
                let row = table
                    .get(self.snapshot, candidate.identity)
                    .map_err(execution_context)?;
                Ok(DirectRow {
                    row_id: candidate.identity.get(),
                    values: scalar_values(&row.values)?,
                })
            })
            .collect()
    }

    fn insert(
        &self,
        table_id: ObjectId,
        columns: &[BoundTargetColumn],
        values: &[ScalarValue],
    ) -> Result<DirectRow, ExecutionError> {
        let transaction = self.transaction.ok_or(ExecutionError::MissingTransaction)?;
        if columns.len() != values.len() {
            return Err(ExecutionError::Context(
                "insert column/value count changed after binding".into(),
            ));
        }
        let (table, descriptor) = self.table(table_id)?;
        let mut stored = vec![StoredValue::Null; descriptor.columns.len()];
        for (target, value) in columns.iter().zip(values) {
            let ordinal = usize::try_from(target.ordinal)
                .map_err(|_| ExecutionError::MissingColumn(target.ordinal))?;
            let slot = stored
                .get_mut(ordinal)
                .ok_or(ExecutionError::MissingColumn(target.ordinal))?;
            *slot = stored_value(value, target.logical_type, target.nullable)?;
        }
        for (column, value) in descriptor.columns.iter().zip(&stored) {
            if !column.nullable && matches!(value, StoredValue::Null) {
                return Err(ExecutionError::Context(format!(
                    "column '{}' does not accept NULL",
                    column.name
                )));
            }
        }
        let scalar_values = scalar_values(&stored)?;
        let indexes = self.indexes(table_id)?;
        Self::check_unique(&indexes, transaction, &scalar_values, None)?;
        let row_id = table
            .insert(
                transaction,
                RowMetadata {
                    schema_version: descriptor.schema_version,
                    ..RowMetadata::default()
                },
                &stored,
            )
            .map_err(execution_context)?;
        for (index, column, tree) in &indexes {
            let key = encode_key(column.logical_type, &scalar_values[column.ordinal as usize])
                .map_err(execution_context)?;
            tree.insert(transaction, &key.bytes, &encode_row_id(row_id))
                .map_err(execution_context)?;
            debug_assert_eq!(index.table_id, table_id);
        }
        Ok(DirectRow {
            row_id: row_id.get(),
            values: scalar_values,
        })
    }

    fn update(
        &self,
        table_id: ObjectId,
        row_id: u64,
        values: &[ScalarValue],
    ) -> Result<(), ExecutionError> {
        let transaction = self.transaction.ok_or(ExecutionError::MissingTransaction)?;
        let row_id = RowId::new(row_id).ok_or(ExecutionError::MissingRowIdentity)?;
        let (table, descriptor) = self.table(table_id)?;
        if descriptor.columns.len() != values.len() {
            return Err(ExecutionError::Context(
                "updated row width changed after binding".into(),
            ));
        }
        let stored = descriptor
            .columns
            .iter()
            .zip(values)
            .map(|(column, value)| stored_value(value, column.logical_type, column.nullable))
            .collect::<Result<Vec<_>, _>>()?;
        let previous = table
            .get(transaction.snapshot, row_id)
            .map_err(execution_context)?;
        let previous_values = scalar_values(&previous.values)?;
        let scalar_values = scalar_values(&stored)?;
        let indexes = self.indexes(table_id)?;
        Self::check_unique(&indexes, transaction, &scalar_values, Some(row_id))?;
        table
            .update(
                transaction,
                row_id,
                RowMetadata {
                    schema_version: descriptor.schema_version,
                    ..RowMetadata::default()
                },
                &stored,
            )
            .map_err(execution_context)?;
        for (_, column, tree) in indexes {
            let ordinal = column.ordinal as usize;
            let old_key = encode_key(column.logical_type, &previous_values[ordinal])
                .map_err(execution_context)?;
            let new_key = encode_key(column.logical_type, &scalar_values[ordinal])
                .map_err(execution_context)?;
            if old_key.bytes != new_key.bytes {
                let row_reference = encode_row_id(row_id);
                tree.delete(transaction, &old_key.bytes, &row_reference)
                    .map_err(execution_context)?;
                tree.insert(transaction, &new_key.bytes, &row_reference)
                    .map_err(execution_context)?;
            }
        }
        Ok(())
    }

    fn delete(&self, table_id: ObjectId, row_id: u64) -> Result<(), ExecutionError> {
        let transaction = self.transaction.ok_or(ExecutionError::MissingTransaction)?;
        let row_id = RowId::new(row_id).ok_or(ExecutionError::MissingRowIdentity)?;
        let (table, _) = self.table(table_id)?;
        let previous = table
            .get(transaction.snapshot, row_id)
            .map_err(execution_context)?;
        let previous_values = scalar_values(&previous.values)?;
        let indexes = self.indexes(table_id)?;
        table
            .delete(transaction, row_id)
            .map_err(execution_context)?;
        for (_, column, tree) in indexes {
            let key = encode_key(
                column.logical_type,
                &previous_values[column.ordinal as usize],
            )
            .map_err(execution_context)?;
            tree.delete(transaction, &key.bytes, &encode_row_id(row_id))
                .map_err(execution_context)?;
        }
        Ok(())
    }

    fn create_table(
        &self,
        name: &str,
        columns: &[BoundColumnDefinition],
    ) -> Result<(), ExecutionError> {
        self.runtime
            .create_table(
                name,
                columns
                    .iter()
                    .map(|column| ColumnDefinition {
                        name: column.name.clone(),
                        logical_type: column.logical_type,
                        nullable: column.nullable,
                    })
                    .collect(),
            )
            .map(|_| ())
            .map_err(execution_context)
    }

    fn create_index(&self, definition: DirectIndexDefinition<'_>) -> Result<(), ExecutionError> {
        let DirectIndexDefinition {
            name,
            table_id,
            table_name,
            column_id,
            column_name,
            unique,
            if_not_exists,
        } = definition;
        let identity_matches = self
            .runtime
            .lock_catalog()
            .map_err(execution_context)?
            .as_ref()
            .and_then(|catalog| {
                catalog
                    .tables
                    .iter()
                    .find(|table| table.object_id == table_id)
            })
            .is_some_and(|table| {
                table.name.eq_ignore_ascii_case(table_name)
                    && table.columns.iter().any(|column| {
                        column.column_id == column_id
                            && column.name.eq_ignore_ascii_case(column_name)
                    })
            });
        if !identity_matches {
            return Err(ExecutionError::Context(
                "CREATE INDEX target changed after binding".into(),
            ));
        }
        match self
            .runtime
            .create_index(name, table_name, column_name, unique)
        {
            Ok(_) => Ok(()),
            Err(RuntimeError::IndexAlreadyExists(_)) if if_not_exists => Ok(()),
            Err(error) => Err(execution_context(error)),
        }
    }

    fn drop_table(&self, name: &str) -> Result<(), ExecutionError> {
        self.runtime.drop_table(name).map_err(execution_context)
    }

    fn drop_index(
        &self,
        index_id: ObjectId,
        name: &str,
        if_exists: bool,
    ) -> Result<(), ExecutionError> {
        let identity_matches = self
            .runtime
            .lock_catalog()
            .map_err(execution_context)?
            .as_ref()
            .is_some_and(|catalog| {
                catalog.indexes.iter().any(|index| {
                    index.object_id == index_id && index.name.eq_ignore_ascii_case(name)
                })
            });
        if !identity_matches {
            if if_exists {
                return Ok(());
            }
            return Err(ExecutionError::Context(
                "DROP INDEX target changed after binding".into(),
            ));
        }
        match self.runtime.drop_index(name) {
            Ok(()) => Ok(()),
            Err(RuntimeError::IndexNotFound(_)) if if_exists => Ok(()),
            Err(error) => Err(execution_context(error)),
        }
    }

    fn administer(&self, command: &AdministrationCommand) -> Result<(), ExecutionError> {
        if self.transaction.is_some() {
            return Err(ExecutionError::AdministrationInTransaction);
        }
        match command {
            AdministrationCommand::Checkpoint => self
                .runtime
                .checkpoint()
                .map(|_| ())
                .map_err(execution_context),
            AdministrationCommand::Vacuum => self
                .runtime
                .vacuum(VacuumOptions::default())
                .map(|_| ())
                .map_err(execution_context),
            AdministrationCommand::Analyze => self
                .runtime
                .analyze()
                .map(|_| ())
                .map_err(execution_context),
            AdministrationCommand::Reindex { index_id, name } => {
                let identity_matches = self
                    .runtime
                    .lock_catalog()
                    .map_err(execution_context)?
                    .as_ref()
                    .is_some_and(|catalog| {
                        catalog.indexes.iter().any(|index| {
                            index.object_id == *index_id && index.name.eq_ignore_ascii_case(name)
                        })
                    });
                if !identity_matches {
                    return Err(ExecutionError::Context(
                        "REINDEX target changed after binding".into(),
                    ));
                }
                self.runtime
                    .reindex(name)
                    .map(|_| ())
                    .map_err(execution_context)
            }
            AdministrationCommand::IntegrityCheck => self
                .runtime
                .deep_integrity_check()
                .map(|_| ())
                .map_err(execution_context),
        }
    }
}

impl RuntimeDirectContext<'_> {
    fn table(&self, table_id: ObjectId) -> Result<(RuntimeTable, TableDescriptor), ExecutionError> {
        let descriptor = self
            .runtime
            .lock_catalog()
            .map_err(execution_context)?
            .as_ref()
            .and_then(|catalog| {
                catalog
                    .tables
                    .iter()
                    .find(|table| table.object_id == table_id)
            })
            .cloned()
            .ok_or_else(|| {
                ExecutionError::Context(format!("table object {table_id:?} is absent"))
            })?;
        let table = self
            .runtime
            .lock_tables()
            .map_err(execution_context)?
            .get(&table_id)
            .cloned()
            .ok_or_else(|| {
                ExecutionError::Context(format!("table object {table_id:?} is absent"))
            })?;
        Ok((table, descriptor))
    }

    fn indexes(
        &self,
        table_id: ObjectId,
    ) -> Result<Vec<(IndexDescriptor, ColumnDescriptor, RuntimeIndex)>, ExecutionError> {
        let descriptors = self
            .runtime
            .lock_catalog()
            .map_err(execution_context)?
            .as_ref()
            .map(|catalog| {
                catalog
                    .indexes
                    .iter()
                    .filter(|index| index.table_id == table_id)
                    .cloned()
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        let (_, table) = self.table(table_id)?;
        let registry = self.runtime.lock_indexes().map_err(execution_context)?;
        descriptors
            .into_iter()
            .map(|index| {
                let column_id = *index.column_ids.first().ok_or_else(|| {
                    ExecutionError::Context("secondary index has no key column".into())
                })?;
                let column = table
                    .columns
                    .iter()
                    .find(|column| column.column_id == column_id)
                    .cloned()
                    .ok_or_else(|| {
                        ExecutionError::Context("secondary index column is absent".into())
                    })?;
                let tree = registry.get(&index.object_id).cloned().ok_or_else(|| {
                    ExecutionError::Context(format!("index '{}' is not open", index.name))
                })?;
                Ok((index, column, tree))
            })
            .collect()
    }

    fn check_unique(
        indexes: &[(IndexDescriptor, ColumnDescriptor, RuntimeIndex)],
        transaction: Transaction,
        values: &[ScalarValue],
        excluding: Option<RowId>,
    ) -> Result<(), ExecutionError> {
        for (index, column, tree) in indexes.iter().filter(|(index, _, _)| index.unique) {
            let key = encode_key(column.logical_type, &values[column.ordinal as usize])
                .map_err(execution_context)?;
            if !key.equality_matchable {
                continue;
            }
            for encoded in tree
                .get(transaction.snapshot, &key.bytes)
                .map_err(execution_context)?
            {
                let row_id = decode_row_id(&encoded).map_err(execution_context)?;
                if Some(row_id) != excluding {
                    return Err(ExecutionError::Context(format!(
                        "unique index '{}' rejects duplicate key",
                        index.name
                    )));
                }
            }
        }
        Ok(())
    }
}

fn attach_authorized_scan(
    operator: &mut coheryn_sql::LogicalOperator,
    table_id: ObjectId,
    candidates: &AuthorizedCandidateSet<RowId>,
) -> usize {
    use coheryn_sql::LogicalOperator;

    match operator {
        LogicalOperator::TableScan {
            table_id: scan_table_id,
        } if *scan_table_id == table_id => {
            let scan = operator.clone();
            *operator = LogicalOperator::CandidateFilter {
                input: Box::new(scan),
                candidates: candidates.clone(),
            };
            1
        }
        LogicalOperator::Filter { input, .. }
        | LogicalOperator::HybridSearch { input, .. }
        | LogicalOperator::Project { input, .. }
        | LogicalOperator::Distinct { input }
        | LogicalOperator::Aggregate { input, .. }
        | LogicalOperator::Sort { input, .. }
        | LogicalOperator::Limit { input, .. }
        | LogicalOperator::Insert { input, .. }
        | LogicalOperator::Update { input, .. }
        | LogicalOperator::Delete { input, .. } => {
            attach_authorized_scan(input, table_id, candidates)
        }
        LogicalOperator::Join { left, right, .. } => {
            attach_authorized_scan(left, table_id, candidates)
                + attach_authorized_scan(right, table_id, candidates)
        }
        LogicalOperator::Explain { plan, .. } => {
            attach_authorized_scan(&mut plan.root, table_id, candidates)
        }
        LogicalOperator::TableScan { .. }
        | LogicalOperator::Values { .. }
        | LogicalOperator::CandidateFilter { .. }
        | LogicalOperator::CreateTable { .. }
        | LogicalOperator::CreateIndex { .. }
        | LogicalOperator::DropTable { .. }
        | LogicalOperator::DropIndex { .. }
        | LogicalOperator::TransactionControl(_)
        | LogicalOperator::Administration(_) => 0,
    }
}

fn scalar_value(value: StoredValue) -> Result<ScalarValue, ExecutionError> {
    match value {
        StoredValue::Null => Ok(ScalarValue::Null),
        StoredValue::Boolean(value) => Ok(ScalarValue::Boolean(value)),
        StoredValue::Int64(value) => Ok(ScalarValue::Int64(value)),
        StoredValue::UInt64(value) => Ok(ScalarValue::UInt64(value)),
        StoredValue::Float64(value) => Ok(ScalarValue::Float64(value)),
        StoredValue::Text(value) => Ok(ScalarValue::Text(value)),
        StoredValue::Blob(value) => Ok(ScalarValue::Blob(value)),
        StoredValue::Overflow(_) => Err(ExecutionError::Context(
            "out-of-line values require overflow materialization".into(),
        )),
        StoredValue::Vector(reference) => Ok(ScalarValue::Vector(reference)),
    }
}

fn direct_rows(
    rows: Vec<(RowId, coheryn_heap::RowRecord)>,
) -> Result<Vec<DirectRow>, ExecutionError> {
    rows.into_iter()
        .map(|(row_id, row)| {
            Ok(DirectRow {
                row_id: row_id.get(),
                values: row
                    .values
                    .into_iter()
                    .map(scalar_value)
                    .collect::<Result<_, _>>()?,
            })
        })
        .collect()
}

fn scalar_values(values: &[StoredValue]) -> Result<Vec<ScalarValue>, ExecutionError> {
    values.iter().cloned().map(scalar_value).collect()
}

fn stored_value(
    value: &ScalarValue,
    logical_type: LogicalType,
    nullable: bool,
) -> Result<StoredValue, ExecutionError> {
    match (value, logical_type) {
        (ScalarValue::Null, _) if nullable => Ok(StoredValue::Null),
        (ScalarValue::Null, _) => Err(ExecutionError::Context(
            "NULL violates column constraint".into(),
        )),
        (ScalarValue::Boolean(value), LogicalType::Boolean) => Ok(StoredValue::Boolean(*value)),
        (ScalarValue::Int64(value), LogicalType::Int64) => Ok(StoredValue::Int64(*value)),
        (ScalarValue::UInt64(value), LogicalType::UInt64) => Ok(StoredValue::UInt64(*value)),
        (ScalarValue::Float64(value), LogicalType::Float64) => Ok(StoredValue::Float64(*value)),
        (ScalarValue::Text(value), LogicalType::Text) => Ok(StoredValue::Text(value.clone())),
        (ScalarValue::Blob(value), LogicalType::Blob) => Ok(StoredValue::Blob(value.clone())),
        _ => Err(ExecutionError::TypeMismatch),
    }
}

fn execution_context(error: impl fmt::Display) -> ExecutionError {
    ExecutionError::Context(error.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ResultRow, RowMetadata, StoredValue};
    use coheryn_catalog::{ObjectId, ObjectKind};
    use coheryn_mvcc::IsolationLevel;
    use coheryn_page::PageType;
    use coheryn_sql::{
        physicalize, physicalize_with_statistics, render_physical_plan, CardinalityEstimate,
        HybridCandidateStrategy, JoinMethod, LogicalOperator, PhysicalOperator, StatisticsProvider,
        TableStatistics,
    };
    use std::time::Duration;

    struct RuntimeInferenceProvider {
        kind: ModelProviderKind,
        hash: ContentHash,
    }

    impl ModelProvider for RuntimeInferenceProvider {
        fn capabilities(&self) -> coheryn_ai::ProviderCapabilities {
            coheryn_ai::ProviderCapabilities {
                provider_kind: self.kind,
                execution_location: coheryn_ai::ExecutionLocation::Remote,
                model_kinds: vec![ModelKind::Embedding],
                max_input_bytes: 64,
                max_output_bytes: 64,
            }
        }

        fn infer(
            &self,
            request: coheryn_ai::ProviderRequest<'_>,
            _cancellation: &InferenceCancellationToken,
        ) -> Result<coheryn_ai::ProviderResponse, coheryn_ai::ProviderFailure> {
            assert_eq!(request.model.version, "2.1");
            assert_eq!(request.credential.unwrap().expose(), b"runtime-secret");
            Ok(coheryn_ai::ProviderResponse {
                output: vec![1, 2, 3, 4],
                executed_model_hash: self.hash,
                usage: coheryn_ai::InferenceUsage {
                    input_units: 2,
                    output_units: 4,
                    cost_microunits: 25,
                },
            })
        }
    }

    #[derive(Default)]
    struct RuntimeSecretResolver {
        resolutions: std::sync::atomic::AtomicUsize,
    }

    impl SecretResolver for RuntimeSecretResolver {
        fn resolve(
            &self,
            reference: &str,
        ) -> Result<coheryn_ai::ResolvedSecret, coheryn_ai::SecretResolutionError> {
            assert_eq!(reference, "env://COHERYN_MODEL_TOKEN");
            self.resolutions.fetch_add(1, Ordering::Relaxed);
            coheryn_ai::ResolvedSecret::new(b"runtime-secret".to_vec())
        }
    }

    fn execute_write(
        runtime: &TransactionalRuntime,
        sql: &str,
    ) -> Result<QueryResult, RuntimeError> {
        let plan = runtime.prepare(sql)?;
        let transaction = runtime.transactions().begin(IsolationLevel::Snapshot)?;
        match runtime.execute_in_transaction(
            &plan,
            transaction,
            &Parameters::default(),
            &CancellationToken::default(),
        ) {
            Ok(result) => {
                runtime.transactions().commit(transaction)?;
                Ok(result)
            }
            Err(error) => {
                runtime.transactions().abort(transaction)?;
                Err(error)
            }
        }
    }

    fn execute_ddl(runtime: &TransactionalRuntime, sql: &str) -> Result<QueryResult, RuntimeError> {
        let plan = runtime.prepare(sql)?;
        let boundary = runtime.transactions().begin(IsolationLevel::Snapshot)?;
        let snapshot = boundary.snapshot;
        runtime.transactions().commit(boundary)?;
        runtime.execute(
            &plan,
            snapshot,
            &Parameters::default(),
            &CancellationToken::default(),
        )
    }

    fn indexed_email_count(
        runtime: &TransactionalRuntime,
        snapshot: Snapshot,
        email: &str,
    ) -> usize {
        runtime
            .lookup_index(
                "accounts_email_uq",
                snapshot,
                &ScalarValue::Text(email.into()),
            )
            .unwrap()
            .len()
    }

    #[test]
    fn secondary_index_tracks_transactions_snapshots_uniqueness_and_reopen() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("indexes.coh");
        let runtime = TransactionalRuntime::create(&path).unwrap();
        runtime
            .create_table(
                "accounts",
                vec![
                    ColumnDefinition {
                        name: "id".into(),
                        logical_type: LogicalType::Int64,
                        nullable: false,
                    },
                    ColumnDefinition {
                        name: "email".into(),
                        logical_type: LogicalType::Text,
                        nullable: true,
                    },
                ],
            )
            .unwrap();
        let descriptor = runtime
            .create_index("accounts_email_uq", "accounts", "email", true)
            .unwrap();
        assert_eq!(runtime.list_indexes().unwrap(), vec![descriptor.clone()]);
        assert!(matches!(
            runtime.open_table("accounts"),
            Err(RuntimeError::TableRequiresGovernedAccess(_))
        ));

        execute_write(
            &runtime,
            "INSERT INTO accounts VALUES (1, 'a@example.test'), (2, NULL), (3, NULL)",
        )
        .unwrap();
        let old_reader = runtime
            .transactions()
            .begin(IsolationLevel::Snapshot)
            .unwrap();
        let rows = runtime
            .lookup_index(
                "ACCOUNTS_EMAIL_UQ",
                old_reader.snapshot,
                &ScalarValue::Text("a@example.test".into()),
            )
            .unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].values[0], ScalarValue::Int64(1));
        assert!(runtime
            .lookup_index("accounts_email_uq", old_reader.snapshot, &ScalarValue::Null)
            .unwrap()
            .is_empty());

        assert!(execute_write(
            &runtime,
            "INSERT INTO accounts VALUES (4, 'a@example.test')"
        )
        .is_err());
        execute_write(
            &runtime,
            "UPDATE accounts SET email = 'b@example.test' WHERE id = 1",
        )
        .unwrap();
        assert_eq!(
            indexed_email_count(&runtime, old_reader.snapshot, "a@example.test"),
            1
        );
        runtime.transactions().abort(old_reader).unwrap();

        let reader = runtime
            .transactions()
            .begin(IsolationLevel::Snapshot)
            .unwrap();
        assert_eq!(
            indexed_email_count(&runtime, reader.snapshot, "a@example.test"),
            0
        );
        assert_eq!(
            indexed_email_count(&runtime, reader.snapshot, "b@example.test"),
            1
        );
        runtime.transactions().abort(reader).unwrap();
        execute_write(&runtime, "DELETE FROM accounts WHERE id = 1").unwrap();
        runtime
            .maintain_catalog(MaintenanceOptions::default())
            .unwrap();
        drop(runtime);

        let reopened = TransactionalRuntime::open(&path).unwrap();
        let reader = reopened
            .transactions()
            .begin(IsolationLevel::Snapshot)
            .unwrap();
        assert_eq!(
            indexed_email_count(&reopened, reader.snapshot, "b@example.test"),
            0
        );
        reopened.transactions().abort(reader).unwrap();
        reopened.drop_table("accounts").unwrap();
        assert!(reopened.list_indexes().unwrap().is_empty());
    }

    #[test]
    fn secondary_index_build_populates_existing_tables() {
        let directory = tempfile::tempdir().unwrap();
        let runtime = TransactionalRuntime::create(directory.path().join("nonempty.coh")).unwrap();
        runtime
            .create_table(
                "items",
                vec![ColumnDefinition {
                    name: "id".into(),
                    logical_type: LogicalType::Int64,
                    nullable: false,
                }],
            )
            .unwrap();
        execute_write(&runtime, "INSERT INTO items VALUES (1)").unwrap();
        runtime
            .create_index("items_id", "items", "id", false)
            .unwrap();
        let reader = runtime
            .transactions()
            .begin(IsolationLevel::Snapshot)
            .unwrap();
        assert_eq!(
            runtime
                .lookup_index("items_id", reader.snapshot, &ScalarValue::Int64(1))
                .unwrap()
                .len(),
            1
        );
        runtime.transactions().abort(reader).unwrap();
    }

    #[test]
    fn secondary_index_creation_rejects_live_raw_table_handles() {
        let directory = tempfile::tempdir().unwrap();
        let runtime = TransactionalRuntime::create(directory.path().join("in-use.coh")).unwrap();
        let table = runtime
            .create_table(
                "items",
                vec![ColumnDefinition {
                    name: "id".into(),
                    logical_type: LogicalType::Int64,
                    nullable: false,
                }],
            )
            .unwrap();
        assert!(matches!(
            runtime.create_index("items_id", "items", "id", false),
            Err(RuntimeError::TableInUse(_))
        ));
        drop(table);
        let active = runtime
            .transactions()
            .begin(IsolationLevel::Snapshot)
            .unwrap();
        assert!(matches!(
            runtime.create_index("items_id", "items", "id", false),
            Err(RuntimeError::Transaction(_))
        ));
        runtime.transactions().abort(active).unwrap();
        runtime
            .create_index("items_id", "items", "id", false)
            .unwrap();
    }

    #[test]
    fn sql_index_ddl_builds_existing_rows_handles_conditionals_and_reopens() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("index-ddl.coh");
        let runtime = TransactionalRuntime::create(&path).unwrap();
        runtime
            .create_table(
                "accounts",
                vec![ColumnDefinition {
                    name: "email".into(),
                    logical_type: LogicalType::Text,
                    nullable: true,
                }],
            )
            .unwrap();
        execute_write(
            &runtime,
            "INSERT INTO accounts VALUES ('a@example.test'), (NULL), (NULL)",
        )
        .unwrap();
        let ddl = "CREATE UNIQUE INDEX accounts_email_uq ON accounts (email)";
        assert!(matches!(
            runtime.prepare(ddl).unwrap().root,
            LogicalOperator::CreateIndex { .. }
        ));
        assert!(matches!(
            runtime.prepare_physical(ddl).unwrap().root,
            PhysicalOperator::CreateIndex { .. }
        ));
        execute_ddl(&runtime, ddl).unwrap();
        execute_ddl(
            &runtime,
            "CREATE UNIQUE INDEX IF NOT EXISTS accounts_email_uq ON accounts (email)",
        )
        .unwrap();
        assert_eq!(runtime.list_indexes().unwrap().len(), 1);
        let reader = runtime
            .transactions()
            .begin(IsolationLevel::Snapshot)
            .unwrap();
        assert_eq!(
            runtime
                .lookup_index(
                    "accounts_email_uq",
                    reader.snapshot,
                    &ScalarValue::Text("a@example.test".into()),
                )
                .unwrap()
                .len(),
            1
        );
        runtime.transactions().abort(reader).unwrap();
        drop(runtime);

        let reopened = TransactionalRuntime::open(&path).unwrap();
        assert_eq!(reopened.list_indexes().unwrap().len(), 1);
        let stale_drop = reopened
            .prepare("DROP INDEX IF EXISTS accounts_email_uq")
            .unwrap();
        reopened.drop_index("accounts_email_uq").unwrap();
        reopened
            .create_index("accounts_email_uq", "accounts", "email", true)
            .unwrap();
        let boundary = reopened
            .transactions()
            .begin(IsolationLevel::Snapshot)
            .unwrap();
        let snapshot = boundary.snapshot;
        reopened.transactions().commit(boundary).unwrap();
        reopened
            .execute(
                &stale_drop,
                snapshot,
                &Parameters::default(),
                &CancellationToken::default(),
            )
            .unwrap();
        assert_eq!(reopened.list_indexes().unwrap().len(), 1);
        execute_ddl(&reopened, "DROP INDEX accounts_email_uq").unwrap();
        execute_ddl(&reopened, "DROP INDEX IF EXISTS accounts_email_uq").unwrap();
        assert!(reopened.list_indexes().unwrap().is_empty());
        assert!(reopened.open_table("accounts").is_ok());
    }

    #[test]
    fn unique_existing_table_build_fails_without_catalog_publication() {
        let directory = tempfile::tempdir().unwrap();
        let runtime =
            TransactionalRuntime::create(directory.path().join("duplicate-build.coh")).unwrap();
        runtime
            .create_table(
                "items",
                vec![ColumnDefinition {
                    name: "code".into(),
                    logical_type: LogicalType::Int64,
                    nullable: true,
                }],
            )
            .unwrap();
        execute_write(
            &runtime,
            "INSERT INTO items VALUES (1), (1), (NULL), (NULL)",
        )
        .unwrap();
        assert!(matches!(
            execute_ddl(
                &runtime,
                "CREATE UNIQUE INDEX items_code_uq ON items (code)"
            ),
            Err(RuntimeError::Execution(ExecutionError::Context(_)))
        ));
        assert!(runtime.list_indexes().unwrap().is_empty());
        assert!(runtime.open_table("items").is_ok());
    }

    #[test]
    fn public_runtime_maintains_and_reopens_one_clean_generation() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("runtime.coh");
        let runtime = TransactionalRuntime::create(&path).unwrap();
        let root = runtime
            .buffer_pool()
            .allocate(PageType::BTreeInternal)
            .unwrap()
            .page_id();
        let transaction = runtime
            .transactions()
            .begin(IsolationLevel::Snapshot)
            .unwrap();
        runtime.transactions().commit(transaction).unwrap();
        let report = runtime
            .maintain(
                vec![OwnedObject {
                    object_id: ObjectId::new(1).unwrap(),
                    kind: ObjectKind::Index,
                    root,
                    pages: vec![root],
                }],
                MaintenanceOptions::default(),
            )
            .unwrap();
        assert!(report.wal_recycled);
        drop(runtime);

        let reopened = TransactionalRuntime::open(path).unwrap();
        let catalog = reopened.ownership_catalog().unwrap().unwrap();
        assert_eq!(catalog.root_page(), report.catalog_root);
        assert_eq!(catalog.objects()[0].root, root);
        assert!(reopened.durable_wal_lsn().unwrap() > report.checkpoint_lsn.0);
    }

    #[test]
    fn catalog_backed_table_create_reopen_and_drop_lifecycle() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("tables.coh");
        let runtime = TransactionalRuntime::create(&path).unwrap();
        let table = runtime
            .create_table(
                "Documents",
                vec![ColumnDefinition {
                    name: "Body".into(),
                    logical_type: LogicalType::Text,
                    nullable: false,
                }],
            )
            .unwrap();
        assert_eq!(runtime.list_tables().unwrap()[0].name, "Documents");
        assert_eq!(
            runtime.open_table("documents").unwrap().directory_root(),
            table.directory_root()
        );
        let writer = runtime
            .transactions()
            .begin(IsolationLevel::Snapshot)
            .unwrap();
        let row_id = table
            .insert(
                writer,
                RowMetadata::default(),
                &[StoredValue::Text("durable".into())],
            )
            .unwrap();
        runtime.transactions().commit(writer).unwrap();
        let heap_page = table.pages().unwrap()[0];
        let report = runtime
            .maintain_catalog(MaintenanceOptions::default())
            .unwrap();
        let catalog = runtime.system_catalog().unwrap().unwrap();
        assert_eq!(catalog.root_page(), report.catalog_root);
        assert!(catalog.snapshot().objects[0].pages.contains(&heap_page));
        drop(catalog);
        drop(table);
        drop(runtime);

        let reopened = TransactionalRuntime::open(&path).unwrap();
        let table = reopened.open_table("DOCUMENTS").unwrap();
        let reader = reopened
            .transactions()
            .begin(IsolationLevel::Snapshot)
            .unwrap();
        assert_eq!(
            table.get(reader.snapshot, row_id).unwrap().values,
            vec![StoredValue::Text("durable".into())]
        );
        reopened.transactions().abort(reader).unwrap();
        assert!(matches!(
            reopened.drop_table("documents"),
            Err(RuntimeError::TableInUse(_))
        ));
        drop(table);
        reopened.drop_table("documents").unwrap();
        assert!(reopened.list_tables().unwrap().is_empty());
        drop(reopened);

        let reopened = TransactionalRuntime::open(path).unwrap();
        assert!(matches!(
            reopened.open_table("documents"),
            Err(RuntimeError::TableNotFound(_))
        ));
    }

    #[test]
    fn ai_identity_catalog_reopens_rejects_secrets_and_enforces_dependencies() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("ai-identities.coh");
        let runtime = TransactionalRuntime::create(&path).unwrap();
        let provider = runtime
            .register_model_provider(ModelProviderRegistration {
                name: "remote".into(),
                kind: ModelProviderKind::OpenAiCompatibleHttp,
                endpoint: Some("https://models.example.test/v1".into()),
                secret_reference: Some("env://COHERYN_MODEL_TOKEN".into()),
            })
            .unwrap();
        let model = runtime
            .register_model(ModelRegistration {
                name: "embedder".into(),
                kind: ModelKind::Embedding,
                version: "2.1".into(),
                artifact_hash: ContentHash::sha256(b"embedder-2.1-contract"),
                provider_name: "REMOTE".into(),
                location: "text-embedding-v2".into(),
                input_schema: "TEXT".into(),
                output_schema: "VECTOR<F32,2>".into(),
                embedding_dimensions: Some(2),
                vector_space_id: Some(coheryn_vector::VectorSpaceId::new([19; 32]).unwrap()),
                license_identifier: None,
            })
            .unwrap();
        let prompt = runtime
            .register_prompt(PromptRegistration {
                name: "summary".into(),
                version: "4".into(),
                content: "Summarize {{history}}".into(),
                input_variables: vec!["history".into()],
                expected_output_schema: "TEXT".into(),
            })
            .unwrap();
        assert_eq!(model.provider_id, provider.object_id);
        assert_eq!(
            prompt.content_hash,
            ContentHash::sha256(prompt.content.as_bytes())
        );
        assert!(matches!(
            runtime.drop_model_provider("remote"),
            Err(RuntimeError::AiObjectInUse(name)) if name == "remote"
        ));
        assert!(matches!(
            runtime.register_model_provider(ModelProviderRegistration {
                name: "unsafe".into(),
                kind: ModelProviderKind::CustomHttp,
                endpoint: Some("https://user:password@example.test".into()),
                secret_reference: None,
            }),
            Err(RuntimeError::Catalog(CatalogError::InvalidDescriptor(
                "provider endpoint contains credentials"
            )))
        ));
        drop(runtime);

        let runtime = TransactionalRuntime::open(&path).unwrap();
        assert_eq!(runtime.list_model_providers().unwrap(), vec![provider]);
        assert_eq!(runtime.list_models().unwrap(), vec![model]);
        assert_eq!(runtime.list_prompts().unwrap(), vec![prompt]);
        runtime.drop_model("embedder", "2.1").unwrap();
        runtime.drop_model_provider("remote").unwrap();
        runtime.drop_prompt("summary", "4").unwrap();
        assert!(runtime.list_model_providers().unwrap().is_empty());
        assert!(runtime.list_models().unwrap().is_empty());
        assert!(runtime.list_prompts().unwrap().is_empty());
    }

    #[test]
    fn governed_inference_uses_exact_catalog_identity_and_process_local_adapter() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("governed-inference.coh");
        let runtime = TransactionalRuntime::create(&path).unwrap();
        runtime
            .register_model_provider(ModelProviderRegistration {
                name: "remote".into(),
                kind: ModelProviderKind::OpenAiCompatibleHttp,
                endpoint: Some("https://models.example.test/v1".into()),
                secret_reference: Some("env://COHERYN_MODEL_TOKEN".into()),
            })
            .unwrap();
        let hash = ContentHash::sha256(b"embedder-2.1-contract");
        runtime
            .register_model(ModelRegistration {
                name: "embedder".into(),
                kind: ModelKind::Embedding,
                version: "2.1".into(),
                artifact_hash: hash,
                provider_name: "remote".into(),
                location: "text-embedding-v2".into(),
                input_schema: "TEXT".into(),
                output_schema: "VECTOR<F32,4>".into(),
                embedding_dimensions: Some(4),
                vector_space_id: Some(coheryn_vector::VectorSpaceId::new([29; 32]).unwrap()),
                license_identifier: None,
            })
            .unwrap();
        let request = GovernedInferenceRequest {
            model_name: "EMBEDDER",
            model_version: "2.1",
            input: b"hello",
            budget: InferenceBudget::new(Duration::from_secs(1), 100, 64, 64).unwrap(),
            egress_policy: DataEgressPolicy::AllowRemote,
        };
        let resolver = RuntimeSecretResolver::default();
        let cancellation = InferenceCancellationToken::default();
        assert!(matches!(
            runtime.infer_model(request, &resolver, &cancellation),
            Err(RuntimeError::ModelProviderNotAttached(name)) if name == "remote"
        ));
        assert!(matches!(
            runtime.attach_model_provider(
                "remote",
                Arc::new(RuntimeInferenceProvider {
                    kind: ModelProviderKind::Onnx,
                    hash,
                }),
            ),
            Err(RuntimeError::Inference(
                InferenceError::ProviderKindMismatch
            ))
        ));
        runtime
            .attach_model_provider(
                "REMOTE",
                Arc::new(RuntimeInferenceProvider {
                    kind: ModelProviderKind::OpenAiCompatibleHttp,
                    hash,
                }),
            )
            .unwrap();
        let local_only = GovernedInferenceRequest {
            egress_policy: DataEgressPolicy::LocalOnly,
            ..request
        };
        assert!(matches!(
            runtime.infer_model(local_only, &resolver, &cancellation),
            Err(RuntimeError::Inference(InferenceError::RemoteEgressDenied))
        ));
        assert_eq!(resolver.resolutions.load(Ordering::Relaxed), 0);

        let active = runtime
            .transactions()
            .begin(IsolationLevel::Snapshot)
            .unwrap();
        let report = runtime
            .infer_model(request, &resolver, &cancellation)
            .unwrap();
        assert_eq!(report.output, vec![1, 2, 3, 4]);
        assert_eq!(report.usage.cost_microunits, 25);
        assert!(report.credential_used);
        runtime.transactions().abort(active).unwrap();
        drop(runtime);

        let reopened = TransactionalRuntime::open(path).unwrap();
        assert!(matches!(
            reopened.infer_model(request, &resolver, &cancellation),
            Err(RuntimeError::ModelProviderNotAttached(name)) if name == "remote"
        ));
    }

    #[test]
    #[allow(clippy::too_many_lines)] // One end-to-end fixture preserves dependency/state order.
    fn generated_value_state_reopens_invalidates_and_enforces_transitions() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("generated-values.coh");
        let runtime = TransactionalRuntime::create(&path).unwrap();
        runtime
            .create_table(
                "documents",
                vec![
                    ColumnDefinition {
                        name: "body".into(),
                        logical_type: LogicalType::Text,
                        nullable: false,
                    },
                    ColumnDefinition {
                        name: "summary".into(),
                        logical_type: LogicalType::Text,
                        nullable: true,
                    },
                    ColumnDefinition {
                        name: "headline".into(),
                        logical_type: LogicalType::Text,
                        nullable: true,
                    },
                ],
            )
            .unwrap();
        runtime
            .register_model_provider(ModelProviderRegistration {
                name: "local".into(),
                kind: ModelProviderKind::Onnx,
                endpoint: None,
                secret_reference: None,
            })
            .unwrap();
        runtime
            .register_model(ModelRegistration {
                name: "summarizer".into(),
                kind: ModelKind::Generative,
                version: "1".into(),
                artifact_hash: ContentHash::sha256(b"summarizer-v1"),
                provider_name: "local".into(),
                location: "summarizer.onnx".into(),
                input_schema: "TEXT".into(),
                output_schema: "TEXT".into(),
                embedding_dimensions: None,
                vector_space_id: None,
                license_identifier: None,
            })
            .unwrap();
        runtime
            .register_prompt(PromptRegistration {
                name: "summary_prompt".into(),
                version: "3".into(),
                content: "Summarize {{body}}".into(),
                input_variables: vec!["body".into()],
                expected_output_schema: "TEXT".into(),
            })
            .unwrap();
        let registration = GeneratedValueRegistration {
            output_table_name: "documents".into(),
            output_row_id: 11,
            output_column_name: "summary".into(),
            sources: vec![GeneratedValueSourceRegistration {
                table_name: "documents".into(),
                row_id: 11,
                column_name: "body".into(),
                source_version: 4,
                source_hash: ContentHash::sha256(b"body-v4"),
            }],
            model_name: "summarizer".into(),
            model_version: "1".into(),
            prompt: Some(GeneratedPromptReference {
                name: "summary_prompt".into(),
                version: "3".into(),
            }),
            parameters_hash: ContentHash::sha256(b"temperature=0"),
        };
        let pending = runtime
            .register_generated_value(registration.clone())
            .unwrap();
        assert_eq!(pending.state, GeneratedValueState::Pending);
        assert!(matches!(
            runtime.register_generated_value(registration.clone()),
            Err(RuntimeError::Catalog(CatalogError::InvalidDescriptor(
                "duplicate active generated-value output"
            )))
        ));
        assert!(matches!(
            runtime.complete_generated_value(
                pending.object_id,
                GeneratedValueMaterialization {
                    value_hash: ContentHash::sha256(b"summary"),
                    generated_at_unix_micros: 10,
                    validation: GeneratedValueValidation::Valid,
                },
            ),
            Err(RuntimeError::InvalidGeneratedValueTransition {
                from: GeneratedValueState::Pending,
                requested: GeneratedValueState::Current,
                ..
            })
        ));
        runtime.begin_generated_value(pending.object_id).unwrap();
        runtime
            .fail_generated_value(pending.object_id, true)
            .unwrap();
        runtime.begin_generated_value(pending.object_id).unwrap();
        let current = runtime
            .complete_generated_value(
                pending.object_id,
                GeneratedValueMaterialization {
                    value_hash: ContentHash::sha256(b"summary"),
                    generated_at_unix_micros: 1_725_000_000_000_000,
                    validation: GeneratedValueValidation::Valid,
                },
            )
            .unwrap();
        assert_eq!(current.state, GeneratedValueState::Current);
        let downstream = runtime
            .register_generated_value(GeneratedValueRegistration {
                output_table_name: "documents".into(),
                output_row_id: 11,
                output_column_name: "headline".into(),
                sources: vec![GeneratedValueSourceRegistration {
                    table_name: "documents".into(),
                    row_id: 11,
                    column_name: "summary".into(),
                    source_version: 1,
                    source_hash: ContentHash::sha256(b"summary"),
                }],
                model_name: "summarizer".into(),
                model_version: "1".into(),
                prompt: None,
                parameters_hash: ContentHash::sha256(b"headline-parameters"),
            })
            .unwrap();
        runtime.begin_generated_value(downstream.object_id).unwrap();
        runtime
            .complete_generated_value(
                downstream.object_id,
                GeneratedValueMaterialization {
                    value_hash: ContentHash::sha256(b"headline"),
                    generated_at_unix_micros: 1_725_000_000_000_001,
                    validation: GeneratedValueValidation::NotRequired,
                },
            )
            .unwrap();
        assert_eq!(
            runtime
                .invalidate_generated_values_for_prompt("SUMMARY_PROMPT", "3")
                .unwrap(),
            2
        );
        let invalidated = runtime.list_generated_values().unwrap();
        assert_eq!(invalidated[0].state, GeneratedValueState::StalePrompt);
        assert_eq!(invalidated[1].state, GeneratedValueState::StaleSource);
        assert_eq!(
            runtime
                .invalidate_generated_values_for_model("SUMMARIZER", "1")
                .unwrap(),
            1
        );
        assert_eq!(
            runtime
                .invalidate_generated_values_for_source("DOCUMENTS", 11, "BODY")
                .unwrap(),
            1
        );
        assert_eq!(
            runtime.list_generated_values().unwrap()[0].state,
            GeneratedValueState::StaleSource
        );
        assert!(matches!(
            runtime.drop_model("summarizer", "1"),
            Err(RuntimeError::AiObjectInUse(_))
        ));
        assert!(matches!(
            runtime.drop_prompt("summary_prompt", "3"),
            Err(RuntimeError::AiObjectInUse(_))
        ));
        assert!(matches!(
            runtime.drop_table("documents"),
            Err(RuntimeError::AiObjectInUse(_))
        ));
        runtime
            .supersede_generated_value(pending.object_id)
            .unwrap();
        let replacement = runtime.register_generated_value(registration).unwrap();
        assert_ne!(replacement.object_id, pending.object_id);
        drop(runtime);

        let reopened = TransactionalRuntime::open(path).unwrap();
        let values = reopened.list_generated_values().unwrap();
        assert_eq!(values.len(), 3);
        assert_eq!(values[0].state, GeneratedValueState::Superseded);
        assert_eq!(values[1].state, GeneratedValueState::StaleSource);
        assert_eq!(values[2].state, GeneratedValueState::Pending);
    }

    #[test]
    #[allow(clippy::too_many_lines)] // One crash/retry fixture verifies the complete lease protocol.
    fn inference_jobs_are_atomic_idempotent_fenced_and_restart_reclaimable() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("inference-jobs.coh");
        let runtime = TransactionalRuntime::create(&path).unwrap();
        let table = runtime
            .create_table(
                "documents",
                vec![
                    ColumnDefinition {
                        name: "body".into(),
                        logical_type: LogicalType::Text,
                        nullable: false,
                    },
                    ColumnDefinition {
                        name: "summary".into(),
                        logical_type: LogicalType::Text,
                        nullable: true,
                    },
                ],
            )
            .unwrap();
        runtime
            .register_model_provider(ModelProviderRegistration {
                name: "local".into(),
                kind: ModelProviderKind::Onnx,
                endpoint: None,
                secret_reference: None,
            })
            .unwrap();
        runtime
            .register_model(ModelRegistration {
                name: "summarizer".into(),
                kind: ModelKind::Generative,
                version: "1".into(),
                artifact_hash: ContentHash::sha256(b"summarizer-v1"),
                provider_name: "local".into(),
                location: "summarizer.onnx".into(),
                input_schema: "TEXT".into(),
                output_schema: "TEXT".into(),
                embedding_dimensions: None,
                vector_space_id: None,
                license_identifier: None,
            })
            .unwrap();
        let generated = runtime
            .register_generated_value(GeneratedValueRegistration {
                output_table_name: "documents".into(),
                output_row_id: 1,
                output_column_name: "summary".into(),
                sources: vec![GeneratedValueSourceRegistration {
                    table_name: "documents".into(),
                    row_id: 1,
                    column_name: "body".into(),
                    source_version: 1,
                    source_hash: ContentHash::sha256(b"body"),
                }],
                model_name: "summarizer".into(),
                model_version: "1".into(),
                prompt: None,
                parameters_hash: ContentHash::sha256(b"parameters"),
            })
            .unwrap();
        runtime.initialize_inference_job_queue().unwrap();
        let registration = InferenceJobRegistration {
            generated_value_id: generated.object_id,
            idempotency_key: ContentHash::sha256(b"document-1-summary-v1"),
            max_attempts: 3,
            created_at_unix_micros: 1,
            next_attempt_unix_micros: 1,
        };

        let aborted = runtime
            .transactions()
            .begin(IsolationLevel::Snapshot)
            .unwrap();
        table
            .insert(
                aborted,
                RowMetadata::default(),
                &[StoredValue::Text("aborted".into()), StoredValue::Null],
            )
            .unwrap();
        runtime
            .enqueue_inference_job(aborted, registration)
            .unwrap();
        runtime.transactions().abort(aborted).unwrap();

        let committed = runtime
            .transactions()
            .begin(IsolationLevel::Snapshot)
            .unwrap();
        table
            .insert(
                committed,
                RowMetadata::default(),
                &[StoredValue::Text("body".into()), StoredValue::Null],
            )
            .unwrap();
        let job = runtime
            .enqueue_inference_job(committed, registration)
            .unwrap();
        runtime.transactions().commit(committed).unwrap();
        let reader = runtime
            .transactions()
            .begin(IsolationLevel::Snapshot)
            .unwrap();
        assert_eq!(table.scan(reader.snapshot).unwrap().len(), 1);
        assert_eq!(
            runtime.list_inference_jobs(reader.snapshot).unwrap(),
            vec![job]
        );
        runtime.transactions().abort(reader).unwrap();

        let duplicate = runtime
            .transactions()
            .begin(IsolationLevel::Snapshot)
            .unwrap();
        assert!(matches!(
            runtime.enqueue_inference_job(duplicate, registration),
            Err(RuntimeError::InferenceJobAlreadyExists)
        ));
        runtime.transactions().abort(duplicate).unwrap();

        let first_lease = runtime
            .claim_inference_job("worker-a", 100, 10)
            .unwrap()
            .unwrap();
        assert_eq!(first_lease.lease_epoch, 1);
        drop(table);
        drop(runtime);

        let runtime = TransactionalRuntime::open(&path).unwrap();
        let second_lease = runtime
            .claim_inference_job("worker-b", 111, 10)
            .unwrap()
            .unwrap();
        assert_eq!(second_lease.lease_epoch, 2);
        assert_eq!(second_lease.job.attempts, 2);
        assert!(matches!(
            runtime.complete_inference_job(&first_lease, first_lease.job.dependency_hash, 112),
            Err(RuntimeError::InferenceJobLeaseRejected)
        ));
        let retryable = runtime
            .fail_inference_job(
                &second_lease,
                InferenceJobFailure::ProviderUnavailable,
                Some(5),
                112,
            )
            .unwrap();
        assert_eq!(retryable.state, InferenceJobState::FailedRetryable);
        assert!(runtime
            .claim_inference_job("worker-c", 116, 10)
            .unwrap()
            .is_none());
        let third_lease = runtime
            .claim_inference_job("worker-c", 117, 10)
            .unwrap()
            .unwrap();
        assert_eq!(third_lease.lease_epoch, 3);
        let succeeded = runtime
            .complete_inference_job(&third_lease, third_lease.job.dependency_hash, 118)
            .unwrap();
        assert_eq!(succeeded.state, InferenceJobState::Succeeded);
        runtime.checkpoint().unwrap();
        drop(runtime);

        let reopened = TransactionalRuntime::open(path).unwrap();
        let reader = reopened
            .transactions()
            .begin(IsolationLevel::Snapshot)
            .unwrap();
        let jobs = reopened.list_inference_jobs(reader.snapshot).unwrap();
        assert_eq!(jobs.len(), 1);
        assert_eq!(jobs[0].state, InferenceJobState::Succeeded);
        assert_eq!(jobs[0].attempts, 3);
        reopened.transactions().abort(reader).unwrap();
    }

    #[test]
    fn prepared_direct_execution_reads_one_explicit_snapshot() {
        let directory = tempfile::tempdir().unwrap();
        let runtime = TransactionalRuntime::create(directory.path().join("execute.coh")).unwrap();
        let table = runtime
            .create_table(
                "events",
                vec![ColumnDefinition {
                    name: "count".into(),
                    logical_type: LogicalType::Int64,
                    nullable: false,
                }],
            )
            .unwrap();
        let writer = runtime
            .transactions()
            .begin(IsolationLevel::Snapshot)
            .unwrap();
        for value in [1, 2, 3] {
            table
                .insert(writer, RowMetadata::default(), &[StoredValue::Int64(value)])
                .unwrap();
        }
        runtime.transactions().commit(writer).unwrap();

        let plan = runtime
            .prepare("SELECT count + $1 AS next FROM events WHERE count > 1 LIMIT 1")
            .unwrap();
        let reader = runtime
            .transactions()
            .begin(IsolationLevel::Snapshot)
            .unwrap();
        let parameters = Parameters::new(vec![ScalarValue::Int64(10)]);
        let cancellation = CancellationToken::default();
        let result = runtime
            .execute(&plan, reader.snapshot, &parameters, &cancellation)
            .unwrap();
        assert_eq!(
            result.rows,
            vec![ResultRow {
                values: vec![ScalarValue::Int64(12)]
            }]
        );
        assert_eq!(result.rows_affected, 0);

        let physical = runtime
            .prepare_physical("SELECT count + $1 AS next FROM events WHERE count > 1 LIMIT 1")
            .unwrap();
        assert_eq!(physical.execution_mode, ExecutionMode::Batch);
        let selected = runtime
            .execute_physical(
                &physical,
                reader.snapshot,
                &parameters,
                &cancellation,
                ExecutionBudget::default(),
            )
            .unwrap();
        let PhysicalQueryResult::Batch(mut selected) = selected else {
            panic!("expected selected batch execution")
        };
        let batch = selected.next_batch(&cancellation).unwrap().unwrap();
        assert_eq!(batch.columns[0].value(0), Some(&ScalarValue::Int64(12)));
        runtime.transactions().abort(reader).unwrap();
    }

    #[test]
    fn direct_execution_observes_preflight_cancellation() {
        let directory = tempfile::tempdir().unwrap();
        let runtime = TransactionalRuntime::create(directory.path().join("cancel.coh")).unwrap();
        let plan = runtime.prepare("SELECT 1").unwrap();
        let transaction = runtime
            .transactions()
            .begin(IsolationLevel::Snapshot)
            .unwrap();
        let cancellation = CancellationToken::default();
        cancellation.cancel();
        assert!(matches!(
            runtime.execute(
                &plan,
                transaction.snapshot,
                &Parameters::default(),
                &cancellation,
            ),
            Err(RuntimeError::Execution(ExecutionError::Cancelled))
        ));
        runtime.transactions().abort(transaction).unwrap();
    }

    #[test]
    fn direct_physical_execution_obeys_the_authoritative_operator_tree() {
        let directory = tempfile::tempdir().unwrap();
        let runtime =
            TransactionalRuntime::create(directory.path().join("physical-direct.coh")).unwrap();
        let mut physical = runtime.prepare_physical("SELECT 1").unwrap();
        let replacement = runtime.prepare_physical("SELECT 2").unwrap();
        assert_eq!(physical.execution_mode, ExecutionMode::Direct);
        physical.root = replacement.root;

        let reader = runtime
            .transactions()
            .begin(IsolationLevel::Snapshot)
            .unwrap();
        let parameters = Parameters::default();
        let result = runtime
            .execute_physical(
                &physical,
                reader.snapshot,
                &parameters,
                &CancellationToken::default(),
                ExecutionBudget::default(),
            )
            .unwrap();
        let PhysicalQueryResult::Direct(result) = result else {
            panic!("expected direct physical execution")
        };
        assert_eq!(
            result.rows,
            vec![ResultRow {
                values: vec![ScalarValue::Int64(2)]
            }]
        );
        runtime.transactions().abort(reader).unwrap();
    }

    #[test]
    fn batch_physical_execution_obeys_the_authoritative_operator_tree() {
        let directory = tempfile::tempdir().unwrap();
        let runtime =
            TransactionalRuntime::create(directory.path().join("physical-batch.coh")).unwrap();
        runtime
            .create_table(
                "events",
                vec![ColumnDefinition {
                    name: "id".into(),
                    logical_type: LogicalType::Int64,
                    nullable: false,
                }],
            )
            .unwrap();
        let mut physical = runtime.prepare_physical("SELECT id FROM events").unwrap();
        let replacement = runtime.prepare_physical("SELECT 2").unwrap();
        assert_eq!(physical.execution_mode, ExecutionMode::Batch);
        physical.root = replacement.root;

        let reader = runtime
            .transactions()
            .begin(IsolationLevel::Snapshot)
            .unwrap();
        let parameters = Parameters::default();
        let cancellation = CancellationToken::default();
        let result = runtime
            .execute_physical(
                &physical,
                reader.snapshot,
                &parameters,
                &cancellation,
                ExecutionBudget::default(),
            )
            .unwrap();
        let PhysicalQueryResult::Batch(mut result) = result else {
            panic!("expected batch physical execution")
        };
        let batch = result.next_batch(&cancellation).unwrap().unwrap();
        assert_eq!(batch.columns[0].value(0), Some(&ScalarValue::Int64(2)));
        assert!(result.next_batch(&cancellation).unwrap().is_none());
        runtime.transactions().abort(reader).unwrap();
    }

    #[test]
    fn governed_sorting_conforms_across_direct_and_batch_execution() {
        let directory = tempfile::tempdir().unwrap();
        let runtime = sorting_runtime(directory.path().join("sorting.coh"));
        let plan = runtime
            .prepare(
                "SELECT id, body FROM events \
                 ORDER BY body ASC NULLS LAST, id DESC",
            )
            .unwrap();
        let physical = physicalize(&plan);
        assert_eq!(physical.execution_mode, ExecutionMode::Batch);
        let reader = runtime
            .transactions()
            .begin(IsolationLevel::Snapshot)
            .unwrap();
        let cancellation = CancellationToken::default();
        let parameters = Parameters::default();
        let direct = runtime
            .execute(&plan, reader.snapshot, &parameters, &cancellation)
            .unwrap();
        assert_eq!(
            direct
                .rows
                .iter()
                .map(|row| row.values[0].clone())
                .collect::<Vec<_>>(),
            vec![
                ScalarValue::Int64(4),
                ScalarValue::Int64(3),
                ScalarValue::Int64(1),
                ScalarValue::Int64(2),
            ]
        );

        let parameters = Parameters::default();
        let mut batch = runtime
            .execute_batch(
                &plan,
                reader.snapshot,
                &parameters,
                &cancellation,
                ExecutionBudget::default(),
            )
            .unwrap();
        let mut ids = Vec::new();
        while let Some(output) = batch.next_batch(&cancellation).unwrap() {
            for row in 0..output.row_count {
                ids.push(output.columns[0].value(row).unwrap().clone());
            }
        }
        assert_eq!(
            ids,
            direct
                .rows
                .iter()
                .map(|row| row.values[0].clone())
                .collect::<Vec<_>>()
        );

        let mut over_budget = runtime
            .execute_batch(
                &plan,
                reader.snapshot,
                &parameters,
                &cancellation,
                ExecutionBudget {
                    max_memory_bytes: 1,
                    target_batch_bytes: 1,
                    max_batch_rows: 1,
                },
            )
            .unwrap();
        assert!(matches!(
            over_budget.next_batch(&cancellation),
            Err(ExecutionError::ResourceLimitExceeded)
        ));
        runtime.transactions().abort(reader).unwrap();
    }

    #[test]
    fn stable_sort_ties_follow_authoritative_scan_order() {
        let directory = tempfile::tempdir().unwrap();
        let runtime = sorting_runtime(directory.path().join("stable-sort.coh"));
        let plan = runtime
            .prepare("SELECT id, body FROM events ORDER BY body")
            .unwrap();
        let reader = runtime
            .transactions()
            .begin(IsolationLevel::Snapshot)
            .unwrap();
        let result = runtime
            .execute(
                &plan,
                reader.snapshot,
                &Parameters::default(),
                &CancellationToken::default(),
            )
            .unwrap();
        assert_eq!(
            result
                .rows
                .iter()
                .map(|row| row.values[0].clone())
                .collect::<Vec<_>>(),
            vec![
                ScalarValue::Int64(3),
                ScalarValue::Int64(4),
                ScalarValue::Int64(1),
                ScalarValue::Int64(2),
            ]
        );
        runtime.transactions().abort(reader).unwrap();
    }

    fn sorting_runtime(path: impl AsRef<Path>) -> TransactionalRuntime {
        let runtime = TransactionalRuntime::create(path).unwrap();
        let table = runtime
            .create_table(
                "events",
                vec![
                    ColumnDefinition {
                        name: "id".into(),
                        logical_type: LogicalType::Int64,
                        nullable: false,
                    },
                    ColumnDefinition {
                        name: "body".into(),
                        logical_type: LogicalType::Text,
                        nullable: true,
                    },
                ],
            )
            .unwrap();
        let writer = runtime
            .transactions()
            .begin(IsolationLevel::Snapshot)
            .unwrap();
        for (id, body) in [
            (1, StoredValue::Text("b".into())),
            (2, StoredValue::Null),
            (3, StoredValue::Text("a".into())),
            (4, StoredValue::Text("a".into())),
        ] {
            table
                .insert(
                    writer,
                    RowMetadata::default(),
                    &[StoredValue::Int64(id), body],
                )
                .unwrap();
        }
        runtime.transactions().commit(writer).unwrap();
        runtime
    }

    #[test]
    fn governed_aggregation_conforms_across_direct_and_batch_execution() {
        let directory = tempfile::tempdir().unwrap();
        let runtime = aggregation_runtime(directory.path().join("aggregation.coh"));
        let plan = runtime
            .prepare(
                "SELECT category, COUNT(*), COUNT(amount), SUM(amount), MIN(amount), MAX(amount) \
                 FROM metrics GROUP BY category ORDER BY category NULLS LAST",
            )
            .unwrap();
        assert_eq!(physicalize(&plan).execution_mode, ExecutionMode::Batch);
        let reader = runtime
            .transactions()
            .begin(IsolationLevel::Snapshot)
            .unwrap();
        let parameters = Parameters::default();
        let cancellation = CancellationToken::default();
        let direct = runtime
            .execute(&plan, reader.snapshot, &parameters, &cancellation)
            .unwrap();
        assert_eq!(direct.rows, expected_aggregate_rows());

        let mut batch = runtime
            .execute_batch(
                &plan,
                reader.snapshot,
                &parameters,
                &cancellation,
                ExecutionBudget::default(),
            )
            .unwrap();
        let mut rows = Vec::new();
        while let Some(output) = batch.next_batch(&cancellation).unwrap() {
            for row in 0..output.row_count {
                rows.push(ResultRow {
                    values: output
                        .columns
                        .iter()
                        .map(|column| column.value(row).unwrap().clone())
                        .collect(),
                });
            }
        }
        assert_eq!(rows, direct.rows);

        let empty = runtime
            .prepare(
                "SELECT COUNT(*), COUNT(amount), SUM(amount), MIN(amount), MAX(amount) \
                 FROM metrics WHERE 1 = 0",
            )
            .unwrap();
        let empty = runtime
            .execute(&empty, reader.snapshot, &parameters, &cancellation)
            .unwrap();
        assert_eq!(
            empty.rows,
            vec![ResultRow {
                values: vec![
                    ScalarValue::UInt64(0),
                    ScalarValue::UInt64(0),
                    ScalarValue::Null,
                    ScalarValue::Null,
                    ScalarValue::Null,
                ],
            }]
        );

        let mut over_budget = runtime
            .execute_batch(
                &plan,
                reader.snapshot,
                &parameters,
                &cancellation,
                ExecutionBudget {
                    max_memory_bytes: 1,
                    target_batch_bytes: 1,
                    max_batch_rows: 1,
                },
            )
            .unwrap();
        assert!(matches!(
            over_budget.next_batch(&cancellation),
            Err(ExecutionError::ResourceLimitExceeded)
        ));
        runtime.transactions().abort(reader).unwrap();
    }

    #[test]
    fn having_and_aggregate_composition_conform_across_execution_families() {
        let directory = tempfile::tempdir().unwrap();
        let runtime = aggregation_runtime(directory.path().join("having.coh"));
        let reader = runtime
            .transactions()
            .begin(IsolationLevel::Snapshot)
            .unwrap();
        let parameters = Parameters::default();
        let cancellation = CancellationToken::default();
        for (sql, expected) in [
            (
                "SELECT UPPER(category), SUM(amount) + 1 AS adjusted, \
                 CAST(COUNT(*) AS INT64) + 10 FROM metrics GROUP BY category \
                 HAVING SUM(amount) >= 2 ORDER BY adjusted",
                vec![
                    ResultRow {
                        values: vec![
                            ScalarValue::Null,
                            ScalarValue::Int64(3),
                            ScalarValue::Int64(11),
                        ],
                    },
                    ResultRow {
                        values: vec![
                            ScalarValue::Text("B".into()),
                            ScalarValue::Int64(4),
                            ScalarValue::Int64(11),
                        ],
                    },
                ],
            ),
            (
                "SELECT category FROM metrics GROUP BY category \
                 HAVING COUNT(*) > CAST(1 AS UINT64)",
                vec![ResultRow {
                    values: vec![ScalarValue::Text("a".into())],
                }],
            ),
            (
                "SELECT SUM(amount) + 1 FROM metrics WHERE 1 = 0 \
                 HAVING SUM(amount) IS NULL",
                vec![ResultRow {
                    values: vec![ScalarValue::Null],
                }],
            ),
        ] {
            let plan = runtime.prepare(sql).unwrap();
            let direct = runtime
                .execute(&plan, reader.snapshot, &parameters, &cancellation)
                .unwrap();
            assert_eq!(direct.rows, expected, "direct: {sql}");
            let batch = runtime
                .execute_batch(
                    &plan,
                    reader.snapshot,
                    &parameters,
                    &cancellation,
                    ExecutionBudget::default(),
                )
                .unwrap();
            assert_eq!(
                collect_batch_rows(batch, &cancellation),
                direct.rows,
                "batch: {sql}"
            );
        }
        runtime.transactions().abort(reader).unwrap();
    }

    fn aggregation_runtime(path: impl AsRef<Path>) -> TransactionalRuntime {
        let runtime = TransactionalRuntime::create(path).unwrap();
        let table = runtime
            .create_table(
                "metrics",
                vec![
                    ColumnDefinition {
                        name: "category".into(),
                        logical_type: LogicalType::Text,
                        nullable: true,
                    },
                    ColumnDefinition {
                        name: "amount".into(),
                        logical_type: LogicalType::Int64,
                        nullable: true,
                    },
                ],
            )
            .unwrap();
        let writer = runtime
            .transactions()
            .begin(IsolationLevel::Snapshot)
            .unwrap();
        for values in [
            vec![StoredValue::Text("a".into()), StoredValue::Int64(1)],
            vec![StoredValue::Text("a".into()), StoredValue::Null],
            vec![StoredValue::Text("b".into()), StoredValue::Int64(3)],
            vec![StoredValue::Null, StoredValue::Int64(2)],
        ] {
            table
                .insert(writer, RowMetadata::default(), &values)
                .unwrap();
        }
        runtime.transactions().commit(writer).unwrap();
        runtime
    }

    fn expected_aggregate_rows() -> Vec<ResultRow> {
        vec![
            ResultRow {
                values: vec![
                    ScalarValue::Text("a".into()),
                    ScalarValue::UInt64(2),
                    ScalarValue::UInt64(1),
                    ScalarValue::Int64(1),
                    ScalarValue::Int64(1),
                    ScalarValue::Int64(1),
                ],
            },
            ResultRow {
                values: vec![
                    ScalarValue::Text("b".into()),
                    ScalarValue::UInt64(1),
                    ScalarValue::UInt64(1),
                    ScalarValue::Int64(3),
                    ScalarValue::Int64(3),
                    ScalarValue::Int64(3),
                ],
            },
            ResultRow {
                values: vec![
                    ScalarValue::Null,
                    ScalarValue::UInt64(1),
                    ScalarValue::UInt64(1),
                    ScalarValue::Int64(2),
                    ScalarValue::Int64(2),
                    ScalarValue::Int64(2),
                ],
            },
        ]
    }

    #[test]
    fn governed_inner_joins_conform_and_preserve_sql_null_semantics() {
        let directory = tempfile::tempdir().unwrap();
        let runtime = join_runtime(directory.path().join("joins.coh"));
        let plan = runtime
            .prepare(
                "SELECT c.name, o.id, o.amount FROM customers c \
                 JOIN orders o ON c.id = o.customer_id ORDER BY o.id",
            )
            .unwrap();
        assert_eq!(physicalize(&plan).execution_mode, ExecutionMode::Batch);
        let reader = runtime
            .transactions()
            .begin(IsolationLevel::Snapshot)
            .unwrap();
        let parameters = Parameters::default();
        let cancellation = CancellationToken::default();
        let direct = runtime
            .execute(&plan, reader.snapshot, &parameters, &cancellation)
            .unwrap();
        assert_eq!(direct.rows, expected_join_rows());
        let batch = runtime
            .execute_batch(
                &plan,
                reader.snapshot,
                &parameters,
                &cancellation,
                ExecutionBudget::default(),
            )
            .unwrap();
        assert_eq!(collect_batch_rows(batch, &cancellation), direct.rows);

        let chained = runtime
            .prepare(
                "SELECT c.name, d.label FROM customers c \
                 JOIN orders o ON c.id = o.customer_id \
                 JOIN discounts d ON o.id = d.order_id ORDER BY d.label",
            )
            .unwrap();
        assert_eq!(
            runtime
                .execute(&chained, reader.snapshot, &parameters, &cancellation)
                .unwrap()
                .rows,
            vec![
                ResultRow {
                    values: vec![
                        ScalarValue::Text("Ada".into()),
                        ScalarValue::Text("member".into()),
                    ],
                },
                ResultRow {
                    values: vec![
                        ScalarValue::Text("Lin".into()),
                        ScalarValue::Text("seasonal".into()),
                    ],
                },
            ]
        );

        let mut over_budget = runtime
            .execute_batch(
                &plan,
                reader.snapshot,
                &parameters,
                &cancellation,
                ExecutionBudget {
                    max_memory_bytes: 1,
                    target_batch_bytes: 1,
                    max_batch_rows: 1,
                },
            )
            .unwrap();
        assert!(matches!(
            over_budget.next_batch(&cancellation),
            Err(ExecutionError::ResourceLimitExceeded)
        ));
        runtime.transactions().abort(reader).unwrap();
    }

    #[test]
    fn outer_semi_and_anti_joins_conform_across_execution_families() {
        let directory = tempfile::tempdir().unwrap();
        let runtime = join_runtime(directory.path().join("join-kinds.coh"));
        let reader = runtime
            .transactions()
            .begin(IsolationLevel::Snapshot)
            .unwrap();
        let parameters = Parameters::default();
        let cancellation = CancellationToken::default();
        let cases = [
            (
                "SELECT c.name, o.id FROM customers c LEFT JOIN orders o \
                 ON c.id = o.customer_id ORDER BY c.name, o.id",
                vec![
                    vec![ScalarValue::Text("Ada".into()), ScalarValue::Int64(10)],
                    vec![ScalarValue::Text("Ada".into()), ScalarValue::Int64(11)],
                    vec![ScalarValue::Text("Lin".into()), ScalarValue::Int64(12)],
                    vec![ScalarValue::Text("NoOrder".into()), ScalarValue::Null],
                ],
            ),
            (
                "SELECT c.name, o.id FROM customers c RIGHT JOIN orders o \
                 ON c.id = o.customer_id ORDER BY o.id",
                vec![
                    vec![ScalarValue::Text("Ada".into()), ScalarValue::Int64(10)],
                    vec![ScalarValue::Text("Ada".into()), ScalarValue::Int64(11)],
                    vec![ScalarValue::Text("Lin".into()), ScalarValue::Int64(12)],
                    vec![ScalarValue::Null, ScalarValue::Int64(13)],
                    vec![ScalarValue::Null, ScalarValue::Int64(14)],
                ],
            ),
            (
                "SELECT c.name, o.id FROM customers c FULL JOIN orders o \
                 ON c.id = o.customer_id",
                vec![
                    vec![ScalarValue::Text("Ada".into()), ScalarValue::Int64(10)],
                    vec![ScalarValue::Text("Ada".into()), ScalarValue::Int64(11)],
                    vec![ScalarValue::Text("Lin".into()), ScalarValue::Int64(12)],
                    vec![ScalarValue::Text("NoOrder".into()), ScalarValue::Null],
                    vec![ScalarValue::Null, ScalarValue::Int64(13)],
                    vec![ScalarValue::Null, ScalarValue::Int64(14)],
                ],
            ),
            (
                "SELECT c.name FROM customers c LEFT SEMI JOIN orders o \
                 ON c.id = o.customer_id ORDER BY c.name",
                vec![
                    vec![ScalarValue::Text("Ada".into())],
                    vec![ScalarValue::Text("Lin".into())],
                ],
            ),
            (
                "SELECT c.name FROM customers c LEFT ANTI JOIN orders o \
                 ON c.id = o.customer_id ORDER BY c.name",
                vec![vec![ScalarValue::Text("NoOrder".into())]],
            ),
        ];
        for (sql, expected) in cases {
            let plan = runtime.prepare(sql).unwrap();
            assert_eq!(physicalize(&plan).execution_mode, ExecutionMode::Batch);
            let direct = runtime
                .execute(&plan, reader.snapshot, &parameters, &cancellation)
                .unwrap();
            assert_eq!(
                direct.rows,
                expected
                    .into_iter()
                    .map(|values| ResultRow { values })
                    .collect::<Vec<_>>(),
                "{sql}"
            );
            let batch = runtime
                .execute_batch(
                    &plan,
                    reader.snapshot,
                    &parameters,
                    &cancellation,
                    ExecutionBudget::default(),
                )
                .unwrap();
            assert_eq!(
                collect_batch_rows(batch, &cancellation),
                direct.rows,
                "{sql}"
            );
        }
        runtime.transactions().abort(reader).unwrap();
    }

    #[test]
    fn cost_selected_hash_joins_conform_with_nested_loops_for_all_supported_semantics() {
        let directory = tempfile::tempdir().unwrap();
        let runtime = join_runtime(directory.path().join("hash-joins.coh"));
        let statistics = KnownRuntimeStatistics(
            runtime
                .list_tables()
                .unwrap()
                .into_iter()
                .map(|table| TableStatistics {
                    table_id: table.object_id,
                    schema_version: table.schema_version,
                    row_count: CardinalityEstimate::Known(100),
                    average_row_bytes: Some(64),
                    columns: Vec::new(),
                })
                .collect(),
        );
        let reader = runtime
            .transactions()
            .begin(IsolationLevel::Snapshot)
            .unwrap();
        let parameters = Parameters::default();
        let cancellation = CancellationToken::default();
        for sql in [
            "SELECT c.name, o.id FROM customers c JOIN orders o ON o.customer_id = c.id",
            "SELECT c.name, o.id FROM customers c LEFT JOIN orders o ON c.id = o.customer_id",
            "SELECT c.name, o.id FROM customers c RIGHT JOIN orders o ON c.id = o.customer_id",
            "SELECT c.name, o.id FROM customers c FULL JOIN orders o ON c.id = o.customer_id",
            "SELECT c.name FROM customers c LEFT SEMI JOIN orders o ON c.id = o.customer_id",
            "SELECT c.name FROM customers c LEFT ANTI JOIN orders o ON c.id = o.customer_id",
        ] {
            let logical = runtime.prepare(sql).unwrap();
            let nested = runtime
                .execute(&logical, reader.snapshot, &parameters, &cancellation)
                .unwrap();
            let physical = physicalize_with_statistics(&logical, &statistics).unwrap();
            assert!(matches!(
                physical_join_method(&physical.root),
                Some(JoinMethod::Hash { .. })
            ));

            let mut direct_plan = physical.clone();
            direct_plan.execution_mode = ExecutionMode::Direct;
            let PhysicalQueryResult::Direct(direct) = runtime
                .execute_physical(
                    &direct_plan,
                    reader.snapshot,
                    &parameters,
                    &cancellation,
                    ExecutionBudget::default(),
                )
                .unwrap()
            else {
                panic!("forced direct plan returned a batch");
            };
            assert_eq!(direct.rows, nested.rows, "direct hash: {sql}");

            let PhysicalQueryResult::Batch(batch) = runtime
                .execute_physical(
                    &physical,
                    reader.snapshot,
                    &parameters,
                    &cancellation,
                    ExecutionBudget::default(),
                )
                .unwrap()
            else {
                panic!("cost-selected hash plan did not return a batch");
            };
            assert_eq!(
                collect_batch_rows(batch, &cancellation),
                nested.rows,
                "batch hash: {sql}"
            );
        }

        let logical = runtime
            .prepare("SELECT c.name FROM customers c JOIN orders o ON c.id = o.customer_id")
            .unwrap();
        let physical = physicalize_with_statistics(&logical, &statistics).unwrap();
        let PhysicalQueryResult::Batch(mut over_budget) = runtime
            .execute_physical(
                &physical,
                reader.snapshot,
                &parameters,
                &cancellation,
                ExecutionBudget {
                    max_memory_bytes: 1,
                    target_batch_bytes: 1,
                    max_batch_rows: 1,
                },
            )
            .unwrap()
        else {
            panic!("hash plan did not select batch execution");
        };
        assert!(matches!(
            over_budget.next_batch(&cancellation),
            Err(ExecutionError::ResourceLimitExceeded)
        ));
        runtime.transactions().abort(reader).unwrap();
    }

    #[test]
    fn cost_selected_index_joins_conform_across_direct_and_batch_execution() {
        let directory = tempfile::tempdir().unwrap();
        let (runtime, statistics) = index_join_fixture(directory.path().join("index-joins.coh"));
        let reader = runtime
            .transactions()
            .begin(IsolationLevel::Snapshot)
            .unwrap();
        let parameters = Parameters::default();
        let cancellation = CancellationToken::default();
        for sql in [
            "SELECT r.lookup_key, d.label FROM requests r JOIN directory d ON r.lookup_key = d.lookup_key",
            "SELECT r.lookup_key, d.label FROM requests r LEFT JOIN directory d ON r.lookup_key = d.lookup_key",
            "SELECT r.lookup_key FROM requests r LEFT SEMI JOIN directory d ON r.lookup_key = d.lookup_key",
            "SELECT r.lookup_key FROM requests r LEFT ANTI JOIN directory d ON r.lookup_key = d.lookup_key",
        ] {
            assert_index_join_conformance(&runtime, &statistics, reader.snapshot, sql);
        }
        let inner_sql = "SELECT r.lookup_key, d.label FROM requests r \
                         JOIN directory d ON r.lookup_key = d.lookup_key";
        assert!(!matches!(
            physical_join_method(&runtime.prepare_physical(inner_sql).unwrap().root),
            Some(JoinMethod::Index { .. })
        ));
        for sql in [
            "SELECT r.lookup_key FROM requests r RIGHT JOIN directory d ON r.lookup_key = d.lookup_key",
            "SELECT r.lookup_key FROM requests r FULL JOIN directory d ON r.lookup_key = d.lookup_key",
        ] {
            assert!(!matches!(
                physical_join_method(
                    &runtime
                        .prepare_physical_with_statistics(sql, &statistics)
                        .unwrap()
                        .root
                ),
                Some(JoinMethod::Index { .. })
            ));
        }
        let physical = runtime
            .prepare_physical_with_statistics(inner_sql, &statistics)
            .unwrap();
        let PhysicalQueryResult::Batch(mut over_budget) = runtime
            .execute_physical(
                &physical,
                reader.snapshot,
                &parameters,
                &cancellation,
                ExecutionBudget {
                    max_memory_bytes: 1,
                    target_batch_bytes: 1,
                    max_batch_rows: 1,
                },
            )
            .unwrap()
        else {
            panic!("selected index join did not use batch execution");
        };
        assert!(matches!(
            over_budget.next_batch(&cancellation),
            Err(ExecutionError::ResourceLimitExceeded)
        ));
        drop(over_budget);
        let index_id = runtime.list_indexes().unwrap()[0].object_id;
        runtime.lock_indexes().unwrap().remove(&index_id);
        let mut direct_plan = physical;
        direct_plan.execution_mode = ExecutionMode::Direct;
        assert!(matches!(
            runtime.execute_physical(
                &direct_plan,
                reader.snapshot,
                &parameters,
                &cancellation,
                ExecutionBudget::default(),
            ),
            Err(RuntimeError::Execution(ExecutionError::Context(_)))
        ));
        runtime.transactions().abort(reader).unwrap();
    }

    fn index_join_fixture(
        path: impl AsRef<Path>,
    ) -> (TransactionalRuntime, KnownRuntimeStatistics) {
        let runtime = TransactionalRuntime::create(path).unwrap();
        runtime
            .create_table(
                "requests",
                vec![ColumnDefinition {
                    name: "lookup_key".into(),
                    logical_type: LogicalType::Int64,
                    nullable: true,
                }],
            )
            .unwrap();
        runtime
            .create_table(
                "directory",
                vec![
                    ColumnDefinition {
                        name: "lookup_key".into(),
                        logical_type: LogicalType::Int64,
                        nullable: false,
                    },
                    ColumnDefinition {
                        name: "label".into(),
                        logical_type: LogicalType::Text,
                        nullable: false,
                    },
                ],
            )
            .unwrap();
        runtime
            .create_index("directory_key_uq", "directory", "lookup_key", true)
            .unwrap();
        execute_write(
            &runtime,
            "INSERT INTO requests VALUES (1), (2), (9), (NULL)",
        )
        .unwrap();
        execute_write(
            &runtime,
            "INSERT INTO directory VALUES (1, 'one'), (2, 'two')",
        )
        .unwrap();
        let statistics = KnownRuntimeStatistics(
            runtime
                .list_tables()
                .unwrap()
                .into_iter()
                .map(|table| TableStatistics {
                    table_id: table.object_id,
                    schema_version: table.schema_version,
                    row_count: CardinalityEstimate::Known(if table.name == "requests" {
                        4
                    } else {
                        1_000
                    }),
                    average_row_bytes: Some(32),
                    columns: Vec::new(),
                })
                .collect(),
        );
        (runtime, statistics)
    }

    fn assert_index_join_conformance(
        runtime: &TransactionalRuntime,
        statistics: &KnownRuntimeStatistics,
        snapshot: Snapshot,
        sql: &str,
    ) {
        let parameters = Parameters::default();
        let cancellation = CancellationToken::default();
        let expected = runtime
            .execute(
                &runtime.prepare(sql).unwrap(),
                snapshot,
                &parameters,
                &cancellation,
            )
            .unwrap();
        let physical = runtime
            .prepare_physical_with_statistics(sql, statistics)
            .unwrap();
        assert!(matches!(
            physical_join_method(&physical.root),
            Some(JoinMethod::Index { .. })
        ));
        let mut direct_plan = physical.clone();
        direct_plan.execution_mode = ExecutionMode::Direct;
        let PhysicalQueryResult::Direct(direct) = runtime
            .execute_physical(
                &direct_plan,
                snapshot,
                &parameters,
                &cancellation,
                ExecutionBudget::default(),
            )
            .unwrap()
        else {
            panic!("forced index join did not use direct execution");
        };
        assert_eq!(direct.rows, expected.rows, "direct index join: {sql}");
        let PhysicalQueryResult::Batch(batch) = runtime
            .execute_physical(
                &physical,
                snapshot,
                &parameters,
                &cancellation,
                ExecutionBudget::default(),
            )
            .unwrap()
        else {
            panic!("selected index join did not use batch execution");
        };
        assert_eq!(
            collect_batch_rows(batch, &cancellation),
            expected.rows,
            "batch index join: {sql}"
        );
    }

    struct KnownRuntimeStatistics(Vec<TableStatistics>);

    impl StatisticsProvider for KnownRuntimeStatistics {
        fn table_statistics(
            &self,
            table_id: ObjectId,
            schema_version: u32,
        ) -> Option<TableStatistics> {
            self.0
                .iter()
                .find(|statistics| {
                    statistics.table_id == table_id && statistics.schema_version == schema_version
                })
                .cloned()
        }
    }

    fn physical_join_method(operator: &PhysicalOperator) -> Option<JoinMethod> {
        match operator {
            PhysicalOperator::Join { method, .. } => Some(*method),
            PhysicalOperator::Filter { input, .. }
            | PhysicalOperator::Project { input, .. }
            | PhysicalOperator::Distinct { input, .. }
            | PhysicalOperator::Aggregate { input, .. }
            | PhysicalOperator::Sort { input, .. }
            | PhysicalOperator::Limit { input, .. } => physical_join_method(input),
            _ => None,
        }
    }

    #[test]
    fn join_cancellation_stops_right_side_materialization() {
        let directory = tempfile::tempdir().unwrap();
        let runtime = join_runtime(directory.path().join("join-cancel.coh"));
        let plan = runtime
            .prepare(
                "SELECT c.name FROM customers c \
                 JOIN orders o ON c.id = o.customer_id",
            )
            .unwrap();
        let reader = runtime
            .transactions()
            .begin(IsolationLevel::Snapshot)
            .unwrap();
        let cancellation = CancellationToken::default();
        let parameters = Parameters::default();
        let mut result = runtime
            .execute_batch(
                &plan,
                reader.snapshot,
                &parameters,
                &cancellation,
                ExecutionBudget::default(),
            )
            .unwrap();
        cancellation.cancel();
        assert!(matches!(
            result.next_batch(&cancellation),
            Err(ExecutionError::Cancelled)
        ));
        runtime.transactions().abort(reader).unwrap();
    }

    #[test]
    fn casts_and_scalar_functions_conform_across_execution_families() {
        let directory = tempfile::tempdir().unwrap();
        let runtime =
            TransactionalRuntime::create(directory.path().join("expressions.coh")).unwrap();
        let plan = runtime
            .prepare(
                "SELECT CAST('42' AS INT64), CAST(-1 AS TEXT), LOWER('ÄBC'), \
                 UPPER('ab'), LENGTH('é'), ABS(-7), CAST(NULL AS UINT64)",
            )
            .unwrap();
        let reader = runtime
            .transactions()
            .begin(IsolationLevel::Snapshot)
            .unwrap();
        let parameters = Parameters::default();
        let cancellation = CancellationToken::default();
        let direct = runtime
            .execute(&plan, reader.snapshot, &parameters, &cancellation)
            .unwrap();
        assert_eq!(
            direct.rows,
            vec![ResultRow {
                values: vec![
                    ScalarValue::Int64(42),
                    ScalarValue::Text("-1".into()),
                    ScalarValue::Text("äbc".into()),
                    ScalarValue::Text("AB".into()),
                    ScalarValue::UInt64(2),
                    ScalarValue::Int64(7),
                    ScalarValue::Null,
                ],
            }]
        );
        let batch = runtime
            .execute_batch(
                &plan,
                reader.snapshot,
                &parameters,
                &cancellation,
                ExecutionBudget::default(),
            )
            .unwrap();
        assert_eq!(collect_batch_rows(batch, &cancellation), direct.rows);
        runtime.transactions().abort(reader).unwrap();
    }

    #[test]
    fn invalid_cast_and_abs_overflow_remain_runtime_errors() {
        let directory = tempfile::tempdir().unwrap();
        let runtime =
            TransactionalRuntime::create(directory.path().join("expression-errors.coh")).unwrap();
        let reader = runtime
            .transactions()
            .begin(IsolationLevel::Snapshot)
            .unwrap();
        let cancellation = CancellationToken::default();
        let invalid = runtime.prepare("SELECT CAST('x' AS INT64)").unwrap();
        assert!(matches!(
            runtime.execute(
                &invalid,
                reader.snapshot,
                &Parameters::default(),
                &cancellation
            ),
            Err(RuntimeError::Execution(ExecutionError::InvalidCast))
        ));
        let overflow = runtime.prepare("SELECT ABS($1)").unwrap();
        let parameters = Parameters::new(vec![ScalarValue::Int64(i64::MIN)]);
        assert!(matches!(
            runtime.execute(&overflow, reader.snapshot, &parameters, &cancellation),
            Err(RuntimeError::Execution(ExecutionError::NumericOverflow))
        ));
        let mut batch = runtime
            .execute_batch(
                &overflow,
                reader.snapshot,
                &parameters,
                &cancellation,
                ExecutionBudget::default(),
            )
            .unwrap();
        assert!(matches!(
            batch.next_batch(&cancellation),
            Err(ExecutionError::NumericOverflow)
        ));
        runtime.transactions().abort(reader).unwrap();
    }

    fn collect_batch_rows(
        mut result: BatchResult<'_>,
        cancellation: &CancellationToken,
    ) -> Vec<ResultRow> {
        let mut rows = Vec::new();
        while let Some(batch) = result.next_batch(cancellation).unwrap() {
            for row in 0..batch.row_count {
                rows.push(ResultRow {
                    values: batch
                        .columns
                        .iter()
                        .map(|column| column.value(row).unwrap().clone())
                        .collect(),
                });
            }
        }
        rows
    }

    fn expected_join_rows() -> Vec<ResultRow> {
        [("Ada", 10, 5), ("Ada", 11, 7), ("Lin", 12, 3)]
            .into_iter()
            .map(|(name, id, amount)| ResultRow {
                values: vec![
                    ScalarValue::Text(name.into()),
                    ScalarValue::Int64(id),
                    ScalarValue::Int64(amount),
                ],
            })
            .collect()
    }

    fn join_runtime(path: impl AsRef<Path>) -> TransactionalRuntime {
        let runtime = TransactionalRuntime::create(path).unwrap();
        let customers = runtime
            .create_table(
                "customers",
                vec![
                    ColumnDefinition {
                        name: "id".into(),
                        logical_type: LogicalType::Int64,
                        nullable: false,
                    },
                    ColumnDefinition {
                        name: "name".into(),
                        logical_type: LogicalType::Text,
                        nullable: false,
                    },
                ],
            )
            .unwrap();
        let orders = runtime
            .create_table(
                "orders",
                vec![
                    ColumnDefinition {
                        name: "id".into(),
                        logical_type: LogicalType::Int64,
                        nullable: false,
                    },
                    ColumnDefinition {
                        name: "customer_id".into(),
                        logical_type: LogicalType::Int64,
                        nullable: true,
                    },
                    ColumnDefinition {
                        name: "amount".into(),
                        logical_type: LogicalType::Int64,
                        nullable: false,
                    },
                ],
            )
            .unwrap();
        let discounts = runtime
            .create_table(
                "discounts",
                vec![
                    ColumnDefinition {
                        name: "order_id".into(),
                        logical_type: LogicalType::Int64,
                        nullable: false,
                    },
                    ColumnDefinition {
                        name: "label".into(),
                        logical_type: LogicalType::Text,
                        nullable: false,
                    },
                ],
            )
            .unwrap();
        populate_join_tables(&runtime, &customers, &orders, &discounts);
        runtime
    }

    fn populate_join_tables(
        runtime: &TransactionalRuntime,
        customers: &RuntimeTable,
        orders: &RuntimeTable,
        discounts: &RuntimeTable,
    ) {
        let writer = runtime
            .transactions()
            .begin(IsolationLevel::Snapshot)
            .unwrap();
        for (id, name) in [(1, "Ada"), (2, "Lin"), (4, "NoOrder")] {
            customers
                .insert(
                    writer,
                    RowMetadata::default(),
                    &[StoredValue::Int64(id), StoredValue::Text(name.into())],
                )
                .unwrap();
        }
        for values in [
            vec![
                StoredValue::Int64(10),
                StoredValue::Int64(1),
                StoredValue::Int64(5),
            ],
            vec![
                StoredValue::Int64(11),
                StoredValue::Int64(1),
                StoredValue::Int64(7),
            ],
            vec![
                StoredValue::Int64(12),
                StoredValue::Int64(2),
                StoredValue::Int64(3),
            ],
            vec![
                StoredValue::Int64(13),
                StoredValue::Null,
                StoredValue::Int64(9),
            ],
            vec![
                StoredValue::Int64(14),
                StoredValue::Int64(3),
                StoredValue::Int64(4),
            ],
        ] {
            orders
                .insert(writer, RowMetadata::default(), &values)
                .unwrap();
        }
        for (order_id, label) in [(10, "member"), (12, "seasonal"), (14, "orphan")] {
            discounts
                .insert(
                    writer,
                    RowMetadata::default(),
                    &[
                        StoredValue::Int64(order_id),
                        StoredValue::Text(label.into()),
                    ],
                )
                .unwrap();
        }
        runtime.transactions().commit(writer).unwrap();
    }

    #[test]
    fn aggregate_sum_overflow_fails_identically_in_direct_and_batch_execution() {
        let directory = tempfile::tempdir().unwrap();
        let runtime =
            TransactionalRuntime::create(directory.path().join("aggregate-overflow.coh")).unwrap();
        let table = runtime
            .create_table(
                "numbers",
                vec![ColumnDefinition {
                    name: "value".into(),
                    logical_type: LogicalType::Int64,
                    nullable: false,
                }],
            )
            .unwrap();
        let writer = runtime
            .transactions()
            .begin(IsolationLevel::Snapshot)
            .unwrap();
        for value in [i64::MAX, 1] {
            table
                .insert(writer, RowMetadata::default(), &[StoredValue::Int64(value)])
                .unwrap();
        }
        runtime.transactions().commit(writer).unwrap();
        let plan = runtime.prepare("SELECT SUM(value) FROM numbers").unwrap();
        let reader = runtime
            .transactions()
            .begin(IsolationLevel::Snapshot)
            .unwrap();
        let parameters = Parameters::default();
        let cancellation = CancellationToken::default();
        assert!(matches!(
            runtime.execute(&plan, reader.snapshot, &parameters, &cancellation),
            Err(RuntimeError::Execution(ExecutionError::NumericOverflow))
        ));
        let mut batch = runtime
            .execute_batch(
                &plan,
                reader.snapshot,
                &parameters,
                &cancellation,
                ExecutionBudget::default(),
            )
            .unwrap();
        assert!(matches!(
            batch.next_batch(&cancellation),
            Err(ExecutionError::NumericOverflow)
        ));
        runtime.transactions().abort(reader).unwrap();
    }

    #[test]
    fn transactional_dml_preserves_identity_returning_and_affected_counts() {
        let directory = tempfile::tempdir().unwrap();
        let runtime = TransactionalRuntime::create(directory.path().join("dml.coh")).unwrap();
        runtime
            .create_table(
                "documents",
                vec![
                    ColumnDefinition {
                        name: "id".into(),
                        logical_type: LogicalType::Int64,
                        nullable: false,
                    },
                    ColumnDefinition {
                        name: "body".into(),
                        logical_type: LogicalType::Text,
                        nullable: true,
                    },
                ],
            )
            .unwrap();
        let transaction = runtime
            .transactions()
            .begin(IsolationLevel::Snapshot)
            .unwrap();

        let insert = runtime
            .prepare("INSERT INTO documents VALUES (1, 'one'), (2, 'two') RETURNING id, body")
            .unwrap();
        let inserted = runtime
            .execute_in_transaction(
                &insert,
                transaction,
                &Parameters::default(),
                &CancellationToken::default(),
            )
            .unwrap();
        assert_eq!(inserted.rows_affected, 2);
        assert_eq!(inserted.rows.len(), 2);
        assert_eq!(inserted.rows[0].values[0], ScalarValue::Int64(1));
        assert_eq!(inserted.rows[1].values[1], ScalarValue::Text("two".into()));

        let update = runtime
            .prepare("UPDATE documents SET body = body || '!' WHERE id = 1 RETURNING body")
            .unwrap();
        let updated = runtime
            .execute_in_transaction(
                &update,
                transaction,
                &Parameters::default(),
                &CancellationToken::default(),
            )
            .unwrap();
        assert_eq!(updated.rows_affected, 1);
        assert_eq!(
            updated.rows,
            vec![ResultRow {
                values: vec![ScalarValue::Text("one!".into())],
            }]
        );

        let delete = runtime
            .prepare("DELETE FROM documents WHERE id = 2 RETURNING id")
            .unwrap();
        let deleted = runtime
            .execute_in_transaction(
                &delete,
                transaction,
                &Parameters::default(),
                &CancellationToken::default(),
            )
            .unwrap();
        assert_eq!(deleted.rows_affected, 1);
        assert_eq!(
            deleted.rows,
            vec![ResultRow {
                values: vec![ScalarValue::Int64(2)],
            }]
        );
        runtime.transactions().commit(transaction).unwrap();

        let reader = runtime
            .transactions()
            .begin(IsolationLevel::Snapshot)
            .unwrap();
        let select = runtime.prepare("SELECT id, body FROM documents").unwrap();
        let rows = runtime
            .execute(
                &select,
                reader.snapshot,
                &Parameters::default(),
                &CancellationToken::default(),
            )
            .unwrap();
        assert_eq!(
            rows.rows,
            vec![ResultRow {
                values: vec![ScalarValue::Int64(1), ScalarValue::Text("one!".into())],
            }]
        );
        runtime.transactions().abort(reader).unwrap();
    }

    #[test]
    fn explain_is_side_effect_free_and_analyze_reports_and_executes_dml() {
        let directory = tempfile::tempdir().unwrap();
        let runtime = TransactionalRuntime::create(directory.path().join("explain.coh")).unwrap();
        let table = runtime
            .create_table(
                "documents",
                vec![ColumnDefinition {
                    name: "id".into(),
                    logical_type: LogicalType::Int64,
                    nullable: false,
                }],
            )
            .unwrap();
        let writer = runtime
            .transactions()
            .begin(IsolationLevel::Snapshot)
            .unwrap();
        table
            .insert(writer, RowMetadata::default(), &[StoredValue::Int64(1)])
            .unwrap();
        runtime.transactions().commit(writer).unwrap();

        let reader = runtime
            .transactions()
            .begin(IsolationLevel::Snapshot)
            .unwrap();
        let plain = runtime
            .execute(
                &runtime
                    .prepare("EXPLAIN DELETE FROM documents WHERE id = 1")
                    .unwrap(),
                reader.snapshot,
                &Parameters::default(),
                &CancellationToken::default(),
            )
            .unwrap();
        assert_eq!(plain.columns[0].name.as_deref(), Some("section"));
        assert_eq!(plain.columns[1].name.as_deref(), Some("detail"));
        assert!(plain.rows.iter().any(|row| {
            row.values
                == vec![
                    ScalarValue::Text("plan".into()),
                    ScalarValue::Text("Delete table_id=1".into()),
                ]
        }));
        assert!(!plain
            .rows
            .iter()
            .any(|row| { row.values.first() == Some(&ScalarValue::Text("actual".into())) }));
        let visible = runtime
            .execute(
                &runtime.prepare("SELECT id FROM documents").unwrap(),
                reader.snapshot,
                &Parameters::default(),
                &CancellationToken::default(),
            )
            .unwrap();
        assert_eq!(visible.rows.len(), 1);
        runtime.transactions().abort(reader).unwrap();

        let transaction = runtime
            .transactions()
            .begin(IsolationLevel::Snapshot)
            .unwrap();
        let diagnostics = runtime
            .execute_in_transaction(
                &runtime
                    .prepare("EXPLAIN ANALYZE DELETE FROM documents WHERE id = 1")
                    .unwrap(),
                transaction,
                &Parameters::default(),
                &CancellationToken::default(),
            )
            .unwrap();
        assert_eq!(diagnostics.rows_affected, 0);
        assert!(diagnostics.rows.iter().any(|row| {
            matches!(
                row.values.as_slice(),
                [ScalarValue::Text(section), ScalarValue::Text(detail)]
                    if section == "actual"
                        && detail.starts_with("rows=0 rows_affected=1 elapsed_ns=")
            )
        }));
        runtime.transactions().commit(transaction).unwrap();

        let reader = runtime
            .transactions()
            .begin(IsolationLevel::Snapshot)
            .unwrap();
        let remaining = runtime
            .execute(
                &runtime.prepare("SELECT id FROM documents").unwrap(),
                reader.snapshot,
                &Parameters::default(),
                &CancellationToken::default(),
            )
            .unwrap();
        assert!(remaining.rows.is_empty());
        runtime.transactions().abort(reader).unwrap();
    }

    #[test]
    fn sql_hybrid_search_binds_costs_explains_and_requires_authorization() {
        let directory = tempfile::tempdir().unwrap();
        let runtime =
            TransactionalRuntime::create(directory.path().join("hybrid-plan.coh")).unwrap();
        let vector_type = VectorType::new(
            coheryn_vector::VectorElementType::F32,
            2,
            coheryn_vector::DistanceMetric::SquaredEuclidean,
            coheryn_vector::NormalizationPolicy::Unrestricted,
            coheryn_vector::VectorSpaceId::new([13; 32]).unwrap(),
        )
        .unwrap();
        let table = runtime
            .create_table(
                "documents",
                vec![
                    ColumnDefinition {
                        name: "body".into(),
                        logical_type: LogicalType::Text,
                        nullable: false,
                    },
                    ColumnDefinition {
                        name: "embedding".into(),
                        logical_type: LogicalType::Vector(vector_type),
                        nullable: false,
                    },
                ],
            )
            .unwrap();
        drop(table);
        let query = "SELECT body FROM documents SEARCH HYBRID (\
                     TEXT_COLUMN = body, VECTOR_COLUMN = embedding, TEXT_QUERY = 'alpha', \
                     VECTOR_QUERY = (0.1, 0.2), TEXT_WEIGHT = 0.4, VECTOR_WEIGHT = 0.6, \
                     CANDIDATE_DEPTH = 20, EF_SEARCH = 64, RANK_CONSTANT = 60) LIMIT 5";
        let physical = runtime.prepare_physical(query).unwrap();
        assert_eq!(physical.estimated_rows, CardinalityEstimate::Known(5));
        assert_eq!(physical.execution_mode, ExecutionMode::Batch);
        let PhysicalOperator::Project { input, .. } = &physical.root else {
            panic!("hybrid plan must project ranked source rows");
        };
        let PhysicalOperator::HybridSearch {
            request,
            method,
            strategy,
            evidence,
            ..
        } = input.as_ref()
        else {
            panic!("projection input must be hybrid retrieval");
        };
        assert_eq!(
            *method,
            coheryn_sql::HybridSearchMethod::WeightedReciprocalRank
        );
        assert_eq!(request.k, 5);
        assert_eq!(request.candidate_depth, 20);
        assert_eq!(*strategy, HybridCandidateStrategy::StructuredFirst);
        assert_eq!(evidence.authorization, None);
        assert_eq!(evidence.table_rows, CardinalityEstimate::Unknown);

        let reader = runtime
            .transactions()
            .begin(IsolationLevel::Snapshot)
            .unwrap();
        assert!(matches!(
            runtime.execute(
                &runtime.prepare(query).unwrap(),
                reader.snapshot,
                &Parameters::default(),
                &CancellationToken::default(),
            ),
            Err(RuntimeError::Execution(
                ExecutionError::MissingAuthorizationScope
            ))
        ));
        let explain = runtime
            .execute(
                &runtime.prepare(&format!("EXPLAIN {query}")).unwrap(),
                reader.snapshot,
                &Parameters::default(),
                &CancellationToken::default(),
            )
            .unwrap();
        runtime.transactions().abort(reader).unwrap();
        assert!(explain.rows.iter().any(|row| {
            matches!(
                row.values.as_slice(),
                [ScalarValue::Text(section), ScalarValue::Text(detail)]
                    if section == "plan"
                        && detail.contains("HybridSearch method=WeightedReciprocalRank")
                        && detail.contains("k=5 candidate_depth=20 ef_search=64")
                        && detail.contains("authorization=required")
            )
        }));
    }

    #[test]
    fn aborted_sql_insert_remains_invisible() {
        let directory = tempfile::tempdir().unwrap();
        let runtime = TransactionalRuntime::create(directory.path().join("dml-abort.coh")).unwrap();
        runtime
            .create_table(
                "events",
                vec![ColumnDefinition {
                    name: "id".into(),
                    logical_type: LogicalType::Int64,
                    nullable: false,
                }],
            )
            .unwrap();
        let writer = runtime
            .transactions()
            .begin(IsolationLevel::Snapshot)
            .unwrap();
        let insert = runtime.prepare("INSERT INTO events VALUES (7)").unwrap();
        assert_eq!(
            runtime
                .execute_in_transaction(
                    &insert,
                    writer,
                    &Parameters::default(),
                    &CancellationToken::default(),
                )
                .unwrap()
                .rows_affected,
            1
        );
        runtime.transactions().abort(writer).unwrap();

        let reader = runtime
            .transactions()
            .begin(IsolationLevel::Snapshot)
            .unwrap();
        let select = runtime.prepare("SELECT * FROM events").unwrap();
        assert!(runtime
            .execute(
                &select,
                reader.snapshot,
                &Parameters::default(),
                &CancellationToken::default(),
            )
            .unwrap()
            .rows
            .is_empty());
        runtime.transactions().abort(reader).unwrap();
    }

    #[test]
    fn failed_modifying_statement_requires_transaction_abort() {
        let directory = tempfile::tempdir().unwrap();
        let runtime =
            TransactionalRuntime::create(directory.path().join("dml-failure.coh")).unwrap();
        runtime
            .create_table(
                "events",
                vec![ColumnDefinition {
                    name: "id".into(),
                    logical_type: LogicalType::Int64,
                    nullable: false,
                }],
            )
            .unwrap();
        let transaction = runtime
            .transactions()
            .begin(IsolationLevel::Snapshot)
            .unwrap();
        let plan = runtime
            .prepare("INSERT INTO events VALUES ($1), ($2)")
            .unwrap();
        assert!(matches!(
            runtime.execute_in_transaction(
                &plan,
                transaction,
                &Parameters::new(vec![ScalarValue::Int64(1)]),
                &CancellationToken::default(),
            ),
            Err(RuntimeError::Execution(ExecutionError::MissingParameter(2)))
        ));
        assert_eq!(
            runtime.transactions().status(transaction.id).unwrap(),
            coheryn_mvcc::TransactionStatus::Failed
        );
        assert!(matches!(
            runtime.transactions().commit(transaction),
            Err(coheryn_mvcc::TransactionError::TransactionMustAbort(id)) if id == transaction.id
        ));
        runtime.transactions().abort(transaction).unwrap();
    }

    #[test]
    fn adaptive_batches_conform_to_direct_results_and_validity() {
        let directory = tempfile::tempdir().unwrap();
        let runtime = TransactionalRuntime::create(directory.path().join("batch.coh")).unwrap();
        let table = runtime
            .create_table(
                "events",
                vec![
                    ColumnDefinition {
                        name: "id".into(),
                        logical_type: LogicalType::Int64,
                        nullable: false,
                    },
                    ColumnDefinition {
                        name: "body".into(),
                        logical_type: LogicalType::Text,
                        nullable: true,
                    },
                ],
            )
            .unwrap();
        let writer = runtime
            .transactions()
            .begin(IsolationLevel::Snapshot)
            .unwrap();
        for (id, body) in [
            (1, StoredValue::Text("a".into())),
            (2, StoredValue::Null),
            (3, StoredValue::Text("a".into())),
            (4, StoredValue::Text("b".into())),
        ] {
            table
                .insert(
                    writer,
                    RowMetadata::default(),
                    &[StoredValue::Int64(id), body],
                )
                .unwrap();
        }
        runtime.transactions().commit(writer).unwrap();
        let plan = runtime
            .prepare("SELECT DISTINCT body FROM events WHERE id > $1 LIMIT 4")
            .unwrap();
        let reader = runtime
            .transactions()
            .begin(IsolationLevel::Snapshot)
            .unwrap();
        let parameters = Parameters::new(vec![ScalarValue::Int64(0)]);
        let cancellation = CancellationToken::default();
        let direct = runtime
            .execute(&plan, reader.snapshot, &parameters, &cancellation)
            .unwrap();
        let mut batched = runtime
            .execute_batch(
                &plan,
                reader.snapshot,
                &parameters,
                &cancellation,
                ExecutionBudget {
                    max_memory_bytes: 4096,
                    target_batch_bytes: 256,
                    max_batch_rows: 1,
                },
            )
            .unwrap();
        let mut rows = Vec::new();
        let mut validity = Vec::new();
        while let Some(batch) = batched.next_batch(&cancellation).unwrap() {
            assert_eq!(batch.row_count, 1);
            rows.push(ResultRow {
                values: vec![batch.columns[0].value(0).unwrap().clone()],
            });
            validity.push(batch.columns[0].is_valid(0).unwrap());
        }
        assert_eq!(rows, direct.rows);
        assert_eq!(validity, vec![true, false, true]);

        let mut governed = runtime
            .execute_batch(
                &plan,
                reader.snapshot,
                &parameters,
                &cancellation,
                ExecutionBudget {
                    max_memory_bytes: 110,
                    target_batch_bytes: 110,
                    max_batch_rows: 10,
                },
            )
            .unwrap();
        let mut distinct_rows = 0;
        while let Some(batch) = governed.next_batch(&cancellation).unwrap() {
            distinct_rows += batch.row_count;
        }
        assert_eq!(distinct_rows, 3);
        runtime.transactions().abort(reader).unwrap();
    }

    #[test]
    fn batch_execution_rejects_exhausted_memory_budget() {
        let directory = tempfile::tempdir().unwrap();
        let runtime =
            TransactionalRuntime::create(directory.path().join("batch-limit.coh")).unwrap();
        let plan = runtime.prepare("SELECT 'too large'").unwrap();
        let reader = runtime
            .transactions()
            .begin(IsolationLevel::Snapshot)
            .unwrap();
        let cancellation = CancellationToken::default();
        let parameters = Parameters::default();
        let mut result = runtime
            .execute_batch(
                &plan,
                reader.snapshot,
                &parameters,
                &cancellation,
                ExecutionBudget {
                    max_memory_bytes: 1,
                    target_batch_bytes: 1,
                    max_batch_rows: 1,
                },
            )
            .unwrap();
        assert!(matches!(
            result.next_batch(&cancellation),
            Err(ExecutionError::ResourceLimitExceeded)
        ));
        runtime.transactions().abort(reader).unwrap();
    }

    #[test]
    fn streaming_batch_result_can_exceed_total_working_budget() {
        let directory = tempfile::tempdir().unwrap();
        let runtime =
            TransactionalRuntime::create(directory.path().join("batch-stream.coh")).unwrap();
        let table = runtime
            .create_table(
                "events",
                vec![ColumnDefinition {
                    name: "id".into(),
                    logical_type: LogicalType::Int64,
                    nullable: false,
                }],
            )
            .unwrap();
        let writer = runtime
            .transactions()
            .begin(IsolationLevel::Snapshot)
            .unwrap();
        for id in 0..20 {
            table
                .insert(writer, RowMetadata::default(), &[StoredValue::Int64(id)])
                .unwrap();
        }
        runtime.transactions().commit(writer).unwrap();
        let plan = runtime
            .prepare("SELECT id + 1 FROM events WHERE id >= 0 LIMIT 20 OFFSET 0")
            .unwrap();
        let reader = runtime
            .transactions()
            .begin(IsolationLevel::Snapshot)
            .unwrap();
        let cancellation = CancellationToken::default();
        let parameters = Parameters::default();
        let mut result = runtime
            .execute_batch(
                &plan,
                reader.snapshot,
                &parameters,
                &cancellation,
                ExecutionBudget {
                    max_memory_bytes: 64,
                    target_batch_bytes: 64,
                    max_batch_rows: 20,
                },
            )
            .unwrap();
        let mut row_count = 0;
        while let Some(batch) = result.next_batch(&cancellation).unwrap() {
            assert_eq!(batch.row_count, 1);
            row_count += batch.row_count;
        }
        assert_eq!(row_count, 20);
        runtime.transactions().abort(reader).unwrap();
    }

    #[test]
    fn catalog_owned_vector_reference_commits_survives_maintenance_and_reopens() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("vector-runtime.coh");
        let runtime = TransactionalRuntime::create(&path).unwrap();
        let vector_type = VectorType::new(
            coheryn_vector::VectorElementType::F32,
            4_096,
            coheryn_vector::DistanceMetric::Cosine,
            coheryn_vector::NormalizationPolicy::Unrestricted,
            coheryn_vector::VectorSpaceId::new([6; 32]).unwrap(),
        )
        .unwrap();
        let expected = DenseVector::from_f32(&vec![0.125; 4_096]).unwrap();
        let published = runtime
            .create_vector_record(vector_type, [8; 32], expected.clone())
            .unwrap();
        assert!(published.pages.len() > 1);
        let table = runtime
            .create_table(
                "embeddings",
                vec![ColumnDefinition {
                    name: "value".into(),
                    logical_type: LogicalType::Vector(vector_type),
                    nullable: false,
                }],
            )
            .unwrap();
        let writer = runtime
            .transactions()
            .begin(IsolationLevel::Snapshot)
            .unwrap();
        table
            .insert(
                writer,
                RowMetadata::default(),
                &[StoredValue::Vector(published.reference)],
            )
            .unwrap();
        runtime.transactions().commit(writer).unwrap();
        runtime
            .maintain_catalog(MaintenanceOptions::default())
            .unwrap();
        drop(table);
        drop(runtime);

        let reopened = TransactionalRuntime::open(&path).unwrap();
        let record = reopened.open_vector_record(published.reference).unwrap();
        assert_eq!(record.vector(), &expected);
        assert_eq!(record.vector_type(), vector_type);
        let search = reopened
            .exact_vector_search(vector_type, &expected, 1)
            .unwrap();
        assert_eq!(search.records_scanned, 1);
        assert_eq!(search.pages_scanned, published.pages.len());
        assert_eq!(
            search.matches,
            vec![coheryn_vector::ScoredVector {
                reference: published.reference,
                distance: 0.0,
            }]
        );
        let catalog = reopened.system_catalog().unwrap().unwrap();
        assert_eq!(catalog.snapshot().vector_segments.len(), 1);
        assert!(published
            .pages
            .iter()
            .all(|page| catalog.protected_pages().contains(page)));
        let table = reopened.open_table("embeddings").unwrap();
        let reader = reopened
            .transactions()
            .begin(IsolationLevel::Snapshot)
            .unwrap();
        let rows = table.scan(reader.snapshot).unwrap();
        assert_eq!(
            rows[0].1.values,
            vec![StoredValue::Vector(published.reference)]
        );
        reopened.transactions().abort(reader).unwrap();
    }

    #[test]
    #[allow(clippy::too_many_lines)] // One end-to-end generation-retention lifecycle fixture.
    fn packed_vector_generations_compact_only_after_physical_references_retire() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("vector-pack.coh");
        let runtime = TransactionalRuntime::create(&path).unwrap();
        let vector_type = VectorType::new(
            coheryn_vector::VectorElementType::F32,
            2,
            coheryn_vector::DistanceMetric::SquaredEuclidean,
            coheryn_vector::NormalizationPolicy::Unrestricted,
            coheryn_vector::VectorSpaceId::new([7; 32]).unwrap(),
        )
        .unwrap();
        let first = runtime
            .create_vector_record(
                vector_type,
                [1; 32],
                DenseVector::from_f32(&[1.0, 0.0]).unwrap(),
            )
            .unwrap();
        let second = runtime
            .create_vector_record(
                vector_type,
                [2; 32],
                DenseVector::from_f32(&[0.0, 1.0]).unwrap(),
            )
            .unwrap();
        assert_eq!(first.reference.segment_id(), second.reference.segment_id());
        assert_ne!(first.reference.vector_id(), second.reference.vector_id());
        assert_eq!(
            runtime
                .system_catalog()
                .unwrap()
                .unwrap()
                .snapshot()
                .vector_segments
                .len(),
            1
        );

        let table = runtime
            .create_table(
                "packed_embeddings",
                vec![ColumnDefinition {
                    name: "value".into(),
                    logical_type: LogicalType::Vector(vector_type),
                    nullable: false,
                }],
            )
            .unwrap();
        let writer = runtime
            .transactions()
            .begin(IsolationLevel::Snapshot)
            .unwrap();
        let row_id = table
            .insert(
                writer,
                RowMetadata::default(),
                &[StoredValue::Vector(first.reference)],
            )
            .unwrap();
        runtime.transactions().commit(writer).unwrap();

        let replacement = runtime
            .replace_vector_record(
                first.reference,
                [3; 32],
                DenseVector::from_f32(&[2.0, 0.0]).unwrap(),
            )
            .unwrap();
        assert_eq!(
            replacement.reference.vector_id(),
            first.reference.vector_id()
        );
        assert_eq!(replacement.reference.generation(), 2);
        assert!(matches!(
            runtime.replace_vector_record(
                first.reference,
                [4; 32],
                DenseVector::from_f32(&[3.0, 0.0]).unwrap(),
            ),
            Err(RuntimeError::StaleVectorGeneration { .. })
        ));
        let report = runtime.compact_vector_segments().unwrap();
        assert_eq!(report.records_before, 3);
        assert_eq!(report.generations_reclaimed, 0);

        let writer = runtime
            .transactions()
            .begin(IsolationLevel::Snapshot)
            .unwrap();
        table
            .update(
                writer,
                row_id,
                RowMetadata::default(),
                &[StoredValue::Vector(replacement.reference)],
            )
            .unwrap();
        runtime.transactions().commit(writer).unwrap();
        let report = runtime.compact_vector_segments().unwrap();
        assert_eq!(report.generations_reclaimed, 0);

        runtime
            .vacuum(VacuumOptions {
                pages_per_table: 128,
                reclamation_page_budget: 128,
                recycle_wal: false,
            })
            .unwrap();
        let report = runtime.compact_vector_segments().unwrap();
        assert_eq!(report.segments_rewritten, 1);
        assert_eq!(report.generations_reclaimed, 1);
        assert!(matches!(
            runtime.open_vector_record(first.reference),
            Err(RuntimeError::VectorGenerationNotFound(reference)) if reference == first.reference
        ));
        assert_eq!(
            runtime
                .open_vector_record(replacement.reference)
                .unwrap()
                .reference(),
            replacement.reference
        );
        let search = runtime
            .exact_vector_search(vector_type, &DenseVector::from_f32(&[0.0, 0.0]).unwrap(), 2)
            .unwrap();
        assert_eq!(search.records_scanned, 2);
        drop(table);
        drop(runtime);

        let reopened = TransactionalRuntime::open(&path).unwrap();
        assert_eq!(
            reopened
                .open_vector_record(replacement.reference)
                .unwrap()
                .reference(),
            replacement.reference
        );
        assert_eq!(
            reopened
                .exact_vector_search(vector_type, &DenseVector::from_f32(&[0.0, 0.0]).unwrap(), 2,)
                .unwrap()
                .records_scanned,
            2
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)] // One end-to-end derived-index lifecycle fixture.
    fn hnsw_foundation_reopens_detects_staleness_and_quarantines_corruption() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("hnsw-foundation.coh");
        let runtime = TransactionalRuntime::create(&path).unwrap();
        let vector_type = VectorType::new(
            coheryn_vector::VectorElementType::F32,
            2,
            coheryn_vector::DistanceMetric::SquaredEuclidean,
            coheryn_vector::NormalizationPolicy::Unrestricted,
            coheryn_vector::VectorSpaceId::new([9; 32]).unwrap(),
        )
        .unwrap();
        for (source, values) in [
            ([1; 32], [0.0, 0.0]),
            ([2; 32], [1.0, 0.0]),
            ([3; 32], [0.0, 1.0]),
        ] {
            runtime
                .create_vector_record(vector_type, source, DenseVector::from_f32(&values).unwrap())
                .unwrap();
        }
        let query = DenseVector::from_f32(&[0.1, 0.1]).unwrap();
        let missing = runtime
            .search_vectors_with_hnsw_fallback(vector_type, &query, 2)
            .unwrap();
        assert_eq!(missing.fallback, Some(HnswFallbackReason::Missing));
        assert_eq!(missing.exact.as_ref().unwrap().records_scanned, 3);
        let segment_id = runtime
            .system_catalog()
            .unwrap()
            .unwrap()
            .snapshot()
            .vector_segments[0]
            .object_id
            .get();
        let parameters = HnswParameters::new(16, 100).unwrap();
        let first_build = runtime.build_hnsw_index(segment_id, parameters).unwrap();
        assert_eq!(first_build.node_count, 3);
        assert_eq!(first_build.build_generation, 1);
        assert_eq!(
            runtime
                .search_vectors_with_hnsw_fallback(vector_type, &query, 2)
                .unwrap()
                .fallback,
            None
        );
        drop(runtime);

        let runtime = TransactionalRuntime::open(&path).unwrap();
        let valid = runtime
            .search_vectors_with_hnsw_fallback(vector_type, &query, 2)
            .unwrap();
        assert_eq!(valid.fallback, None);
        assert!(valid.exact.is_none());
        assert_eq!(valid.hnsw.len(), 1);
        assert_eq!(valid.matches.len(), 2);
        {
            let mut catalog = runtime.lock_catalog().unwrap();
            catalog.as_mut().unwrap().hnsw_indexes[0].state = HnswIndexState::Failed;
        }
        assert_eq!(
            runtime
                .search_vectors_with_hnsw_fallback(vector_type, &query, 2)
                .unwrap()
                .fallback,
            Some(HnswFallbackReason::NonCurrent(HnswIndexState::Failed))
        );
        {
            let mut catalog = runtime.lock_catalog().unwrap();
            catalog.as_mut().unwrap().hnsw_indexes[0].state = HnswIndexState::Current;
        }
        runtime
            .create_vector_record(
                vector_type,
                [4; 32],
                DenseVector::from_f32(&[1.0, 1.0]).unwrap(),
            )
            .unwrap();
        assert_eq!(
            runtime
                .search_vectors_with_hnsw_fallback(vector_type, &query, 2)
                .unwrap()
                .fallback,
            Some(HnswFallbackReason::StaleSource)
        );
        let rebuilt = runtime.build_hnsw_index(segment_id, parameters).unwrap();
        assert_eq!(rebuilt.index_id, first_build.index_id);
        assert_eq!(rebuilt.build_generation, 2);
        assert_eq!(rebuilt.node_count, 4);

        let page = runtime.pool.pin(rebuilt.root).unwrap();
        let mut payload = {
            let read = page.read().unwrap();
            read.payload().unwrap().to_vec()
        };
        let last = payload.len() - 1;
        payload[last] ^= 0xff;
        page.write().unwrap().replace_payload(&payload).unwrap();
        let corrupt = runtime
            .search_vectors_with_hnsw_fallback(vector_type, &query, 2)
            .unwrap();
        assert_eq!(corrupt.fallback, Some(HnswFallbackReason::Corrupt));
        assert_eq!(corrupt.exact.as_ref().unwrap().records_scanned, 4);
        let integrity = runtime.deep_integrity_check().unwrap();
        assert_eq!(integrity.hnsw_indexes_checked, 0);
        assert_eq!(integrity.corrupt_hnsw_indexes, 1);
        let dropped = runtime.drop_hnsw_index(segment_id).unwrap();
        assert_eq!(dropped.index_id, rebuilt.index_id);
        assert_eq!(dropped.previous_root, rebuilt.root);
        assert!(dropped.pages_unowned > 0);
        let after_drop = runtime
            .search_vectors_with_hnsw_fallback(vector_type, &query, 2)
            .unwrap();
        assert_eq!(after_drop.fallback, Some(HnswFallbackReason::Missing));
        assert_eq!(after_drop.exact.as_ref().unwrap().records_scanned, 4);
    }

    #[test]
    #[allow(clippy::too_many_lines)] // One end-to-end durable full-text lifecycle fixture.
    fn full_text_reopens_falls_back_rebuilds_and_quarantines_corruption() {
        use coheryn_fulltext::{Bm25Parameters, SearchMode};

        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("full-text.coh");
        let runtime = TransactionalRuntime::create(&path).unwrap();
        let table = runtime
            .create_table(
                "documents",
                vec![ColumnDefinition {
                    name: "body".into(),
                    logical_type: LogicalType::Text,
                    nullable: false,
                }],
            )
            .unwrap();
        let writer = runtime
            .transactions()
            .begin(IsolationLevel::Snapshot)
            .unwrap();
        let mut row_ids = Vec::new();
        for body in ["rust storage engine", "secure search", "rust search"] {
            row_ids.push(
                table
                    .insert(
                        writer,
                        RowMetadata::default(),
                        &[StoredValue::Text(body.into())],
                    )
                    .unwrap(),
            );
        }
        runtime.transactions().commit(writer).unwrap();
        let field_id =
            FieldId::new(runtime.list_tables().unwrap()[0].columns[0].column_id.get()).unwrap();
        let authorized = CandidateSet::new(
            row_ids
                .iter()
                .map(|row_id| Candidate::new(*row_id, CandidateEvidence::BTREE))
                .collect(),
        )
        .unwrap()
        .authorize(31, |_| true)
        .unwrap();
        let query = FullTextQuery {
            field_id,
            text: "rust".into(),
            mode: SearchMode::Token,
            k: 10,
            bm25: Bm25Parameters::default(),
        };
        drop(table);

        let missing_reader = runtime
            .transactions()
            .begin(IsolationLevel::Snapshot)
            .unwrap();
        let missing_snapshot = missing_reader.snapshot;
        runtime.transactions().abort(missing_reader).unwrap();
        assert_eq!(
            runtime
                .search_full_text("documents", "body", missing_snapshot, &query, &authorized,)
                .unwrap()
                .fallback,
            Some(FullTextFallbackReason::Missing)
        );

        let first = runtime.build_full_text_index("documents", "body").unwrap();
        assert_eq!(first.build_generation, 1);
        assert_eq!(first.document_count, 3);
        assert!(first.page_count > 0);
        assert!(matches!(
            runtime.open_table("documents"),
            Err(RuntimeError::TableRequiresGovernedAccess(_))
        ));
        let reader = runtime
            .transactions()
            .begin(IsolationLevel::Snapshot)
            .unwrap();
        let current_snapshot = reader.snapshot;
        runtime.transactions().abort(reader).unwrap();
        let current = runtime
            .search_full_text("documents", "body", current_snapshot, &query, &authorized)
            .unwrap();
        assert_eq!(current.fallback, None);
        assert_eq!(
            current
                .search
                .top_k
                .iter()
                .map(|entry| entry.identity)
                .collect::<Vec<_>>(),
            vec![row_ids[2], row_ids[0]]
        );
        drop(runtime);

        let runtime = TransactionalRuntime::open(&path).unwrap();
        let reader = runtime
            .transactions()
            .begin(IsolationLevel::Snapshot)
            .unwrap();
        let reopened_snapshot = reader.snapshot;
        runtime.transactions().abort(reader).unwrap();
        assert_eq!(
            runtime
                .search_full_text("documents", "body", reopened_snapshot, &query, &authorized,)
                .unwrap()
                .fallback,
            None
        );

        execute_write(
            &runtime,
            "INSERT INTO documents (body) VALUES ('new rust document')",
        )
        .unwrap();
        let reader = runtime
            .transactions()
            .begin(IsolationLevel::Snapshot)
            .unwrap();
        let stale_snapshot = reader.snapshot;
        runtime.transactions().abort(reader).unwrap();
        let stale = runtime
            .search_full_text("documents", "body", stale_snapshot, &query, &authorized)
            .unwrap();
        assert_eq!(stale.fallback, Some(FullTextFallbackReason::StaleSource));
        assert_eq!(stale.search.authorized_documents, 3);

        let rebuilt = runtime.build_full_text_index("documents", "body").unwrap();
        assert_eq!(rebuilt.index_id, first.index_id);
        assert_eq!(rebuilt.build_generation, 2);
        assert_eq!(rebuilt.document_count, 4);
        let reader = runtime
            .transactions()
            .begin(IsolationLevel::Snapshot)
            .unwrap();
        let rebuilt_snapshot = reader.snapshot;
        runtime.transactions().abort(reader).unwrap();
        assert_eq!(
            runtime
                .search_full_text("documents", "body", rebuilt_snapshot, &query, &authorized,)
                .unwrap()
                .fallback,
            None
        );

        let page = runtime.pool.pin(rebuilt.root).unwrap();
        let mut payload = {
            let read = page.read().unwrap();
            read.payload().unwrap().to_vec()
        };
        payload[80] ^= 0xff;
        page.write().unwrap().replace_payload(&payload).unwrap();
        let corrupt = runtime
            .search_full_text("documents", "body", rebuilt_snapshot, &query, &authorized)
            .unwrap();
        assert_eq!(corrupt.fallback, Some(FullTextFallbackReason::Corrupt));
        assert_eq!(corrupt.search.authorized_documents, 3);
        let integrity = runtime.deep_integrity_check().unwrap();
        assert_eq!(integrity.full_text_indexes_checked, 0);
        assert_eq!(integrity.corrupt_full_text_indexes, 1);

        let dropped = runtime.drop_full_text_index("documents", "body").unwrap();
        assert_eq!(dropped.index_id, rebuilt.index_id);
        assert_eq!(dropped.previous_root, rebuilt.root);
        assert!(dropped.pages_unowned > 0);
        assert_eq!(
            runtime
                .search_full_text("documents", "body", rebuilt_snapshot, &query, &authorized,)
                .unwrap()
                .fallback,
            Some(FullTextFallbackReason::Missing)
        );
        runtime.drop_table("documents").unwrap();
    }

    #[test]
    #[allow(clippy::too_many_lines)] // One authorization-to-two-producer fusion fixture.
    fn hybrid_search_fuses_authorized_text_and_vectors_with_visible_fallback() {
        use coheryn_candidate::HYBRID_RRF_SCORE_CHANNEL;
        use coheryn_fulltext::{Bm25Parameters, SearchMode};

        let directory = tempfile::tempdir().unwrap();
        let runtime = TransactionalRuntime::create(directory.path().join("hybrid.coh")).unwrap();
        let vector_type = VectorType::new(
            coheryn_vector::VectorElementType::F32,
            2,
            coheryn_vector::DistanceMetric::SquaredEuclidean,
            coheryn_vector::NormalizationPolicy::Unrestricted,
            coheryn_vector::VectorSpaceId::new([12; 32]).unwrap(),
        )
        .unwrap();
        let references = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [5.0, 5.0]]
            .into_iter()
            .enumerate()
            .map(|(ordinal, values)| {
                let mut source = [0_u8; 32];
                source[0] = u8::try_from(ordinal + 1).unwrap();
                runtime
                    .create_vector_record(
                        vector_type,
                        source,
                        DenseVector::from_f32(&values).unwrap(),
                    )
                    .unwrap()
                    .reference
            })
            .collect::<Vec<_>>();
        let table = runtime
            .create_table(
                "hybrid_documents",
                vec![
                    ColumnDefinition {
                        name: "body".into(),
                        logical_type: LogicalType::Text,
                        nullable: false,
                    },
                    ColumnDefinition {
                        name: "embedding".into(),
                        logical_type: LogicalType::Vector(vector_type),
                        nullable: false,
                    },
                ],
            )
            .unwrap();
        let unrelated = runtime
            .create_table(
                "unrelated_events",
                vec![ColumnDefinition {
                    name: "id".into(),
                    logical_type: LogicalType::Int64,
                    nullable: false,
                }],
            )
            .unwrap();
        drop(unrelated);
        let writer = runtime
            .transactions()
            .begin(IsolationLevel::Snapshot)
            .unwrap();
        let mut row_ids = Vec::new();
        for (body, reference) in [
            ("alpha network", references[0]),
            ("alpha payment network", references[1]),
            ("unrelated", references[2]),
            ("alpha", references[3]),
        ] {
            row_ids.push(
                table
                    .insert(
                        writer,
                        RowMetadata::default(),
                        &[
                            StoredValue::Text(body.into()),
                            StoredValue::Vector(reference),
                        ],
                    )
                    .unwrap(),
            );
        }
        runtime.transactions().commit(writer).unwrap();
        drop(table);
        runtime
            .build_hnsw_index(
                references[0].segment_id(),
                HnswParameters::new(8, 32).unwrap(),
            )
            .unwrap();
        runtime
            .build_full_text_index("hybrid_documents", "body")
            .unwrap();
        let field_id = FieldId::new(
            runtime
                .list_tables()
                .unwrap()
                .iter()
                .find(|table| table.name == "hybrid_documents")
                .unwrap()
                .columns[0]
                .column_id
                .get(),
        )
        .unwrap();
        let text_query = FullTextQuery {
            field_id,
            text: "alpha".into(),
            mode: SearchMode::Token,
            k: 1,
            bm25: Bm25Parameters::default(),
        };
        let vector_query = DenseVector::from_f32(&[0.1, 0.1]).unwrap();
        let options = HybridSearchOptions {
            k: 3,
            candidate_depth: 4,
            ef_search: 64,
            text_weight: 0.4,
            vector_weight: 0.6,
            rank_constant: 60.0,
        };
        let source = CandidateSet::new(
            row_ids
                .iter()
                .map(|row_id| Candidate::new(*row_id, CandidateEvidence::BTREE))
                .collect(),
        )
        .unwrap();
        let all = source.authorize(41, |_| true).unwrap();
        let reader = runtime
            .transactions()
            .begin(IsolationLevel::Snapshot)
            .unwrap();
        let current_snapshot = reader.snapshot;
        runtime.transactions().abort(reader).unwrap();
        let accelerated = runtime
            .search_hybrid(
                "hybrid_documents",
                "body",
                "embedding",
                current_snapshot,
                &text_query,
                vector_type,
                &vector_query,
                &all,
                options,
            )
            .unwrap();
        assert_eq!(accelerated.authorization.policy_generation, 41);
        assert_eq!(accelerated.full_text.as_ref().unwrap().fallback, None);
        assert_eq!(accelerated.vector.as_ref().unwrap().fallback, None);
        assert_eq!(accelerated.fusion.sources.len(), 2);
        assert!(accelerated
            .fusion
            .top_k
            .iter()
            .all(|candidate| candidate.score(HYBRID_RRF_SCORE_CHANNEL).is_some()));
        assert!(accelerated
            .fusion
            .candidates
            .get(row_ids[0])
            .unwrap()
            .evidence
            .contains(
                CandidateEvidence::FULL_TEXT
                    .union(CandidateEvidence::HNSW)
                    .union(CandidateEvidence::SECURITY_POLICY)
            ));

        let subset = source
            .authorize(42, |candidate| candidate.identity != row_ids[3])
            .unwrap();
        let filtered = runtime
            .search_hybrid(
                "hybrid_documents",
                "body",
                "embedding",
                current_snapshot,
                &text_query,
                vector_type,
                &vector_query,
                &subset,
                options,
            )
            .unwrap();
        assert_eq!(filtered.authorization.candidates_authorized, 3);
        assert_eq!(
            filtered.vector.as_ref().unwrap().fallback,
            Some(HnswFallbackReason::FilteredScope)
        );
        assert_eq!(
            filtered
                .vector
                .as_ref()
                .unwrap()
                .exact
                .as_ref()
                .unwrap()
                .records_scanned,
            3
        );
        assert_eq!(
            filtered
                .full_text
                .as_ref()
                .unwrap()
                .search
                .authorized_documents,
            3
        );
        assert!(!filtered
            .fusion
            .candidates
            .entries()
            .iter()
            .any(|candidate| { candidate.identity == row_ids[3] }));

        execute_write(&runtime, "INSERT INTO unrelated_events (id) VALUES (1)").unwrap();
        let reader = runtime
            .transactions()
            .begin(IsolationLevel::Snapshot)
            .unwrap();
        let later_snapshot = reader.snapshot;
        runtime.transactions().abort(reader).unwrap();
        let stale = runtime
            .search_hybrid(
                "hybrid_documents",
                "body",
                "embedding",
                later_snapshot,
                &text_query,
                vector_type,
                &vector_query,
                &subset,
                options,
            )
            .unwrap();
        assert_eq!(
            stale.full_text.as_ref().unwrap().fallback,
            Some(FullTextFallbackReason::StaleSource)
        );
        assert!(stale.vector.is_some());

        let vector_only = runtime
            .search_hybrid(
                "hybrid_documents",
                "missing_text_column_is_not_read",
                "embedding",
                later_snapshot,
                &text_query,
                vector_type,
                &vector_query,
                &subset,
                HybridSearchOptions {
                    text_weight: 0.0,
                    vector_weight: 1.0,
                    ..options
                },
            )
            .unwrap();
        assert!(vector_only.full_text.is_none());
        assert_eq!(vector_only.fusion.sources.len(), 1);

        let sql_plan = runtime
            .prepare_authorized(
                "SELECT body FROM hybrid_documents SEARCH HYBRID (\
                 TEXT_COLUMN = body, VECTOR_COLUMN = embedding, TEXT_QUERY = 'alpha', \
                 VECTOR_QUERY = (0.1, 0.1), TEXT_WEIGHT = 0.4, VECTOR_WEIGHT = 0.6, \
                 CANDIDATE_DEPTH = 4, EF_SEARCH = 64, RANK_CONSTANT = 60) \
                 WHERE body <> 'unrelated' LIMIT 3",
                "hybrid_documents",
                &subset,
            )
            .unwrap();
        let sql_result = runtime
            .execute(
                &sql_plan,
                later_snapshot,
                &Parameters::default(),
                &CancellationToken::default(),
            )
            .unwrap();
        assert_eq!(sql_result.rows.len(), 2);
        assert!(sql_result
            .rows
            .iter()
            .all(|row| { row.values.as_slice() != [ScalarValue::Text("alpha".into())] }));
        let physical = physicalize(&sql_plan);
        assert_eq!(physical.execution_mode, ExecutionMode::Batch);
        let sql_parameters = Parameters::default();
        let sql_cancellation = CancellationToken::default();
        let PhysicalQueryResult::Batch(batch) = runtime
            .execute_physical(
                &physical,
                later_snapshot,
                &sql_parameters,
                &sql_cancellation,
                ExecutionBudget::default(),
            )
            .unwrap()
        else {
            panic!("hybrid physical plan must use governed batches");
        };
        assert_eq!(
            collect_batch_rows(batch, &sql_cancellation),
            sql_result.rows
        );

        let table_descriptor = runtime
            .list_tables()
            .unwrap()
            .into_iter()
            .find(|table| table.name == "hybrid_documents")
            .unwrap();
        let statistics = KnownRuntimeStatistics(vec![TableStatistics {
            table_id: table_descriptor.object_id,
            schema_version: table_descriptor.schema_version,
            row_count: CardinalityEstimate::Known(4),
            average_row_bytes: Some(64),
            columns: Vec::new(),
        }]);
        let semantic_sql = "SELECT body FROM hybrid_documents SEARCH HYBRID (\
                            TEXT_COLUMN = body, VECTOR_COLUMN = embedding, TEXT_QUERY = 'alpha', \
                            VECTOR_QUERY = (0.1, 0.1), TEXT_WEIGHT = 0.4, VECTOR_WEIGHT = 0.6, \
                            CANDIDATE_DEPTH = 4, EF_SEARCH = 64, RANK_CONSTANT = 60) LIMIT 3";
        let semantic_logical = runtime
            .prepare_authorized(semantic_sql, "hybrid_documents", &subset)
            .unwrap();
        let semantic_expected = runtime
            .execute(
                &semantic_logical,
                later_snapshot,
                &sql_parameters,
                &sql_cancellation,
            )
            .unwrap();
        let semantic_physical = runtime
            .prepare_physical_authorized_with_statistics(
                semantic_sql,
                "hybrid_documents",
                &subset,
                &statistics,
            )
            .unwrap();
        let PhysicalOperator::Project { input, .. } = &semantic_physical.root else {
            panic!("hybrid plan must retain projection");
        };
        let PhysicalOperator::HybridSearch {
            strategy, evidence, ..
        } = input.as_ref()
        else {
            panic!("projection must consume hybrid retrieval");
        };
        assert_eq!(*strategy, HybridCandidateStrategy::SemanticFirst);
        assert_eq!(evidence.authorization.unwrap().candidate_count, 3);
        assert_eq!(evidence.table_rows, CardinalityEstimate::Known(4));
        assert!(!evidence.structured_filter);
        assert!(render_physical_plan(&semantic_physical).iter().any(|row| {
            row.detail.contains("strategy=SemanticFirst")
                && row.detail.contains("authorization=certified")
                && row.detail.contains("table_rows=4 structured_filter=false")
        }));
        let mut semantic_direct = semantic_physical.clone();
        semantic_direct.execution_mode = ExecutionMode::Direct;
        let PhysicalQueryResult::Direct(direct) = runtime
            .execute_physical(
                &semantic_direct,
                later_snapshot,
                &sql_parameters,
                &sql_cancellation,
                ExecutionBudget::default(),
            )
            .unwrap()
        else {
            panic!("forced semantic-first plan must use direct execution");
        };
        assert_eq!(direct.rows, semantic_expected.rows);
        let PhysicalQueryResult::Batch(batch) = runtime
            .execute_physical(
                &semantic_physical,
                later_snapshot,
                &sql_parameters,
                &sql_cancellation,
                ExecutionBudget::default(),
            )
            .unwrap()
        else {
            panic!("semantic-first hybrid plan must use governed batches");
        };
        assert_eq!(
            collect_batch_rows(batch, &sql_cancellation),
            semantic_expected.rows
        );

        let structured_physical = runtime
            .prepare_physical_authorized_with_statistics(
                "SELECT body FROM hybrid_documents SEARCH HYBRID (\
                 TEXT_COLUMN = body, VECTOR_COLUMN = embedding, TEXT_QUERY = 'alpha', \
                 VECTOR_QUERY = (0.1, 0.1), TEXT_WEIGHT = 0.4, VECTOR_WEIGHT = 0.6, \
                 CANDIDATE_DEPTH = 4, EF_SEARCH = 64, RANK_CONSTANT = 60) \
                 WHERE body <> 'unrelated' LIMIT 3",
                "hybrid_documents",
                &subset,
                &statistics,
            )
            .unwrap();
        let PhysicalOperator::Project { input, .. } = &structured_physical.root else {
            panic!("hybrid plan must retain projection");
        };
        let PhysicalOperator::HybridSearch { strategy, .. } = input.as_ref() else {
            panic!("projection must consume hybrid retrieval");
        };
        assert_eq!(*strategy, HybridCandidateStrategy::StructuredFirst);
    }

    #[test]
    fn authorized_candidate_scope_executes_identically_across_sql_families() {
        let directory = tempfile::tempdir().unwrap();
        let runtime =
            TransactionalRuntime::create(directory.path().join("candidate-sql.coh")).unwrap();
        let table = runtime
            .create_table(
                "secured_rows",
                vec![ColumnDefinition {
                    name: "value".into(),
                    logical_type: LogicalType::Int64,
                    nullable: false,
                }],
            )
            .unwrap();
        let writer = runtime
            .transactions()
            .begin(IsolationLevel::Snapshot)
            .unwrap();
        let mut row_ids = Vec::new();
        for value in [10, 20, 30, 40] {
            row_ids.push(
                table
                    .insert(writer, RowMetadata::default(), &[StoredValue::Int64(value)])
                    .unwrap(),
            );
        }
        runtime.transactions().commit(writer).unwrap();

        let structured = CandidateSet::new(
            row_ids
                .iter()
                .map(|row_id| Candidate::new(*row_id, CandidateEvidence::BTREE))
                .collect(),
        )
        .unwrap();
        let authorized = structured
            .authorize(21, |candidate| {
                candidate.identity == row_ids[1] || candidate.identity == row_ids[3]
            })
            .unwrap();
        let plan = runtime
            .prepare_authorized(
                "SELECT value FROM secured_rows",
                "secured_rows",
                &authorized,
            )
            .unwrap();

        let reader = runtime
            .transactions()
            .begin(IsolationLevel::Snapshot)
            .unwrap();
        let cancellation = CancellationToken::default();
        let parameters = Parameters::default();
        let direct = runtime
            .execute(&plan, reader.snapshot, &parameters, &cancellation)
            .unwrap();
        let batch = runtime
            .execute_batch(
                &plan,
                reader.snapshot,
                &parameters,
                &cancellation,
                ExecutionBudget {
                    max_memory_bytes: 4096,
                    target_batch_bytes: 64,
                    max_batch_rows: 1,
                },
            )
            .unwrap();
        assert_eq!(collect_batch_rows(batch, &cancellation), direct.rows);
        assert_eq!(
            direct.rows,
            vec![
                ResultRow {
                    values: vec![ScalarValue::Int64(20)]
                },
                ResultRow {
                    values: vec![ScalarValue::Int64(40)]
                }
            ]
        );
        runtime.transactions().abort(reader).unwrap();
    }

    #[test]
    #[allow(clippy::too_many_lines)] // One authorization-to-retrieval ordering fixture.
    fn authorized_candidate_scope_filters_before_vector_scoring() {
        let directory = tempfile::tempdir().unwrap();
        let runtime =
            TransactionalRuntime::create(directory.path().join("candidates.coh")).unwrap();
        let vector_type = VectorType::new(
            coheryn_vector::VectorElementType::F32,
            2,
            coheryn_vector::DistanceMetric::SquaredEuclidean,
            coheryn_vector::NormalizationPolicy::Unrestricted,
            coheryn_vector::VectorSpaceId::new([10; 32]).unwrap(),
        )
        .unwrap();
        let mut references = Vec::new();
        for (source, values) in [
            ([1; 32], [0.0, 0.0]),
            ([2; 32], [1.0, 0.0]),
            ([3; 32], [0.0, 1.0]),
            ([4; 32], [1.0, 1.0]),
        ] {
            references.push(
                runtime
                    .create_vector_record(
                        vector_type,
                        source,
                        DenseVector::from_f32(&values).unwrap(),
                    )
                    .unwrap()
                    .reference,
            );
        }
        let table = runtime
            .create_table(
                "secured_embeddings",
                vec![ColumnDefinition {
                    name: "embedding".into(),
                    logical_type: LogicalType::Vector(vector_type),
                    nullable: false,
                }],
            )
            .unwrap();
        let writer = runtime
            .transactions()
            .begin(IsolationLevel::Snapshot)
            .unwrap();
        let mut row_ids = Vec::new();
        for reference in &references {
            row_ids.push(
                table
                    .insert(
                        writer,
                        RowMetadata::default(),
                        &[StoredValue::Vector(*reference)],
                    )
                    .unwrap(),
            );
        }
        runtime.transactions().commit(writer).unwrap();
        runtime
            .build_hnsw_index(
                references[0].segment_id(),
                HnswParameters::new(8, 32).unwrap(),
            )
            .unwrap();

        let structured = CandidateSet::new(
            row_ids
                .iter()
                .map(|row_id| Candidate::new(*row_id, CandidateEvidence::BTREE))
                .collect(),
        )
        .unwrap();
        let reader = runtime
            .transactions()
            .begin(IsolationLevel::Snapshot)
            .unwrap();
        let subset_rows = structured
            .authorize(11, |entry| {
                entry.identity == row_ids[0] || entry.identity == row_ids[2]
            })
            .unwrap();
        let subset = runtime
            .resolve_authorized_vector_candidates(
                "secured_embeddings",
                "embedding",
                reader.snapshot,
                &subset_rows,
            )
            .unwrap();
        assert_eq!(
            subset.identities().collect::<Vec<_>>(),
            vec![references[0], references[2]]
        );
        let query = DenseVector::from_f32(&[0.1, 0.1]).unwrap();
        let filtered = runtime
            .search_authorized_vectors(vector_type, &query, 2, 64, &subset)
            .unwrap();
        assert_eq!(filtered.fallback, Some(HnswFallbackReason::FilteredScope));
        assert!(filtered.hnsw.is_empty());
        assert_eq!(filtered.exact.as_ref().unwrap().records_scanned, 2);
        assert_eq!(filtered.authorization.unwrap().policy_generation, 11);
        assert!(filtered.matches.iter().all(|scored| subset
            .identities()
            .any(|reference| reference == scored.reference)));
        assert!(filtered
            .candidates
            .entries()
            .iter()
            .all(|candidate| candidate.evidence.contains(
                CandidateEvidence::BTREE
                    .union(CandidateEvidence::SECURITY_POLICY)
                    .union(CandidateEvidence::EXACT_VECTOR)
            ) && candidate.score(VECTOR_DISTANCE_CHANNEL).is_some()));

        let all_rows = structured.authorize(12, |_| true).unwrap();
        let all_vectors = runtime
            .resolve_authorized_vector_candidates(
                "secured_embeddings",
                "embedding",
                reader.snapshot,
                &all_rows,
            )
            .unwrap();
        let accelerated = runtime
            .search_authorized_vectors(vector_type, &query, 2, 64, &all_vectors)
            .unwrap();
        assert_eq!(accelerated.fallback, None);
        assert_eq!(accelerated.hnsw.len(), 1);
        assert!(accelerated.exact.is_none());
        assert_eq!(accelerated.authorization.unwrap().policy_generation, 12);
        runtime.transactions().abort(reader).unwrap();
    }

    #[test]
    fn table_ddl_rejects_active_transactions_and_duplicate_names() {
        let directory = tempfile::tempdir().unwrap();
        let runtime = TransactionalRuntime::create(directory.path().join("ddl.coh")).unwrap();
        let active = runtime
            .transactions()
            .begin(IsolationLevel::Snapshot)
            .unwrap();
        assert!(matches!(
            runtime.create_table(
                "events",
                vec![ColumnDefinition {
                    name: "id".into(),
                    logical_type: LogicalType::UInt64,
                    nullable: false,
                }]
            ),
            Err(RuntimeError::Transaction(_))
        ));
        runtime.transactions().abort(active).unwrap();
        let table = runtime
            .create_table(
                "Events",
                vec![ColumnDefinition {
                    name: "id".into(),
                    logical_type: LogicalType::UInt64,
                    nullable: false,
                }],
            )
            .unwrap();
        assert!(matches!(
            runtime.create_table(
                "events",
                vec![ColumnDefinition {
                    name: "other".into(),
                    logical_type: LogicalType::UInt64,
                    nullable: false,
                }]
            ),
            Err(RuntimeError::Catalog(CatalogError::DuplicateName(_)))
        ));
        assert_eq!(runtime.list_tables().unwrap().len(), 1);
        drop(table);
    }

    #[test]
    fn runtime_prepares_sql_with_precise_schema_dependencies() {
        let directory = tempfile::tempdir().unwrap();
        let runtime = TransactionalRuntime::create(directory.path().join("prepare.coh")).unwrap();
        let documents = runtime
            .create_table(
                "documents",
                vec![ColumnDefinition {
                    name: "body".into(),
                    logical_type: LogicalType::Text,
                    nullable: false,
                }],
            )
            .unwrap();
        drop(documents);
        let plan = runtime
            .prepare("SELECT body FROM documents WHERE body IS NOT NULL")
            .unwrap();
        assert_eq!(plan.output.len(), 1);
        let catalog = runtime.system_catalog().unwrap().unwrap();
        assert!(plan.is_compatible_with(catalog.snapshot()));
        drop(catalog);

        let unrelated = runtime
            .create_table(
                "unrelated",
                vec![ColumnDefinition {
                    name: "id".into(),
                    logical_type: LogicalType::UInt64,
                    nullable: false,
                }],
            )
            .unwrap();
        drop(unrelated);
        let catalog = runtime.system_catalog().unwrap().unwrap();
        assert!(plan.is_compatible_with(catalog.snapshot()));
        drop(catalog);

        runtime.drop_table("documents").unwrap();
        let catalog = runtime.system_catalog().unwrap().unwrap();
        assert!(!plan.is_compatible_with(catalog.snapshot()));
    }

    #[test]
    fn backup_restore_round_trip_preserves_committed_sql_state() {
        let directory = tempfile::tempdir().unwrap();
        let source = directory.path().join("source.coh");
        let bundle = directory.path().join("snapshot.backup");
        let destination = directory.path().join("restored.coh");
        let runtime = TransactionalRuntime::create(source).unwrap();
        execute_ddl(&runtime, "CREATE TABLE events (id INT64 NOT NULL)").unwrap();
        execute_write(&runtime, "INSERT INTO events (id) VALUES (41)").unwrap();

        let backup = runtime.backup(&bundle).unwrap();
        assert!(backup.checkpoint_lsn > 0);
        assert!(bundle.join("manifest.coh").is_file());
        assert!(bundle.join("database.coh").is_file());
        assert!(bundle.join("database.coh-wal").is_file());
        assert!(matches!(
            runtime.backup(&bundle),
            Err(RuntimeError::Backup(BackupError::DestinationExists(_)))
        ));
        drop(runtime);

        let restored = TransactionalRuntime::restore(&bundle, &destination).unwrap();
        assert_eq!(restored.checkpoint_lsn, backup.checkpoint_lsn);
        let runtime = TransactionalRuntime::open(&destination).unwrap();
        let plan = runtime.prepare("SELECT id FROM events").unwrap();
        let reader = runtime
            .transactions()
            .begin(IsolationLevel::Snapshot)
            .unwrap();
        let result = runtime
            .execute(
                &plan,
                reader.snapshot,
                &Parameters::default(),
                &CancellationToken::default(),
            )
            .unwrap();
        assert_eq!(result.rows.len(), 1);
        assert_eq!(result.rows[0].values, vec![ScalarValue::Int64(41)]);
        runtime.transactions().abort(reader).unwrap();
    }

    #[test]
    fn restore_rejects_checksum_corruption_without_publishing_destination() {
        let directory = tempfile::tempdir().unwrap();
        let source = directory.path().join("source.coh");
        let bundle = directory.path().join("snapshot.backup");
        let destination = directory.path().join("restored.coh");
        let runtime = TransactionalRuntime::create(source).unwrap();
        runtime.backup(&bundle).unwrap();
        drop(runtime);
        let database_copy = bundle.join("database.coh");
        let mut bytes = std::fs::read(&database_copy).unwrap();
        let last = bytes.len() - 1;
        bytes[last] ^= 0xff;
        std::fs::write(database_copy, bytes).unwrap();

        assert!(matches!(
            TransactionalRuntime::restore(&bundle, &destination),
            Err(RuntimeError::Backup(BackupError::InvalidBundle(_)))
        ));
        assert!(!destination.exists());
        assert!(!wal_path(&destination).exists());
    }

    #[test]
    fn governed_administration_analyzes_reindexes_vacuums_checks_and_reopens() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("admin.coh");
        let runtime = TransactionalRuntime::create(&path).unwrap();
        execute_ddl(
            &runtime,
            "CREATE TABLE events (id INT64 NOT NULL, label TEXT)",
        )
        .unwrap();
        execute_write(&runtime, "INSERT INTO events (id, label) VALUES (1, 'one')").unwrap();
        execute_write(&runtime, "INSERT INTO events (id, label) VALUES (2, NULL)").unwrap();
        execute_ddl(&runtime, "CREATE INDEX events_id ON events (id)").unwrap();

        let analyzed = runtime.analyze().unwrap();
        assert_eq!(analyzed.tables.len(), 1);
        assert_eq!(analyzed.tables[0].row_count, CardinalityEstimate::Known(2));
        assert_eq!(
            analyzed.tables[0].columns[0].distinct_count,
            CardinalityEstimate::Known(2)
        );
        assert_eq!(
            analyzed.tables[0].columns[1].null_count,
            CardinalityEstimate::Known(1)
        );
        assert_eq!(
            runtime
                .table_statistics(
                    analyzed.tables[0].table_id,
                    analyzed.tables[0].schema_version
                )
                .unwrap(),
            analyzed.tables[0]
        );

        let previous_root = runtime.list_indexes().unwrap()[0].root;
        let reindexed = runtime.reindex("events_id").unwrap();
        assert_eq!(reindexed.previous_root, previous_root);
        assert_ne!(reindexed.new_root, previous_root);
        assert_eq!(reindexed.rows_indexed, 2);

        execute_write(&runtime, "DELETE FROM events WHERE id = 1").unwrap();
        let vacuumed = runtime
            .vacuum(VacuumOptions {
                pages_per_table: 128,
                reclamation_page_budget: 1_024,
                recycle_wal: true,
            })
            .unwrap();
        assert_eq!(vacuumed.tables.len(), 1);
        assert!(vacuumed.tables[0].heap.versions_reclaimed >= 1);
        assert!(vacuumed.tables[0].index_entries_reclaimed >= 1);
        assert!(vacuumed.maintenance.wal_recycled);

        let integrity = runtime.deep_integrity_check().unwrap();
        assert_eq!(integrity.tables_checked, 1);
        assert_eq!(integrity.indexes_checked, 1);
        assert_eq!(integrity.index_entries_checked, 1);
        assert_eq!(
            integrity.checkpoint_lsn,
            vacuumed.maintenance.checkpoint_lsn.0
        );
        let checkpoint = runtime.checkpoint().unwrap();
        assert!(!checkpoint.wal_recycled);
        drop(runtime);

        let reopened = TransactionalRuntime::open(path).unwrap();
        let table = reopened.list_tables().unwrap().remove(0);
        assert_eq!(
            reopened
                .table_statistics(table.object_id, table.schema_version)
                .unwrap()
                .row_count,
            CardinalityEstimate::Known(2)
        );
        let integrity = reopened.deep_integrity_check().unwrap();
        assert_eq!(integrity.tables_checked, 1);
        assert_eq!(integrity.index_entries_checked, 1);
        assert_eq!(integrity.checkpoint_lsn, checkpoint.checkpoint_lsn.0);
    }

    #[test]
    fn sql_administration_uses_governed_autocommit_boundaries() {
        let directory = tempfile::tempdir().unwrap();
        let runtime = TransactionalRuntime::create(directory.path().join("sql-admin.coh")).unwrap();
        execute_ddl(&runtime, "CREATE TABLE events (id INT64 NOT NULL)").unwrap();
        execute_write(&runtime, "INSERT INTO events (id) VALUES (1)").unwrap();
        execute_ddl(&runtime, "CREATE INDEX events_id ON events (id)").unwrap();

        for sql in [
            "ANALYZE",
            "REINDEX events_id",
            "INTEGRITY CHECK",
            "CHECKPOINT",
        ] {
            let result = execute_ddl(&runtime, sql).unwrap();
            assert!(result.rows.is_empty(), "{sql}");
            assert_eq!(result.rows_affected, 0, "{sql}");
        }
        execute_write(&runtime, "DELETE FROM events WHERE id = 1").unwrap();
        execute_ddl(&runtime, "VACUUM").unwrap();

        let plan = runtime.prepare("ANALYZE").unwrap();
        let transaction = runtime
            .transactions()
            .begin(IsolationLevel::Snapshot)
            .unwrap();
        assert!(matches!(
            runtime.execute_in_transaction(
                &plan,
                transaction,
                &Parameters::default(),
                &CancellationToken::default(),
            ),
            Err(RuntimeError::Execution(
                ExecutionError::AdministrationInTransaction
            ))
        ));
        runtime.transactions().abort(transaction).unwrap();

        let stale = runtime.prepare("REINDEX events_id").unwrap();
        runtime.drop_index("events_id").unwrap();
        runtime
            .create_index("events_id", "events", "id", false)
            .unwrap();
        let boundary = runtime
            .transactions()
            .begin(IsolationLevel::Snapshot)
            .unwrap();
        let snapshot = boundary.snapshot;
        runtime.transactions().commit(boundary).unwrap();
        assert!(matches!(
            runtime.execute(
                &stale,
                snapshot,
                &Parameters::default(),
                &CancellationToken::default(),
            ),
            Err(RuntimeError::Execution(ExecutionError::Context(_)))
        ));
    }
}
