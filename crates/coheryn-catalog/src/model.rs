use super::{validate_objects, CatalogError, ObjectId, ObjectKind, OwnedObject};
use coheryn_page::PageId;
use coheryn_vector::VectorType;
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};

/// Stable nonzero column identity. IDs are never reused within a database.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct ColumnId(u64);

impl ColumnId {
    /// Creates a nonzero column identity.
    pub const fn new(value: u64) -> Option<Self> {
        if value == 0 {
            None
        } else {
            Some(Self(value))
        }
    }

    /// Returns the persistent integer representation.
    pub const fn get(self) -> u64 {
        self.0
    }
}

/// Logical scalar types accepted by the initial relational catalog.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LogicalType {
    /// Boolean value.
    Boolean,
    /// Signed 64-bit integer.
    Int64,
    /// Unsigned 64-bit integer.
    UInt64,
    /// IEEE-754 binary64 value.
    Float64,
    /// UTF-8 text value.
    Text,
    /// Arbitrary bytes.
    Blob,
    /// Parameterized dense vector stored in an authoritative vector segment.
    Vector(VectorType),
}

impl LogicalType {
    /// Returns the stable catalog type tag.
    pub const fn persistent_tag(self) -> u16 {
        match self {
            Self::Boolean => 1,
            Self::Int64 => 2,
            Self::UInt64 => 3,
            Self::Float64 => 4,
            Self::Text => 5,
            Self::Blob => 6,
            Self::Vector(_) => 7,
        }
    }
}

impl TryFrom<u16> for LogicalType {
    type Error = CatalogError;

    fn try_from(value: u16) -> Result<Self, Self::Error> {
        match value {
            1 => Ok(Self::Boolean),
            2 => Ok(Self::Int64),
            3 => Ok(Self::UInt64),
            4 => Ok(Self::Float64),
            5 => Ok(Self::Text),
            6 => Ok(Self::Blob),
            _ => Err(CatalogError::InvalidLogicalType(value)),
        }
    }
}

/// One stable column in a versioned table schema.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ColumnDescriptor {
    /// Never-reused column identity.
    pub column_id: ColumnId,
    /// Zero-based physical/logical position in the row schema.
    pub ordinal: u32,
    /// Authored catalog name.
    pub name: String,
    /// Persisted logical scalar type.
    pub logical_type: LogicalType,
    /// Whether SQL NULL is accepted.
    pub nullable: bool,
}

/// One catalog-backed table schema and its stable row-directory root.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TableDescriptor {
    /// Identity shared with the table ownership descriptor.
    pub object_id: ObjectId,
    /// Monotonic schema version, beginning at one.
    pub schema_version: u32,
    /// Authored table name.
    pub name: String,
    /// Stable row-directory root used to reconstruct heap ownership.
    pub row_directory_root: PageId,
    /// Columns in contiguous ordinal order.
    pub columns: Vec<ColumnDescriptor>,
}

/// One persistent secondary-index definition.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct IndexDescriptor {
    /// Identity shared with the index ownership descriptor.
    pub object_id: ObjectId,
    /// Owning table identity.
    pub table_id: ObjectId,
    /// Authored index name.
    pub name: String,
    /// Stable B+Tree root.
    pub root: PageId,
    /// Whether duplicate key tuples are forbidden.
    pub unique: bool,
    /// Ordered key columns, all belonging to `table_id`.
    pub column_ids: Vec<ColumnId>,
}

/// Exact collected statistics for one stable catalog column.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ColumnStatisticsDescriptor {
    /// Column identity within the owning table schema.
    pub column_id: ColumnId,
    /// Visible SQL NULL values observed by ANALYZE.
    pub null_count: u64,
    /// Distinct visible non-NULL values observed by ANALYZE.
    pub distinct_count: u64,
}

/// Exact collected statistics bound to one table schema version.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TableStatisticsDescriptor {
    /// Stable table identity.
    pub table_id: ObjectId,
    /// Exact schema version observed by ANALYZE.
    pub schema_version: u32,
    /// Visible row count.
    pub row_count: u64,
    /// Average encoded row width, absent for an empty table.
    pub average_row_bytes: Option<u64>,
    /// Per-column statistics in table ordinal order.
    pub columns: Vec<ColumnStatisticsDescriptor>,
}

/// One catalog-owned authoritative vector segment.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct VectorSegmentDescriptor {
    /// Identity shared with the physical ownership descriptor and references.
    pub object_id: ObjectId,
    /// First page of the immutable segment chain.
    pub root: PageId,
    /// Complete type and semantic-space contract for every contained record.
    pub vector_type: VectorType,
}

/// Durable lifecycle state of one derived HNSW graph.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum HnswIndexState {
    /// Graph construction has not published a queryable generation.
    Building = 1,
    /// Graph is eligible when its source binding remains current.
    Current = 2,
    /// Graph is known to lag its authoritative source.
    Stale = 3,
    /// A background repair/rebuild is in progress.
    Recovering = 4,
    /// Construction or validation failed; exact fallback is required.
    Failed = 5,
}

impl TryFrom<u8> for HnswIndexState {
    type Error = CatalogError;

    fn try_from(value: u8) -> Result<Self, Self::Error> {
        match value {
            1 => Ok(Self::Building),
            2 => Ok(Self::Current),
            3 => Ok(Self::Stale),
            4 => Ok(Self::Recovering),
            5 => Ok(Self::Failed),
            _ => Err(CatalogError::InvalidDescriptor("invalid HNSW state")),
        }
    }
}

/// One catalog-owned rebuildable HNSW graph.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HnswIndexDescriptor {
    /// Identity shared with graph ownership metadata.
    pub object_id: ObjectId,
    /// Authoritative vector segment indexed by this graph.
    pub segment_id: ObjectId,
    /// First page of the immutable graph chain.
    pub root: PageId,
    /// Exact authoritative segment root observed by the build.
    pub source_root: PageId,
    /// Complete semantic vector contract observed by the build.
    pub vector_type: VectorType,
    /// Maximum base-layer neighbor count.
    pub m: u16,
    /// Construction candidate breadth.
    pub ef_construction: u32,
    /// Nonzero immutable build generation.
    pub build_generation: u64,
    /// Greatest incorporated commit sequence; zero for whole-segment builds.
    pub applied_commit_sequence: u64,
    /// Explicit persisted lifecycle state.
    pub state: HnswIndexState,
}

/// Persistent lifecycle state for one rebuildable full-text index.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum FullTextIndexState {
    /// Immutable segment is current for its exact source boundary.
    Current = 1,
    /// Source advanced and authoritative fallback is required.
    Stale = 2,
    /// Validation failed and authoritative fallback is required.
    Failed = 3,
}

impl TryFrom<u8> for FullTextIndexState {
    type Error = CatalogError;

    fn try_from(value: u8) -> Result<Self, Self::Error> {
        match value {
            1 => Ok(Self::Current),
            2 => Ok(Self::Stale),
            3 => Ok(Self::Failed),
            _ => Err(CatalogError::InvalidDescriptor("invalid full-text state")),
        }
    }
}

/// One catalog-owned rebuildable full-text segment.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FullTextIndexDescriptor {
    /// Identity shared with segment ownership metadata.
    pub object_id: ObjectId,
    /// Authoritative source table.
    pub table_id: ObjectId,
    /// Stable indexed text column.
    pub column_id: ColumnId,
    /// First immutable full-text page.
    pub root: PageId,
    /// Exact source schema version observed during build.
    pub schema_version: u32,
    /// Stable tokenizer semantic version.
    pub tokenizer_version: coheryn_fulltext::TokenizerVersion,
    /// Nonzero immutable build generation.
    pub build_generation: u64,
    /// Serializable source snapshot boundary.
    pub applied_commit_sequence: u64,
    /// Explicit derived-index state.
    pub state: FullTextIndexState,
}

/// Stable SHA-256 digest identifying model artifacts and prompt content.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct ContentHash([u8; 32]);

impl ContentHash {
    /// Accepts a nonzero externally computed SHA-256 digest.
    pub const fn new(bytes: [u8; 32]) -> Option<Self> {
        let mut index = 0;
        while index < bytes.len() {
            if bytes[index] != 0 {
                return Some(Self(bytes));
            }
            index += 1;
        }
        None
    }

    /// Computes the stable SHA-256 digest of canonical bytes.
    pub fn sha256(bytes: &[u8]) -> Self {
        let digest: [u8; 32] = Sha256::digest(bytes).into();
        Self(digest)
    }

    /// Returns the persistent digest bytes.
    pub const fn bytes(self) -> [u8; 32] {
        self.0
    }
}

/// Runtime family selected by one provider catalog object.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum ModelProviderKind {
    /// ONNX Runtime-compatible local inference.
    Onnx = 1,
    /// llama.cpp-compatible local inference.
    LlamaCpp = 2,
    /// OpenAI-compatible HTTP inference.
    OpenAiCompatibleHttp = 3,
    /// Application-defined HTTP inference.
    CustomHttp = 4,
    /// Apple Core ML inference.
    CoreMl = 5,
    /// `OpenVINO` inference.
    OpenVino = 6,
}

impl TryFrom<u8> for ModelProviderKind {
    type Error = CatalogError;

    fn try_from(value: u8) -> Result<Self, Self::Error> {
        match value {
            1 => Ok(Self::Onnx),
            2 => Ok(Self::LlamaCpp),
            3 => Ok(Self::OpenAiCompatibleHttp),
            4 => Ok(Self::CustomHttp),
            5 => Ok(Self::CoreMl),
            6 => Ok(Self::OpenVino),
            _ => Err(CatalogError::InvalidDescriptor(
                "invalid model provider kind",
            )),
        }
    }
}

/// Durable non-secret provider identity and connection boundary.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ModelProviderDescriptor {
    /// Never-reused catalog identity.
    pub object_id: ObjectId,
    /// Provider name under deterministic unquoted lookup semantics.
    pub name: String,
    /// Runtime adapter family.
    pub kind: ModelProviderKind,
    /// Optional local location or remote base endpoint without credentials.
    pub endpoint: Option<String>,
    /// Opaque reference resolved outside the database catalog.
    pub secret_reference: Option<String>,
}

/// Semantic role of one versioned model object.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum ModelKind {
    /// Dense embedding production.
    Embedding = 1,
    /// Generative text or multimodal inference.
    Generative = 2,
    /// Candidate reranking.
    Reranker = 3,
    /// Classification or scoring.
    Classifier = 4,
}

impl TryFrom<u8> for ModelKind {
    type Error = CatalogError;

    fn try_from(value: u8) -> Result<Self, Self::Error> {
        match value {
            1 => Ok(Self::Embedding),
            2 => Ok(Self::Generative),
            3 => Ok(Self::Reranker),
            4 => Ok(Self::Classifier),
            _ => Err(CatalogError::InvalidDescriptor("invalid model kind")),
        }
    }
}

/// One immutable model version independent of its physical location.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ModelDescriptor {
    /// Never-reused catalog identity for this exact model version.
    pub object_id: ObjectId,
    /// Logical model family name.
    pub name: String,
    /// Semantic model role.
    pub kind: ModelKind,
    /// Authored immutable version label.
    pub version: String,
    /// SHA-256 identity of the exact model artifact or remote contract.
    pub artifact_hash: ContentHash,
    /// Provider object used to execute this model.
    pub provider_id: ObjectId,
    /// External location, embedded artifact key, or remote model identifier.
    pub location: String,
    /// Canonical provider-neutral input schema descriptor.
    pub input_schema: String,
    /// Canonical provider-neutral output schema descriptor.
    pub output_schema: String,
    /// Required dense output dimensions for embedding models.
    pub embedding_dimensions: Option<u32>,
    /// Semantic vector space produced by embedding models.
    pub vector_space_id: Option<coheryn_vector::VectorSpaceId>,
    /// Optional SPDX-style model license identifier.
    pub license_identifier: Option<String>,
}

/// One immutable versioned prompt and its exact content identity.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PromptDescriptor {
    /// Never-reused catalog identity for this exact prompt version.
    pub object_id: ObjectId,
    /// Logical prompt family name.
    pub name: String,
    /// Authored immutable version label.
    pub version: String,
    /// Exact UTF-8 prompt template.
    pub content: String,
    /// SHA-256 of the exact prompt content bytes.
    pub content_hash: ContentHash,
    /// Unique authored template input names in deterministic order.
    pub input_variables: Vec<String>,
    /// Canonical provider-neutral expected output schema.
    pub expected_output_schema: String,
}

/// Lifecycle state of one AI-generated value binding.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum GeneratedValueState {
    /// Durable generation intent exists but execution has not started.
    Pending = 1,
    /// Immediate or background execution is in progress.
    Running = 2,
    /// Materialized output matches every recorded dependency.
    Current = 3,
    /// At least one authoritative source identity changed.
    StaleSource = 4,
    /// The selected model policy moved away from this exact model version.
    StaleModel = 5,
    /// The selected prompt policy moved away from this exact prompt version.
    StalePrompt = 6,
    /// Generation failed but policy permits another attempt.
    FailedRetryable = 7,
    /// Generation failed permanently under the current policy.
    Failed = 8,
    /// Materialized output failed validation and must not be served normally.
    Quarantined = 9,
    /// A later generated-value identity replaced this record.
    Superseded = 10,
}

impl TryFrom<u8> for GeneratedValueState {
    type Error = CatalogError;

    fn try_from(value: u8) -> Result<Self, Self::Error> {
        match value {
            1 => Ok(Self::Pending),
            2 => Ok(Self::Running),
            3 => Ok(Self::Current),
            4 => Ok(Self::StaleSource),
            5 => Ok(Self::StaleModel),
            6 => Ok(Self::StalePrompt),
            7 => Ok(Self::FailedRetryable),
            8 => Ok(Self::Failed),
            9 => Ok(Self::Quarantined),
            10 => Ok(Self::Superseded),
            _ => Err(CatalogError::InvalidDescriptor(
                "invalid generated-value state",
            )),
        }
    }
}

/// Validation outcome attached to one generated output.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum GeneratedValueValidation {
    /// No materialized output has completed validation.
    Pending = 1,
    /// Output passed the configured validator.
    Valid = 2,
    /// Output failed validation.
    Invalid = 3,
    /// No validator was configured for this output.
    NotRequired = 4,
}

impl TryFrom<u8> for GeneratedValueValidation {
    type Error = CatalogError;

    fn try_from(value: u8) -> Result<Self, Self::Error> {
        match value {
            1 => Ok(Self::Pending),
            2 => Ok(Self::Valid),
            3 => Ok(Self::Invalid),
            4 => Ok(Self::NotRequired),
            _ => Err(CatalogError::InvalidDescriptor(
                "invalid generated-value validation state",
            )),
        }
    }
}

/// Exact authoritative source observed by a generated-value computation.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct GeneratedValueSource {
    /// Source table identity.
    pub table_id: ObjectId,
    /// Stable source row identity.
    pub row_id: u64,
    /// Stable source column identity.
    pub column_id: ColumnId,
    /// Monotonic application/source version observed by inference.
    pub source_version: u64,
    /// SHA-256 of the canonical source bytes at that version.
    pub source_hash: ContentHash,
}

/// Durable dependency and lifecycle metadata for one generated output location.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GeneratedValueDescriptor {
    /// Never-reused identity for this generation lineage entry.
    pub object_id: ObjectId,
    /// Table containing the application-owned materialized output.
    pub output_table_id: ObjectId,
    /// Stable output row identity.
    pub output_row_id: u64,
    /// Stable output column identity.
    pub output_column_id: ColumnId,
    /// Canonically ordered nonempty source dependency set.
    pub sources: Vec<GeneratedValueSource>,
    /// Exact immutable model-version object.
    pub model_id: ObjectId,
    /// Exact immutable prompt-version object, when prompt-mediated.
    pub prompt_id: Option<ObjectId>,
    /// SHA-256 of canonical inference parameters.
    pub parameters_hash: ContentHash,
    /// Current generated-value lifecycle state.
    pub state: GeneratedValueState,
    /// Output validation outcome.
    pub validation: GeneratedValueValidation,
    /// SHA-256 of canonical materialized output bytes, when present.
    pub value_hash: Option<ContentHash>,
    /// Nonzero UTC Unix timestamp in microseconds, when materialized.
    pub generated_at_unix_micros: Option<u64>,
}

/// Physical roots of the singleton transactional inference job queue.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct InferenceJobQueueDescriptor {
    /// Page-free AI catalog identity for the queue contract.
    pub object_id: ObjectId,
    /// Distinct physical ownership identity for queue and index pages.
    pub storage_id: ObjectId,
    /// Stable transactional-heap row-directory root.
    pub heap_root: PageId,
    /// Stable idempotency B+Tree root.
    pub idempotency_index_root: PageId,
}

/// Durable AI catalog object. AI metadata owns no database pages in M5A.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum AiCatalogObject {
    /// Provider adapter identity and non-secret configuration.
    Provider(ModelProviderDescriptor),
    /// Exact immutable model version.
    Model(ModelDescriptor),
    /// Exact immutable prompt version.
    Prompt(PromptDescriptor),
    /// Durable generated-value dependency and state metadata.
    GeneratedValue(GeneratedValueDescriptor),
    /// Singleton durable inference job queue roots.
    JobQueue(InferenceJobQueueDescriptor),
}

impl AiCatalogObject {
    /// Returns the common never-reused object identity.
    pub const fn object_id(&self) -> ObjectId {
        match self {
            Self::Provider(value) => value.object_id,
            Self::Model(value) => value.object_id,
            Self::Prompt(value) => value.object_id,
            Self::GeneratedValue(value) => value.object_id,
            Self::JobQueue(value) => value.object_id,
        }
    }
}

/// Complete immutable logical and physical system-catalog state.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SystemCatalogSnapshot {
    /// Monotonic logical catalog generation.
    pub generation: u64,
    /// Next never-issued table or index object identity.
    pub next_object_id: u64,
    /// Next never-issued column identity.
    pub next_column_id: u64,
    /// Complete page ownership descriptors ordered by object ID.
    pub objects: Vec<OwnedObject>,
    /// Table descriptors ordered by object ID.
    pub tables: Vec<TableDescriptor>,
    /// Index descriptors ordered by object ID.
    pub indexes: Vec<IndexDescriptor>,
    /// Collected optimizer statistics ordered by table object ID.
    pub statistics: Vec<TableStatisticsDescriptor>,
    /// Authoritative vector segments ordered by object ID.
    pub vector_segments: Vec<VectorSegmentDescriptor>,
    /// Derived HNSW graphs ordered by index object ID.
    pub hnsw_indexes: Vec<HnswIndexDescriptor>,
    /// Derived full-text segments ordered by index object ID.
    pub full_text_indexes: Vec<FullTextIndexDescriptor>,
    /// Provider, model-version, and prompt-version objects ordered by object ID.
    pub ai_objects: Vec<AiCatalogObject>,
}

impl SystemCatalogSnapshot {
    /// Validates every identity, name, reference, and ownership invariant.
    ///
    /// # Errors
    ///
    /// Returns [`CatalogError`] without exposing a partially valid snapshot.
    pub fn validate(&self) -> Result<(), CatalogError> {
        validate_objects(&self.objects)?;
        if self.generation == 0 || self.next_object_id == 0 || self.next_column_id == 0 {
            return Err(CatalogError::InvalidDescriptor("zero catalog watermark"));
        }
        let ownership: HashMap<_, _> = self
            .objects
            .iter()
            .map(|object| (object.object_id, object))
            .collect();
        let (table_columns, max_column_id) = validate_tables(&self.tables, &ownership)?;
        validate_indexes(&self.indexes, &ownership, &table_columns)?;
        validate_statistics(&self.statistics, &self.tables)?;
        validate_vector_segments(&self.vector_segments, &ownership)?;
        validate_hnsw_indexes(&self.hnsw_indexes, &self.vector_segments, &ownership)?;
        validate_full_text_indexes(&self.full_text_indexes, &self.tables, &ownership)?;
        validate_ai_objects(&self.ai_objects, &self.objects, &self.tables)?;
        let max_object_id = self
            .objects
            .iter()
            .map(|object| object.object_id.get())
            .chain(
                self.ai_objects
                    .iter()
                    .map(|object| object.object_id().get()),
            )
            .max()
            .unwrap_or(0);
        if self.next_object_id <= max_object_id || self.next_column_id <= max_column_id {
            return Err(CatalogError::InvalidDescriptor(
                "catalog watermark was reused",
            ));
        }
        let described_owners = self
            .objects
            .iter()
            .filter(|owner| {
                matches!(
                    owner.kind,
                    ObjectKind::Table
                        | ObjectKind::Index
                        | ObjectKind::VectorSegment
                        | ObjectKind::HnswIndex
                        | ObjectKind::FullTextIndex
                        | ObjectKind::AiJobQueue
                )
            })
            .count();
        if described_owners
            != self.tables.len()
                + self.indexes.len()
                + self.vector_segments.len()
                + self.hnsw_indexes.len()
                + self.full_text_indexes.len()
                + self
                    .ai_objects
                    .iter()
                    .filter(|object| matches!(object, AiCatalogObject::JobQueue(_)))
                    .count()
        {
            return Err(CatalogError::InvalidDescriptor(
                "unmatched ownership descriptor",
            ));
        }
        Ok(())
    }

    /// Finds a table by deterministic unquoted-name semantics.
    pub fn table(&self, name: &str) -> Option<&TableDescriptor> {
        let key = lookup_key(name);
        self.tables
            .iter()
            .find(|table| lookup_key(&table.name) == key)
    }
}

#[allow(clippy::too_many_lines)] // One exhaustive pass enforces cross-kind identity ordering.
fn validate_ai_objects(
    objects: &[AiCatalogObject],
    owned: &[OwnedObject],
    tables: &[TableDescriptor],
) -> Result<(), CatalogError> {
    let owned_ids: HashSet<_> = owned.iter().map(|object| object.object_id).collect();
    let provider_ids: HashSet<_> = objects
        .iter()
        .filter_map(|object| match object {
            AiCatalogObject::Provider(provider) => Some(provider.object_id),
            _ => None,
        })
        .collect();
    let model_ids: HashSet<_> = objects
        .iter()
        .filter_map(|object| match object {
            AiCatalogObject::Model(model) => Some(model.object_id),
            _ => None,
        })
        .collect();
    let prompt_ids: HashSet<_> = objects
        .iter()
        .filter_map(|object| match object {
            AiCatalogObject::Prompt(prompt) => Some(prompt.object_id),
            _ => None,
        })
        .collect();
    let mut prior = None;
    let mut identities = HashSet::new();
    let mut provider_names = HashSet::new();
    let mut model_versions = HashSet::new();
    let mut prompt_versions = HashSet::new();
    let mut active_outputs = HashSet::new();
    let mut job_queue_seen = false;
    for object in objects {
        let object_id = object.object_id();
        if prior.is_some_and(|prior| prior >= object_id) {
            return Err(CatalogError::InvalidDescriptor("unordered AI objects"));
        }
        prior = Some(object_id);
        if owned_ids.contains(&object_id) || !identities.insert(object_id) {
            return Err(CatalogError::InvalidDescriptor(
                "duplicate catalog object identity",
            ));
        }
        match object {
            AiCatalogObject::Provider(provider) => {
                validate_name(&provider.name)?;
                if !provider_names.insert(lookup_key(&provider.name)) {
                    return Err(CatalogError::DuplicateName(provider.name.clone()));
                }
                if let Some(endpoint) = &provider.endpoint {
                    validate_metadata(endpoint, 4_096, "invalid provider endpoint")?;
                    if contains_embedded_credentials(endpoint) {
                        return Err(CatalogError::InvalidDescriptor(
                            "provider endpoint contains credentials",
                        ));
                    }
                }
                if let Some(reference) = &provider.secret_reference {
                    validate_metadata(reference, 1_024, "invalid provider secret reference")?;
                    if !["env://", "keychain://", "vault://", "secret://"]
                        .iter()
                        .any(|prefix| reference.starts_with(prefix))
                    {
                        return Err(CatalogError::InvalidDescriptor(
                            "provider secret must be an external reference",
                        ));
                    }
                }
            }
            AiCatalogObject::Model(model) => {
                validate_name(&model.name)?;
                validate_metadata(&model.version, 255, "invalid model version")?;
                validate_metadata(&model.location, 4_096, "invalid model location")?;
                if contains_embedded_credentials(&model.location) {
                    return Err(CatalogError::InvalidDescriptor(
                        "model location contains credentials",
                    ));
                }
                validate_metadata(&model.input_schema, 65_535, "invalid model input schema")?;
                validate_metadata(&model.output_schema, 65_535, "invalid model output schema")?;
                if !provider_ids.contains(&model.provider_id) {
                    return Err(CatalogError::InvalidDescriptor(
                        "model references a missing provider",
                    ));
                }
                if !model_versions.insert((lookup_key(&model.name), model.version.clone())) {
                    return Err(CatalogError::DuplicateName(format!(
                        "{}@{}",
                        model.name, model.version
                    )));
                }
                let embedding_contract = model
                    .embedding_dimensions
                    .zip(model.vector_space_id)
                    .is_some_and(|(dimensions, _)| dimensions > 0 && dimensions <= 65_535);
                if matches!(model.kind, ModelKind::Embedding) != embedding_contract {
                    return Err(CatalogError::InvalidDescriptor(
                        "invalid embedding model contract",
                    ));
                }
                if let Some(license) = &model.license_identifier {
                    validate_metadata(license, 255, "invalid model license")?;
                }
            }
            AiCatalogObject::Prompt(prompt) => {
                validate_name(&prompt.name)?;
                validate_metadata(&prompt.version, 255, "invalid prompt version")?;
                validate_metadata(&prompt.content, 1_048_576, "invalid prompt content")?;
                validate_metadata(
                    &prompt.expected_output_schema,
                    65_535,
                    "invalid prompt output schema",
                )?;
                if prompt.content_hash != ContentHash::sha256(prompt.content.as_bytes()) {
                    return Err(CatalogError::InvalidDescriptor(
                        "prompt content hash mismatch",
                    ));
                }
                if !prompt_versions.insert((lookup_key(&prompt.name), prompt.version.clone())) {
                    return Err(CatalogError::DuplicateName(format!(
                        "{}@{}",
                        prompt.name, prompt.version
                    )));
                }
                if prompt.input_variables.len() > 1_024 {
                    return Err(CatalogError::InvalidDescriptor(
                        "too many prompt input variables",
                    ));
                }
                let mut variables = HashSet::new();
                for variable in &prompt.input_variables {
                    validate_name(variable)?;
                    if !variables.insert(lookup_key(variable)) {
                        return Err(CatalogError::DuplicateName(variable.clone()));
                    }
                }
            }
            AiCatalogObject::GeneratedValue(value) => {
                validate_generated_value(
                    value,
                    tables,
                    &model_ids,
                    &prompt_ids,
                    &mut active_outputs,
                )?;
            }
            AiCatalogObject::JobQueue(queue) => {
                if job_queue_seen
                    || queue.storage_id == queue.object_id
                    || queue.heap_root.0 == 0
                    || queue.idempotency_index_root.0 == 0
                    || queue.heap_root == queue.idempotency_index_root
                {
                    return Err(CatalogError::InvalidDescriptor(
                        "invalid inference job queue",
                    ));
                }
                let queue_ownership = owned
                    .iter()
                    .find(|owner| owner.object_id == queue.storage_id)
                    .ok_or(CatalogError::MissingOwnership(queue.storage_id))?;
                if queue_ownership.kind != ObjectKind::AiJobQueue
                    || queue_ownership.root != queue.heap_root
                    || !queue_ownership
                        .pages
                        .contains(&queue.idempotency_index_root)
                {
                    return Err(CatalogError::OwnershipMismatch(queue.storage_id));
                }
                job_queue_seen = true;
            }
        }
    }
    validate_generated_dependency_graph(objects)?;
    Ok(())
}

#[allow(clippy::too_many_lines)] // One fail-closed pass keeps cross-field state invariants atomic.
fn validate_generated_value(
    value: &GeneratedValueDescriptor,
    tables: &[TableDescriptor],
    model_ids: &HashSet<ObjectId>,
    prompt_ids: &HashSet<ObjectId>,
    active_outputs: &mut HashSet<(ObjectId, u64, ColumnId)>,
) -> Result<(), CatalogError> {
    validate_generated_location(
        tables,
        value.output_table_id,
        value.output_row_id,
        value.output_column_id,
    )?;
    if !matches!(value.state, GeneratedValueState::Superseded)
        && !active_outputs.insert((
            value.output_table_id,
            value.output_row_id,
            value.output_column_id,
        ))
    {
        return Err(CatalogError::InvalidDescriptor(
            "duplicate active generated-value output",
        ));
    }
    if value.sources.is_empty() || value.sources.len() > 1_024 {
        return Err(CatalogError::InvalidDescriptor(
            "invalid generated-value source count",
        ));
    }
    let mut prior = None;
    for source in &value.sources {
        validate_generated_location(tables, source.table_id, source.row_id, source.column_id)?;
        let location = (source.table_id, source.row_id, source.column_id);
        if source.source_version == 0 || prior.is_some_and(|prior| prior >= location) {
            return Err(CatalogError::InvalidDescriptor(
                "invalid generated-value source identity",
            ));
        }
        prior = Some(location);
    }
    if !model_ids.contains(&value.model_id)
        || value
            .prompt_id
            .is_some_and(|prompt_id| !prompt_ids.contains(&prompt_id))
    {
        return Err(CatalogError::InvalidDescriptor(
            "generated value references a missing model or prompt",
        ));
    }
    if value.value_hash.is_some() != value.generated_at_unix_micros.is_some()
        || value.generated_at_unix_micros == Some(0)
    {
        return Err(CatalogError::InvalidDescriptor(
            "incomplete generated-value materialization",
        ));
    }
    let materialized = value.value_hash.is_some();
    if !materialized && value.validation != GeneratedValueValidation::Pending {
        return Err(CatalogError::InvalidDescriptor(
            "unmaterialized generated value has validation state",
        ));
    }
    match value.state {
        GeneratedValueState::Pending
        | GeneratedValueState::Running
        | GeneratedValueState::FailedRetryable
        | GeneratedValueState::Failed => {
            if materialized || value.validation != GeneratedValueValidation::Pending {
                return Err(CatalogError::InvalidDescriptor(
                    "unmaterialized generated value has output state",
                ));
            }
        }
        GeneratedValueState::Current => {
            if !materialized
                || !matches!(
                    value.validation,
                    GeneratedValueValidation::Valid | GeneratedValueValidation::NotRequired
                )
            {
                return Err(CatalogError::InvalidDescriptor(
                    "current generated value is not valid and materialized",
                ));
            }
        }
        GeneratedValueState::StaleSource
        | GeneratedValueState::StaleModel
        | GeneratedValueState::StalePrompt => {
            if !materialized
                || !matches!(
                    value.validation,
                    GeneratedValueValidation::Valid | GeneratedValueValidation::NotRequired
                )
            {
                return Err(CatalogError::InvalidDescriptor(
                    "stale generated value is not valid and materialized",
                ));
            }
        }
        GeneratedValueState::Quarantined => {
            if !materialized || value.validation != GeneratedValueValidation::Invalid {
                return Err(CatalogError::InvalidDescriptor(
                    "quarantined generated value is not invalid and materialized",
                ));
            }
        }
        GeneratedValueState::Superseded => {}
    }
    Ok(())
}

fn validate_generated_dependency_graph(objects: &[AiCatalogObject]) -> Result<(), CatalogError> {
    let values: Vec<_> = objects
        .iter()
        .filter_map(|object| match object {
            AiCatalogObject::GeneratedValue(value)
                if value.state != GeneratedValueState::Superseded =>
            {
                Some(value)
            }
            _ => None,
        })
        .collect();
    let producers: HashMap<_, _> = values
        .iter()
        .enumerate()
        .map(|(index, value)| {
            (
                (
                    value.output_table_id,
                    value.output_row_id,
                    value.output_column_id,
                ),
                index,
            )
        })
        .collect();
    let mut outgoing = vec![Vec::new(); values.len()];
    let mut indegree = vec![0_usize; values.len()];
    for (consumer, value) in values.iter().enumerate() {
        for source in &value.sources {
            if let Some(&producer) =
                producers.get(&(source.table_id, source.row_id, source.column_id))
            {
                outgoing[producer].push(consumer);
                indegree[consumer] += 1;
            }
        }
    }
    let mut ready: Vec<_> = indegree
        .iter()
        .enumerate()
        .filter_map(|(index, degree)| (*degree == 0).then_some(index))
        .collect();
    let mut visited = 0;
    while let Some(producer) = ready.pop() {
        visited += 1;
        for &consumer in &outgoing[producer] {
            indegree[consumer] -= 1;
            if indegree[consumer] == 0 {
                ready.push(consumer);
            }
        }
    }
    if visited != values.len() {
        return Err(CatalogError::InvalidDescriptor(
            "generated-value dependency cycle",
        ));
    }
    Ok(())
}

fn validate_generated_location(
    tables: &[TableDescriptor],
    table_id: ObjectId,
    row_id: u64,
    column_id: ColumnId,
) -> Result<(), CatalogError> {
    if row_id == 0
        || !tables.iter().any(|table| {
            table.object_id == table_id
                && table
                    .columns
                    .iter()
                    .any(|column| column.column_id == column_id)
        })
    {
        return Err(CatalogError::InvalidDescriptor(
            "generated value references a missing table, row, or column",
        ));
    }
    Ok(())
}

fn validate_metadata(
    value: &str,
    max_bytes: usize,
    reason: &'static str,
) -> Result<(), CatalogError> {
    if value.is_empty()
        || value.len() > max_bytes
        || value.chars().any(|character| {
            character == '\0'
                || (character.is_control() && !matches!(character, '\n' | '\r' | '\t'))
        })
    {
        return Err(CatalogError::InvalidDescriptor(reason));
    }
    Ok(())
}

fn contains_embedded_credentials(value: &str) -> bool {
    let lower = value.to_ascii_lowercase();
    lower.split_once("://").is_some_and(|(_, rest)| {
        rest.split('/')
            .next()
            .is_some_and(|host| host.contains('@'))
    }) || ["api_key=", "apikey=", "token=", "password=", "secret="]
        .iter()
        .any(|marker| lower.contains(marker))
}

fn validate_full_text_indexes(
    indexes: &[FullTextIndexDescriptor],
    tables: &[TableDescriptor],
    ownership: &HashMap<ObjectId, &OwnedObject>,
) -> Result<(), CatalogError> {
    let mut prior = None;
    for index in indexes {
        if prior.is_some_and(|prior| prior >= index.object_id) {
            return Err(CatalogError::InvalidDescriptor(
                "unordered full-text indexes",
            ));
        }
        prior = Some(index.object_id);
        validate_owner(
            ownership.get(&index.object_id).copied(),
            index.object_id,
            ObjectKind::FullTextIndex,
            index.root,
        )?;
        let table = tables
            .iter()
            .find(|table| table.object_id == index.table_id)
            .ok_or(CatalogError::InvalidDescriptor(
                "full-text index references a missing table",
            ))?;
        let column = table
            .columns
            .iter()
            .find(|column| column.column_id == index.column_id)
            .ok_or(CatalogError::InvalidDescriptor(
                "full-text index references a missing column",
            ))?;
        if column.logical_type != LogicalType::Text
            || index.schema_version != table.schema_version
            || index.build_generation == 0
            || index.applied_commit_sequence == 0
        {
            return Err(CatalogError::InvalidDescriptor(
                "invalid full-text descriptor",
            ));
        }
    }
    Ok(())
}

fn validate_hnsw_indexes(
    indexes: &[HnswIndexDescriptor],
    segments: &[VectorSegmentDescriptor],
    ownership: &HashMap<ObjectId, &OwnedObject>,
) -> Result<(), CatalogError> {
    let mut prior = None;
    for index in indexes {
        if prior.is_some_and(|prior| prior >= index.object_id) {
            return Err(CatalogError::InvalidDescriptor("unordered HNSW indexes"));
        }
        prior = Some(index.object_id);
        validate_owner(
            ownership.get(&index.object_id).copied(),
            index.object_id,
            ObjectKind::HnswIndex,
            index.root,
        )?;
        let segment = segments
            .iter()
            .find(|segment| segment.object_id == index.segment_id)
            .ok_or(CatalogError::InvalidDescriptor(
                "HNSW index references a missing vector segment",
            ))?;
        if index.source_root.0 == 0
            || index.vector_type != segment.vector_type
            || !(2..=128).contains(&index.m)
            || index.ef_construction < u32::from(index.m)
            || index.ef_construction > 1_048_576
            || index.build_generation == 0
        {
            return Err(CatalogError::InvalidDescriptor("invalid HNSW descriptor"));
        }
    }
    Ok(())
}

fn validate_vector_segments(
    segments: &[VectorSegmentDescriptor],
    ownership: &HashMap<ObjectId, &OwnedObject>,
) -> Result<(), CatalogError> {
    let mut prior = None;
    for segment in segments {
        if prior.is_some_and(|prior| prior >= segment.object_id) {
            return Err(CatalogError::InvalidDescriptor("unordered vector segments"));
        }
        prior = Some(segment.object_id);
        validate_owner(
            ownership.get(&segment.object_id).copied(),
            segment.object_id,
            ObjectKind::VectorSegment,
            segment.root,
        )?;
    }
    Ok(())
}

fn validate_statistics(
    statistics: &[TableStatisticsDescriptor],
    tables: &[TableDescriptor],
) -> Result<(), CatalogError> {
    let mut seen = HashSet::new();
    for statistics in statistics {
        if !seen.insert(statistics.table_id) {
            return Err(CatalogError::InvalidDescriptor(
                "duplicate table statistics",
            ));
        }
        let table = tables
            .iter()
            .find(|table| table.object_id == statistics.table_id)
            .ok_or(CatalogError::InvalidDescriptor(
                "statistics reference a missing table",
            ))?;
        if statistics.schema_version != table.schema_version
            || statistics.columns.len() != table.columns.len()
            || statistics.average_row_bytes == Some(0)
        {
            return Err(CatalogError::InvalidDescriptor(
                "statistics do not match the table schema",
            ));
        }
        for (column, expected) in statistics.columns.iter().zip(&table.columns) {
            if column.column_id != expected.column_id
                || column.null_count > statistics.row_count
                || column.distinct_count > statistics.row_count.saturating_sub(column.null_count)
            {
                return Err(CatalogError::InvalidDescriptor(
                    "column statistics exceed their table bounds",
                ));
            }
        }
    }
    Ok(())
}

fn validate_tables(
    tables: &[TableDescriptor],
    ownership: &HashMap<ObjectId, &OwnedObject>,
) -> Result<(HashMap<ObjectId, HashSet<ColumnId>>, u64), CatalogError> {
    let mut prior_table = None;
    let mut table_names = HashSet::new();
    let mut column_ids = HashSet::new();
    let mut max_column_id = 0;
    let mut table_columns = HashMap::new();
    for table in tables {
        if prior_table.is_some_and(|prior| prior >= table.object_id) {
            return Err(CatalogError::InvalidDescriptor("unordered tables"));
        }
        prior_table = Some(table.object_id);
        validate_name(&table.name)?;
        if !table_names.insert(lookup_key(&table.name)) {
            return Err(CatalogError::DuplicateName(table.name.clone()));
        }
        if table.schema_version == 0 || table.columns.is_empty() {
            return Err(CatalogError::InvalidDescriptor("invalid table schema"));
        }
        validate_owner(
            ownership.get(&table.object_id).copied(),
            table.object_id,
            ObjectKind::Table,
            table.row_directory_root,
        )?;
        let mut names = HashSet::new();
        let mut own_columns = HashSet::new();
        for (ordinal, column) in table.columns.iter().enumerate() {
            if usize::try_from(column.ordinal).ok() != Some(ordinal) {
                return Err(CatalogError::InvalidDescriptor(
                    "noncontiguous column ordinals",
                ));
            }
            validate_name(&column.name)?;
            if !names.insert(lookup_key(&column.name)) {
                return Err(CatalogError::DuplicateName(column.name.clone()));
            }
            if !column_ids.insert(column.column_id) {
                return Err(CatalogError::DuplicateColumnId(column.column_id));
            }
            own_columns.insert(column.column_id);
            max_column_id = max_column_id.max(column.column_id.get());
        }
        table_columns.insert(table.object_id, own_columns);
    }
    Ok((table_columns, max_column_id))
}

fn validate_indexes(
    indexes: &[IndexDescriptor],
    ownership: &HashMap<ObjectId, &OwnedObject>,
    table_columns: &HashMap<ObjectId, HashSet<ColumnId>>,
) -> Result<(), CatalogError> {
    let mut prior_index = None;
    let mut index_names = HashSet::new();
    for index in indexes {
        if prior_index.is_some_and(|prior| prior >= index.object_id) {
            return Err(CatalogError::InvalidDescriptor("unordered indexes"));
        }
        prior_index = Some(index.object_id);
        validate_name(&index.name)?;
        if !index_names.insert(lookup_key(&index.name)) {
            return Err(CatalogError::DuplicateName(index.name.clone()));
        }
        validate_owner(
            ownership.get(&index.object_id).copied(),
            index.object_id,
            ObjectKind::Index,
            index.root,
        )?;
        let columns = table_columns
            .get(&index.table_id)
            .ok_or(CatalogError::DanglingTable(index.table_id))?;
        if index.column_ids.is_empty()
            || index
                .column_ids
                .iter()
                .any(|column| !columns.contains(column))
        {
            return Err(CatalogError::InvalidDescriptor("invalid index columns"));
        }
    }
    Ok(())
}

fn validate_owner(
    owner: Option<&OwnedObject>,
    object_id: ObjectId,
    kind: ObjectKind,
    root: PageId,
) -> Result<(), CatalogError> {
    let owner = owner.ok_or(CatalogError::MissingOwnership(object_id))?;
    if owner.kind != kind || owner.root != root {
        return Err(CatalogError::OwnershipMismatch(object_id));
    }
    Ok(())
}

fn validate_name(name: &str) -> Result<(), CatalogError> {
    if name.is_empty()
        || name.len() > 255
        || name
            .chars()
            .any(|character| character == '\0' || character.is_control())
    {
        return Err(CatalogError::InvalidName);
    }
    Ok(())
}

fn lookup_key(name: &str) -> String {
    name.chars()
        .map(|character| character.to_ascii_lowercase())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid_snapshot() -> SystemCatalogSnapshot {
        let table_id = ObjectId::new(1).unwrap();
        let index_id = ObjectId::new(2).unwrap();
        let column_id = ColumnId::new(1).unwrap();
        SystemCatalogSnapshot {
            generation: 1,
            next_object_id: 3,
            next_column_id: 2,
            objects: vec![
                OwnedObject {
                    object_id: table_id,
                    kind: ObjectKind::Table,
                    root: PageId(20),
                    pages: vec![PageId(20), PageId(21)],
                },
                OwnedObject {
                    object_id: index_id,
                    kind: ObjectKind::Index,
                    root: PageId(30),
                    pages: vec![PageId(30)],
                },
            ],
            tables: vec![TableDescriptor {
                object_id: table_id,
                schema_version: 1,
                name: "Documents".into(),
                row_directory_root: PageId(20),
                columns: vec![ColumnDescriptor {
                    column_id,
                    ordinal: 0,
                    name: "Body".into(),
                    logical_type: LogicalType::Text,
                    nullable: false,
                }],
            }],
            indexes: vec![IndexDescriptor {
                object_id: index_id,
                table_id,
                name: "documents_body_idx".into(),
                root: PageId(30),
                unique: false,
                column_ids: vec![column_id],
            }],
            statistics: Vec::new(),
            vector_segments: Vec::new(),
            hnsw_indexes: Vec::new(),
            full_text_indexes: Vec::new(),
            ai_objects: Vec::new(),
        }
    }

    #[test]
    fn validates_and_looks_up_complete_relational_metadata() {
        let snapshot = valid_snapshot();
        snapshot.validate().unwrap();
        assert_eq!(snapshot.table("documents").unwrap().name, "Documents");
    }

    #[test]
    fn rejects_case_collisions_and_dangling_index_columns() {
        let mut snapshot = valid_snapshot();
        let mut duplicate = snapshot.tables[0].clone();
        duplicate.object_id = ObjectId::new(3).unwrap();
        duplicate.row_directory_root = PageId(40);
        snapshot.objects.push(OwnedObject {
            object_id: duplicate.object_id,
            kind: ObjectKind::Table,
            root: duplicate.row_directory_root,
            pages: vec![duplicate.row_directory_root],
        });
        snapshot.tables.push(duplicate);
        snapshot.next_object_id = 4;
        assert!(matches!(
            snapshot.validate(),
            Err(CatalogError::DuplicateName(_))
        ));

        let mut snapshot = valid_snapshot();
        snapshot.indexes[0].column_ids = vec![ColumnId::new(99).unwrap()];
        assert!(matches!(
            snapshot.validate(),
            Err(CatalogError::InvalidDescriptor("invalid index columns"))
        ));
    }

    #[test]
    fn ai_objects_reject_secrets_hash_drift_and_incompatible_embedding_metadata() {
        let mut snapshot = valid_snapshot();
        snapshot.next_object_id = 4;
        snapshot
            .ai_objects
            .push(AiCatalogObject::Provider(ModelProviderDescriptor {
                object_id: ObjectId::new(3).unwrap(),
                name: "remote".into(),
                kind: ModelProviderKind::OpenAiCompatibleHttp,
                endpoint: Some("https://user:password@example.test/v1".into()),
                secret_reference: Some("env://COHERYN_API_KEY".into()),
            }));
        assert!(matches!(
            snapshot.validate(),
            Err(CatalogError::InvalidDescriptor(
                "provider endpoint contains credentials"
            ))
        ));

        let mut snapshot = valid_snapshot();
        snapshot.next_object_id = 4;
        snapshot
            .ai_objects
            .push(AiCatalogObject::Prompt(PromptDescriptor {
                object_id: ObjectId::new(3).unwrap(),
                name: "summary".into(),
                version: "1".into(),
                content: "changed".into(),
                content_hash: ContentHash::sha256(b"original"),
                input_variables: Vec::new(),
                expected_output_schema: "TEXT".into(),
            }));
        assert!(matches!(
            snapshot.validate(),
            Err(CatalogError::InvalidDescriptor(
                "prompt content hash mismatch"
            ))
        ));

        let mut snapshot = valid_snapshot();
        let provider_id = ObjectId::new(3).unwrap();
        snapshot.next_object_id = 5;
        snapshot
            .ai_objects
            .push(AiCatalogObject::Provider(ModelProviderDescriptor {
                object_id: provider_id,
                name: "local".into(),
                kind: ModelProviderKind::Onnx,
                endpoint: None,
                secret_reference: None,
            }));
        snapshot
            .ai_objects
            .push(AiCatalogObject::Model(ModelDescriptor {
                object_id: ObjectId::new(4).unwrap(),
                name: "broken_embedder".into(),
                kind: ModelKind::Embedding,
                version: "1".into(),
                artifact_hash: ContentHash::sha256(b"artifact"),
                provider_id,
                location: "file://model.onnx".into(),
                input_schema: "TEXT".into(),
                output_schema: "VECTOR".into(),
                embedding_dimensions: Some(384),
                vector_space_id: None,
                license_identifier: None,
            }));
        assert!(matches!(
            snapshot.validate(),
            Err(CatalogError::InvalidDescriptor(
                "invalid embedding model contract"
            ))
        ));
    }

    #[test]
    fn generated_values_reject_dependency_cycles_and_duplicate_source_locations() {
        let mut snapshot = valid_snapshot();
        let second_column = ColumnId::new(2).unwrap();
        snapshot.tables[0].columns.push(ColumnDescriptor {
            column_id: second_column,
            ordinal: 1,
            name: "Summary".into(),
            logical_type: LogicalType::Text,
            nullable: true,
        });
        snapshot.next_column_id = 3;
        snapshot.next_object_id = 7;
        let provider_id = ObjectId::new(3).unwrap();
        let model_id = ObjectId::new(4).unwrap();
        snapshot.ai_objects.extend([
            AiCatalogObject::Provider(ModelProviderDescriptor {
                object_id: provider_id,
                name: "local".into(),
                kind: ModelProviderKind::Onnx,
                endpoint: None,
                secret_reference: None,
            }),
            AiCatalogObject::Model(ModelDescriptor {
                object_id: model_id,
                name: "generator".into(),
                kind: ModelKind::Generative,
                version: "1".into(),
                artifact_hash: ContentHash::sha256(b"generator"),
                provider_id,
                location: "generator.onnx".into(),
                input_schema: "TEXT".into(),
                output_schema: "TEXT".into(),
                embedding_dimensions: None,
                vector_space_id: None,
                license_identifier: None,
            }),
            AiCatalogObject::GeneratedValue(GeneratedValueDescriptor {
                object_id: ObjectId::new(5).unwrap(),
                output_table_id: ObjectId::new(1).unwrap(),
                output_row_id: 1,
                output_column_id: ColumnId::new(1).unwrap(),
                sources: vec![GeneratedValueSource {
                    table_id: ObjectId::new(1).unwrap(),
                    row_id: 1,
                    column_id: second_column,
                    source_version: 1,
                    source_hash: ContentHash::sha256(b"summary"),
                }],
                model_id,
                prompt_id: None,
                parameters_hash: ContentHash::sha256(b"a"),
                state: GeneratedValueState::Pending,
                validation: GeneratedValueValidation::Pending,
                value_hash: None,
                generated_at_unix_micros: None,
            }),
            AiCatalogObject::GeneratedValue(GeneratedValueDescriptor {
                object_id: ObjectId::new(6).unwrap(),
                output_table_id: ObjectId::new(1).unwrap(),
                output_row_id: 1,
                output_column_id: second_column,
                sources: vec![GeneratedValueSource {
                    table_id: ObjectId::new(1).unwrap(),
                    row_id: 1,
                    column_id: ColumnId::new(1).unwrap(),
                    source_version: 1,
                    source_hash: ContentHash::sha256(b"body"),
                }],
                model_id,
                prompt_id: None,
                parameters_hash: ContentHash::sha256(b"b"),
                state: GeneratedValueState::Pending,
                validation: GeneratedValueValidation::Pending,
                value_hash: None,
                generated_at_unix_micros: None,
            }),
        ]);
        assert!(matches!(
            snapshot.validate(),
            Err(CatalogError::InvalidDescriptor(
                "generated-value dependency cycle"
            ))
        ));

        let AiCatalogObject::GeneratedValue(first) = &mut snapshot.ai_objects[2] else {
            unreachable!()
        };
        first.output_row_id = 2;
        first.sources.push(GeneratedValueSource {
            source_version: 2,
            source_hash: ContentHash::sha256(b"summary-v2"),
            ..first.sources[0]
        });
        assert!(matches!(
            snapshot.validate(),
            Err(CatalogError::InvalidDescriptor(
                "invalid generated-value source identity"
            ))
        ));
    }
}
