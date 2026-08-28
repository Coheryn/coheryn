use super::{
    publish_chain, read_snapshot, reclaim_pages, AiCatalogObject, CatalogError, ColumnDescriptor,
    ColumnId, ColumnStatisticsDescriptor, ContentHash, FullTextIndexDescriptor, FullTextIndexState,
    GeneratedValueDescriptor, GeneratedValueSource, GeneratedValueState, GeneratedValueValidation,
    HnswIndexDescriptor, HnswIndexState, IndexDescriptor, InferenceJobQueueDescriptor, LogicalType,
    ModelDescriptor, ModelKind, ModelProviderDescriptor, ModelProviderKind, ObjectId, ObjectKind,
    OwnedObject, PromptDescriptor, ReclamationReport, SystemCatalogSnapshot, TableDescriptor,
    TableStatisticsDescriptor, VectorSegmentDescriptor,
};
use coheryn_buffer::BufferPool;
use coheryn_page::PageId;
use coheryn_storage::PageStore;
use coheryn_vector::{
    DistanceMetric, NormalizationPolicy, VectorElementType, VectorSpaceId, VectorType,
};
use std::sync::atomic::AtomicU64;
use std::sync::Arc;

const SYSTEM_MAGIC: u32 = u32::from_le_bytes(*b"COHS");
const SYSTEM_VERSION: u16 = 9;
const GENERATED_VALUE_SYSTEM_VERSION: u16 = 8;
const AI_IDENTITY_SYSTEM_VERSION: u16 = 7;
const FULL_TEXT_SYSTEM_VERSION: u16 = 6;
const HNSW_SYSTEM_VERSION: u16 = 5;
const VECTOR_SYSTEM_VERSION: u16 = 4;
const STATISTICS_SYSTEM_VERSION: u16 = 3;
const RELATIONAL_SYSTEM_VERSION: u16 = 2;
const SYSTEM_HEADER_SIZE: usize = 64;
const OBJECT_HEADER_SIZE: usize = 32;
const TABLE_HEADER_SIZE: usize = 32;
const LEGACY_COLUMN_HEADER_SIZE: usize = 24;
const COLUMN_HEADER_SIZE: usize = 64;
const INDEX_HEADER_SIZE: usize = 40;
const STATISTICS_HEADER_SIZE: usize = 40;
const COLUMN_STATISTICS_SIZE: usize = 32;
const VECTOR_SEGMENT_HEADER_SIZE: usize = 80;
const HNSW_INDEX_HEADER_SIZE: usize = 128;
const FULL_TEXT_INDEX_HEADER_SIZE: usize = 80;
const AI_OBJECT_HEADER_SIZE: usize = 128;
const COLUMN_NULLABLE: u16 = 1;
const INDEX_UNIQUE: u16 = 1;

/// Durable version-9 catalog including transactional inference queue roots.
pub struct SystemCatalog<S: PageStore> {
    pool: Arc<BufferPool<S>>,
    root: PageId,
    catalog_pages: Vec<PageId>,
    snapshot: SystemCatalogSnapshot,
    sweep_cursor: AtomicU64,
}

impl<S: PageStore> SystemCatalog<S> {
    /// Validates and copy-on-write publishes a complete system-catalog snapshot.
    ///
    /// # Errors
    ///
    /// Returns [`CatalogError`] for invalid descriptors, size overflow, or
    /// failure to durably rotate the catalog root.
    pub fn publish(
        pool: Arc<BufferPool<S>>,
        snapshot: SystemCatalogSnapshot,
    ) -> Result<Self, CatalogError> {
        snapshot.validate()?;
        let bytes = encode_system(&snapshot)?;
        let catalog_pages = publish_chain(&pool, &bytes)?;
        Ok(Self {
            pool,
            root: catalog_pages[0],
            catalog_pages,
            snapshot,
            sweep_cursor: AtomicU64::new(2),
        })
    }

    /// Opens and fully validates a version-2 through version-9 catalog.
    ///
    /// # Errors
    ///
    /// Legacy ownership-only snapshots remain readable through
    /// [`crate::OwnershipCatalog`], but are rejected here because they contain
    /// no relational schema descriptors.
    pub fn open(pool: Arc<BufferPool<S>>, root: PageId) -> Result<Self, CatalogError> {
        let (bytes, catalog_pages) = read_snapshot(&pool, root)?;
        Self::from_bytes(pool, root, &bytes, catalog_pages)
    }

    /// Opens a system catalog, returning `None` for a valid legacy
    /// ownership-only snapshot.
    ///
    /// # Errors
    ///
    /// Returns [`CatalogError`] for malformed, corrupt, or unknown catalog bytes.
    pub fn open_if_system(
        pool: Arc<BufferPool<S>>,
        root: PageId,
    ) -> Result<Option<Self>, CatalogError> {
        let (bytes, catalog_pages) = read_snapshot(&pool, root)?;
        if bytes.len() >= 6
            && super::get_u32(&bytes, 0) == super::MAGIC
            && super::get_u16(&bytes, 4) == super::VERSION
        {
            super::decode(&bytes)?;
            return Ok(None);
        }
        Ok(Some(Self::from_bytes(pool, root, &bytes, catalog_pages)?))
    }

    fn from_bytes(
        pool: Arc<BufferPool<S>>,
        root: PageId,
        bytes: &[u8],
        catalog_pages: Vec<PageId>,
    ) -> Result<Self, CatalogError> {
        let snapshot = decode_system(bytes)?;
        snapshot.validate()?;
        reject_catalog_page_ownership(&snapshot.objects, &catalog_pages)?;
        Ok(Self {
            pool,
            root,
            catalog_pages,
            snapshot,
            sweep_cursor: AtomicU64::new(2),
        })
    }

    /// Replaces this immutable snapshot through one copy-on-write root switch.
    ///
    /// # Errors
    ///
    /// Returns [`CatalogError`] for an invalid replacement or publication failure.
    pub fn replace(&self, snapshot: SystemCatalogSnapshot) -> Result<Self, CatalogError> {
        Self::publish(Arc::clone(&self.pool), snapshot)
    }

    /// Returns the superblock-selected first catalog page.
    pub const fn root_page(&self) -> PageId {
        self.root
    }

    /// Returns the fully validated immutable logical snapshot.
    pub const fn snapshot(&self) -> &SystemCatalogSnapshot {
        &self.snapshot
    }

    /// Returns every catalog-envelope and owned-object page in sorted order.
    pub fn protected_pages(&self) -> Vec<PageId> {
        let mut pages = self.catalog_pages.clone();
        for object in &self.snapshot.objects {
            pages.extend(object.pages.iter().copied());
        }
        pages.sort_unstable();
        pages.dedup();
        pages
    }

    /// Reclaims a bounded set of pages absent from this catalog snapshot.
    ///
    /// Callers must establish the clean checkpoint and safe transaction
    /// horizon before invoking this physical sweep.
    ///
    /// # Errors
    ///
    /// Returns [`CatalogError`] if the root changed, the budget is zero, or a
    /// page cannot be safely released.
    pub fn reclaim_unowned(&self, max_pages: usize) -> Result<ReclamationReport, CatalogError> {
        reclaim_pages(
            &self.pool,
            self.root,
            self.protected_pages(),
            &self.sweep_cursor,
            max_pages,
        )
    }
}

fn reject_catalog_page_ownership(
    objects: &[OwnedObject],
    catalog_pages: &[PageId],
) -> Result<(), CatalogError> {
    for page in objects.iter().flat_map(|object| object.pages.iter()) {
        if catalog_pages.contains(page) {
            return Err(CatalogError::DuplicateOwnership(*page));
        }
    }
    Ok(())
}

fn encode_system(snapshot: &SystemCatalogSnapshot) -> Result<Vec<u8>, CatalogError> {
    encode_system_version(snapshot, SYSTEM_VERSION)
}

fn encode_system_version(
    snapshot: &SystemCatalogSnapshot,
    version: u16,
) -> Result<Vec<u8>, CatalogError> {
    if version < VECTOR_SYSTEM_VERSION && !snapshot.vector_segments.is_empty() {
        return Err(CatalogError::InvalidDescriptor(
            "legacy catalogs cannot encode vector segments",
        ));
    }
    if version < HNSW_SYSTEM_VERSION && !snapshot.hnsw_indexes.is_empty() {
        return Err(CatalogError::InvalidDescriptor(
            "legacy catalogs cannot encode HNSW indexes",
        ));
    }
    if version < FULL_TEXT_SYSTEM_VERSION && !snapshot.full_text_indexes.is_empty() {
        return Err(CatalogError::InvalidDescriptor(
            "legacy catalogs cannot encode full-text indexes",
        ));
    }
    if version < AI_IDENTITY_SYSTEM_VERSION && !snapshot.ai_objects.is_empty() {
        return Err(CatalogError::InvalidDescriptor(
            "legacy catalogs cannot encode AI objects",
        ));
    }
    if version < GENERATED_VALUE_SYSTEM_VERSION
        && snapshot
            .ai_objects
            .iter()
            .any(|object| matches!(object, AiCatalogObject::GeneratedValue(_)))
    {
        return Err(CatalogError::InvalidDescriptor(
            "legacy AI catalogs cannot encode generated values",
        ));
    }
    if version < SYSTEM_VERSION
        && snapshot
            .ai_objects
            .iter()
            .any(|object| matches!(object, AiCatalogObject::JobQueue(_)))
    {
        return Err(CatalogError::InvalidDescriptor(
            "legacy AI catalogs cannot encode an inference job queue",
        ));
    }
    let mut output = vec![0; SYSTEM_HEADER_SIZE];
    put_u32(&mut output, 0, SYSTEM_MAGIC);
    put_u16(&mut output, 4, version);
    put_u64(&mut output, 8, snapshot.generation);
    put_u64(&mut output, 16, snapshot.next_object_id);
    put_u64(&mut output, 24, snapshot.next_column_id);
    put_count(&mut output, 32, snapshot.objects.len())?;
    put_count(&mut output, 36, snapshot.tables.len())?;
    put_count(&mut output, 40, snapshot.indexes.len())?;
    if version >= STATISTICS_SYSTEM_VERSION {
        put_count(&mut output, 44, snapshot.statistics.len())?;
    }
    if version >= VECTOR_SYSTEM_VERSION {
        put_count(&mut output, 48, snapshot.vector_segments.len())?;
    }
    if version >= HNSW_SYSTEM_VERSION {
        put_count(&mut output, 52, snapshot.hnsw_indexes.len())?;
    }
    if version >= FULL_TEXT_SYSTEM_VERSION {
        put_count(&mut output, 56, snapshot.full_text_indexes.len())?;
    }
    if version >= AI_IDENTITY_SYSTEM_VERSION {
        put_count(&mut output, 60, snapshot.ai_objects.len())?;
    }
    encode_objects(&mut output, &snapshot.objects)?;
    encode_tables(&mut output, &snapshot.tables, version)?;
    encode_indexes(&mut output, &snapshot.indexes)?;
    if version >= STATISTICS_SYSTEM_VERSION {
        encode_statistics(&mut output, &snapshot.statistics)?;
    }
    if version >= VECTOR_SYSTEM_VERSION {
        encode_vector_segments(&mut output, &snapshot.vector_segments)?;
    }
    if version >= HNSW_SYSTEM_VERSION {
        encode_hnsw_indexes(&mut output, &snapshot.hnsw_indexes)?;
    }
    if version >= FULL_TEXT_SYSTEM_VERSION {
        encode_full_text_indexes(&mut output, &snapshot.full_text_indexes)?;
    }
    if version >= AI_IDENTITY_SYSTEM_VERSION {
        encode_ai_objects(&mut output, &snapshot.ai_objects, version)?;
    }
    Ok(output)
}

fn encode_full_text_indexes(
    output: &mut Vec<u8>,
    indexes: &[FullTextIndexDescriptor],
) -> Result<(), CatalogError> {
    for index in indexes {
        let start = extend_zeroed(output, FULL_TEXT_INDEX_HEADER_SIZE)?;
        put_u64(output, start, index.object_id.get());
        put_u64(output, start + 8, index.table_id.get());
        put_u64(output, start + 16, index.column_id.get());
        put_u64(output, start + 24, index.root.0);
        put_u32(output, start + 32, index.schema_version);
        put_u16(output, start + 36, index.tokenizer_version.get());
        output[start + 38] = index.state as u8;
        put_u64(output, start + 40, index.build_generation);
        put_u64(output, start + 48, index.applied_commit_sequence);
    }
    Ok(())
}

fn encode_ai_objects(
    output: &mut Vec<u8>,
    objects: &[AiCatalogObject],
    version: u16,
) -> Result<(), CatalogError> {
    for object in objects {
        let start = extend_zeroed(output, AI_OBJECT_HEADER_SIZE)?;
        put_u64(output, start, object.object_id().get());
        match object {
            AiCatalogObject::Provider(provider) => {
                output[start + 8] = 1;
                output[start + 9] = provider.kind as u8;
                let flags = u16::from(provider.endpoint.is_some())
                    | (u16::from(provider.secret_reference.is_some()) << 1);
                put_u16(output, start + 10, flags);
                put_count(output, start + 12, provider.name.len())?;
                put_count(
                    output,
                    start + 16,
                    provider.endpoint.as_ref().map_or(0, String::len),
                )?;
                put_count(
                    output,
                    start + 20,
                    provider.secret_reference.as_ref().map_or(0, String::len),
                )?;
                append_string(output, &provider.name);
                append_optional_string(output, provider.endpoint.as_deref());
                append_optional_string(output, provider.secret_reference.as_deref());
            }
            AiCatalogObject::Model(model) => {
                output[start + 8] = 2;
                output[start + 9] = model.kind as u8;
                put_u16(
                    output,
                    start + 10,
                    u16::from(model.license_identifier.is_some()),
                );
                put_count(output, start + 12, model.name.len())?;
                put_count(output, start + 16, model.version.len())?;
                put_count(output, start + 20, model.location.len())?;
                put_count(output, start + 24, model.input_schema.len())?;
                put_count(output, start + 28, model.output_schema.len())?;
                put_count(
                    output,
                    start + 32,
                    model.license_identifier.as_ref().map_or(0, String::len),
                )?;
                put_u32(output, start + 36, model.embedding_dimensions.unwrap_or(0));
                put_u64(output, start + 40, model.provider_id.get());
                output[start + 48..start + 80].copy_from_slice(&model.artifact_hash.bytes());
                if let Some(space_id) = model.vector_space_id {
                    output[start + 80..start + 112].copy_from_slice(&space_id.bytes());
                }
                append_string(output, &model.name);
                append_string(output, &model.version);
                append_string(output, &model.location);
                append_string(output, &model.input_schema);
                append_string(output, &model.output_schema);
                append_optional_string(output, model.license_identifier.as_deref());
            }
            AiCatalogObject::Prompt(prompt) => {
                output[start + 8] = 3;
                put_count(output, start + 12, prompt.name.len())?;
                put_count(output, start + 16, prompt.version.len())?;
                put_count(output, start + 20, prompt.content.len())?;
                put_count(output, start + 24, prompt.expected_output_schema.len())?;
                put_count(output, start + 28, prompt.input_variables.len())?;
                output[start + 48..start + 80].copy_from_slice(&prompt.content_hash.bytes());
                append_string(output, &prompt.name);
                append_string(output, &prompt.version);
                append_string(output, &prompt.content);
                append_string(output, &prompt.expected_output_schema);
                for variable in &prompt.input_variables {
                    output.extend_from_slice(
                        &u16::try_from(variable.len())
                            .map_err(|_| CatalogError::CatalogTooLarge)?
                            .to_le_bytes(),
                    );
                    append_string(output, variable);
                }
            }
            AiCatalogObject::GeneratedValue(value) => {
                encode_generated_value(output, start, value, version)?;
            }
            AiCatalogObject::JobQueue(queue) => {
                if version < SYSTEM_VERSION {
                    return Err(CatalogError::InvalidDescriptor(
                        "legacy AI catalogs cannot encode an inference job queue",
                    ));
                }
                output[start + 8] = 5;
                put_u64(output, start + 16, queue.storage_id.get());
                put_u64(output, start + 24, queue.heap_root.0);
                put_u64(output, start + 32, queue.idempotency_index_root.0);
            }
        }
    }
    Ok(())
}

fn encode_generated_value(
    output: &mut Vec<u8>,
    start: usize,
    value: &GeneratedValueDescriptor,
    version: u16,
) -> Result<(), CatalogError> {
    if version < GENERATED_VALUE_SYSTEM_VERSION {
        return Err(CatalogError::InvalidDescriptor(
            "legacy AI catalogs cannot encode generated values",
        ));
    }
    output[start + 8] = 4;
    output[start + 9] = value.state as u8;
    output[start + 10] = value.validation as u8;
    output[start + 11] =
        u8::from(value.prompt_id.is_some()) | (u8::from(value.value_hash.is_some()) << 1);
    put_count(output, start + 12, value.sources.len())?;
    put_u64(output, start + 16, value.output_table_id.get());
    put_u64(output, start + 24, value.output_row_id);
    put_u64(output, start + 32, value.output_column_id.get());
    put_u64(output, start + 40, value.model_id.get());
    put_u64(output, start + 48, value.prompt_id.map_or(0, ObjectId::get));
    put_u64(
        output,
        start + 56,
        value.generated_at_unix_micros.unwrap_or(0),
    );
    if let Some(value_hash) = value.value_hash {
        output[start + 64..start + 96].copy_from_slice(&value_hash.bytes());
    }
    output[start + 96..start + 128].copy_from_slice(&value.parameters_hash.bytes());
    for source in &value.sources {
        output.extend_from_slice(&source.table_id.get().to_le_bytes());
        output.extend_from_slice(&source.row_id.to_le_bytes());
        output.extend_from_slice(&source.column_id.get().to_le_bytes());
        output.extend_from_slice(&source.source_version.to_le_bytes());
        output.extend_from_slice(&source.source_hash.bytes());
    }
    Ok(())
}

fn append_string(output: &mut Vec<u8>, value: &str) {
    output.extend_from_slice(value.as_bytes());
}

fn append_optional_string(output: &mut Vec<u8>, value: Option<&str>) {
    if let Some(value) = value {
        append_string(output, value);
    }
}

fn encode_hnsw_indexes(
    output: &mut Vec<u8>,
    indexes: &[HnswIndexDescriptor],
) -> Result<(), CatalogError> {
    for index in indexes {
        let start = extend_zeroed(output, HNSW_INDEX_HEADER_SIZE)?;
        put_u64(output, start, index.object_id.get());
        put_u64(output, start + 8, index.segment_id.get());
        put_u64(output, start + 16, index.root.0);
        put_u64(output, start + 24, index.source_root.0);
        put_u32(output, start + 32, index.vector_type.dimensions());
        output[start + 36] = index.vector_type.element_type() as u8;
        output[start + 37] = index.vector_type.metric() as u8;
        output[start + 38] = index.vector_type.normalization() as u8;
        output[start + 39] = index.state as u8;
        put_u16(output, start + 40, index.m);
        put_u32(output, start + 44, index.ef_construction);
        put_u64(output, start + 48, index.build_generation);
        put_u64(output, start + 56, index.applied_commit_sequence);
        output[start + 64..start + 96].copy_from_slice(&index.vector_type.space_id().bytes());
    }
    Ok(())
}

fn encode_vector_segments(
    output: &mut Vec<u8>,
    segments: &[VectorSegmentDescriptor],
) -> Result<(), CatalogError> {
    for segment in segments {
        let start = extend_zeroed(output, VECTOR_SEGMENT_HEADER_SIZE)?;
        put_u64(output, start, segment.object_id.get());
        put_u64(output, start + 8, segment.root.0);
        put_u32(output, start + 16, segment.vector_type.dimensions());
        output[start + 20] = segment.vector_type.element_type() as u8;
        output[start + 21] = segment.vector_type.metric() as u8;
        output[start + 22] = segment.vector_type.normalization() as u8;
        output[start + 32..start + 64].copy_from_slice(&segment.vector_type.space_id().bytes());
    }
    Ok(())
}

fn encode_statistics(
    output: &mut Vec<u8>,
    statistics: &[TableStatisticsDescriptor],
) -> Result<(), CatalogError> {
    for table in statistics {
        let start = extend_zeroed(output, STATISTICS_HEADER_SIZE)?;
        put_u64(output, start, table.table_id.get());
        put_u32(output, start + 8, table.schema_version);
        put_count(output, start + 12, table.columns.len())?;
        put_u64(output, start + 16, table.row_count);
        put_u64(
            output,
            start + 24,
            table.average_row_bytes.unwrap_or(u64::MAX),
        );
        for column in &table.columns {
            let start = extend_zeroed(output, COLUMN_STATISTICS_SIZE)?;
            put_u64(output, start, column.column_id.get());
            put_u64(output, start + 8, column.null_count);
            put_u64(output, start + 16, column.distinct_count);
        }
    }
    Ok(())
}

fn encode_objects(output: &mut Vec<u8>, objects: &[OwnedObject]) -> Result<(), CatalogError> {
    for object in objects {
        let start = extend_zeroed(output, OBJECT_HEADER_SIZE)?;
        put_u64(output, start, object.object_id.get());
        put_u16(output, start + 8, object.kind as u16);
        put_u64(output, start + 16, object.root.0);
        put_count(output, start + 24, object.pages.len())?;
        for page in &object.pages {
            output.extend_from_slice(&page.0.to_le_bytes());
        }
    }
    Ok(())
}

fn encode_tables(
    output: &mut Vec<u8>,
    tables: &[TableDescriptor],
    version: u16,
) -> Result<(), CatalogError> {
    for table in tables {
        let start = extend_zeroed(output, TABLE_HEADER_SIZE)?;
        put_u64(output, start, table.object_id.get());
        put_u64(output, start + 8, table.row_directory_root.0);
        put_u32(output, start + 16, table.schema_version);
        put_count(output, start + 20, table.columns.len())?;
        put_name_length(output, start + 24, &table.name)?;
        output.extend_from_slice(table.name.as_bytes());
        for column in &table.columns {
            let column_header_size = if version >= VECTOR_SYSTEM_VERSION {
                COLUMN_HEADER_SIZE
            } else {
                LEGACY_COLUMN_HEADER_SIZE
            };
            let start = extend_zeroed(output, column_header_size)?;
            put_u64(output, start, column.column_id.get());
            put_u32(output, start + 8, column.ordinal);
            if version < VECTOR_SYSTEM_VERSION
                && matches!(column.logical_type, LogicalType::Vector(_))
            {
                return Err(CatalogError::InvalidDescriptor(
                    "legacy catalogs cannot encode vector columns",
                ));
            }
            put_u16(output, start + 12, column.logical_type.persistent_tag());
            put_u16(
                output,
                start + 14,
                if column.nullable { COLUMN_NULLABLE } else { 0 },
            );
            put_name_length(output, start + 16, &column.name)?;
            if version >= VECTOR_SYSTEM_VERSION {
                if let LogicalType::Vector(vector_type) = column.logical_type {
                    put_u32(output, start + 20, vector_type.dimensions());
                    output[start + 24] = vector_type.element_type() as u8;
                    output[start + 25] = vector_type.metric() as u8;
                    output[start + 26] = vector_type.normalization() as u8;
                    output[start + 32..start + 64].copy_from_slice(&vector_type.space_id().bytes());
                }
            }
            output.extend_from_slice(column.name.as_bytes());
        }
    }
    Ok(())
}

fn encode_indexes(output: &mut Vec<u8>, indexes: &[IndexDescriptor]) -> Result<(), CatalogError> {
    for index in indexes {
        let start = extend_zeroed(output, INDEX_HEADER_SIZE)?;
        put_u64(output, start, index.object_id.get());
        put_u64(output, start + 8, index.table_id.get());
        put_u64(output, start + 16, index.root.0);
        put_count(output, start + 24, index.column_ids.len())?;
        put_name_length(output, start + 28, &index.name)?;
        put_u16(
            output,
            start + 30,
            if index.unique { INDEX_UNIQUE } else { 0 },
        );
        output.extend_from_slice(index.name.as_bytes());
        for column_id in &index.column_ids {
            output.extend_from_slice(&column_id.get().to_le_bytes());
        }
    }
    Ok(())
}

fn decode_system(bytes: &[u8]) -> Result<SystemCatalogSnapshot, CatalogError> {
    let mut input = Decoder::new(bytes);
    let header = input.take(SYSTEM_HEADER_SIZE)?;
    let version = read_u16(header, 4);
    if read_u32(header, 0) != SYSTEM_MAGIC
        || !matches!(
            version,
            RELATIONAL_SYSTEM_VERSION
                | STATISTICS_SYSTEM_VERSION
                | VECTOR_SYSTEM_VERSION
                | HNSW_SYSTEM_VERSION
                | FULL_TEXT_SYSTEM_VERSION
                | AI_IDENTITY_SYSTEM_VERSION
                | GENERATED_VALUE_SYSTEM_VERSION
                | SYSTEM_VERSION
        )
        || header[6..8].iter().any(|byte| *byte != 0)
        || (version == RELATIONAL_SYSTEM_VERSION && header[44..].iter().any(|byte| *byte != 0))
        || (version == STATISTICS_SYSTEM_VERSION && header[48..].iter().any(|byte| *byte != 0))
        || (version == VECTOR_SYSTEM_VERSION && header[52..].iter().any(|byte| *byte != 0))
        || (version == HNSW_SYSTEM_VERSION && header[56..].iter().any(|byte| *byte != 0))
        || (version == FULL_TEXT_SYSTEM_VERSION && header[60..].iter().any(|byte| *byte != 0))
    {
        return Err(CatalogError::InvalidHeader);
    }
    let object_count = read_count(header, 32)?;
    let table_count = read_count(header, 36)?;
    let index_count = read_count(header, 40)?;
    let statistics_count = if version >= STATISTICS_SYSTEM_VERSION {
        read_count(header, 44)?
    } else {
        0
    };
    let vector_segment_count = if version >= VECTOR_SYSTEM_VERSION {
        read_count(header, 48)?
    } else {
        0
    };
    let hnsw_index_count = if version >= HNSW_SYSTEM_VERSION {
        read_count(header, 52)?
    } else {
        0
    };
    let full_text_index_count = if version >= FULL_TEXT_SYSTEM_VERSION {
        read_count(header, 56)?
    } else {
        0
    };
    let ai_object_count = if version >= AI_IDENTITY_SYSTEM_VERSION {
        read_count(header, 60)?
    } else {
        0
    };
    let objects = decode_objects(&mut input, object_count)?;
    let tables = decode_tables(&mut input, table_count, version)?;
    let indexes = decode_indexes(&mut input, index_count)?;
    let statistics = decode_statistics(&mut input, statistics_count)?;
    let vector_segments = decode_vector_segments(&mut input, vector_segment_count)?;
    let hnsw_indexes = decode_hnsw_indexes(&mut input, hnsw_index_count)?;
    let full_text_indexes = decode_full_text_indexes(&mut input, full_text_index_count)?;
    let ai_objects = decode_ai_objects(&mut input, ai_object_count, version)?;
    if !input.is_empty() {
        return Err(CatalogError::InvalidLength);
    }
    Ok(SystemCatalogSnapshot {
        generation: read_u64(header, 8),
        next_object_id: read_u64(header, 16),
        next_column_id: read_u64(header, 24),
        objects,
        tables,
        indexes,
        statistics,
        vector_segments,
        hnsw_indexes,
        full_text_indexes,
        ai_objects,
    })
}

fn decode_ai_objects(
    input: &mut Decoder<'_>,
    count: usize,
    version: u16,
) -> Result<Vec<AiCatalogObject>, CatalogError> {
    let mut objects = Vec::with_capacity(count);
    for _ in 0..count {
        let header = input.take(AI_OBJECT_HEADER_SIZE)?;
        let object_id = ObjectId::new(read_u64(header, 0)).ok_or(CatalogError::ReservedObjectId)?;
        objects.push(match header[8] {
            1 => decode_provider(input, header, object_id)?,
            2 => decode_model(input, header, object_id)?,
            3 => decode_prompt(input, header, object_id)?,
            4 if version >= GENERATED_VALUE_SYSTEM_VERSION => {
                decode_generated_value(input, header, object_id)?
            }
            5 if version >= SYSTEM_VERSION => decode_job_queue(header, object_id)?,
            _ => return Err(CatalogError::InvalidDescriptor("invalid AI object kind")),
        });
    }
    Ok(objects)
}

fn decode_job_queue(header: &[u8], object_id: ObjectId) -> Result<AiCatalogObject, CatalogError> {
    if header[9..16].iter().any(|byte| *byte != 0) || header[40..].iter().any(|byte| *byte != 0) {
        return Err(CatalogError::InvalidReservedBytes);
    }
    Ok(AiCatalogObject::JobQueue(InferenceJobQueueDescriptor {
        object_id,
        storage_id: ObjectId::new(read_u64(header, 16)).ok_or(CatalogError::ReservedObjectId)?,
        heap_root: PageId(read_u64(header, 24)),
        idempotency_index_root: PageId(read_u64(header, 32)),
    }))
}

fn decode_generated_value(
    input: &mut Decoder<'_>,
    header: &[u8],
    object_id: ObjectId,
) -> Result<AiCatalogObject, CatalogError> {
    let flags = header[11];
    if flags & !3 != 0 {
        return Err(CatalogError::InvalidReservedBytes);
    }
    let prompt_value = read_u64(header, 48);
    let prompt_id = if flags & 1 == 0 {
        if prompt_value != 0 {
            return Err(CatalogError::InvalidReservedBytes);
        }
        None
    } else {
        Some(ObjectId::new(prompt_value).ok_or(CatalogError::ReservedObjectId)?)
    };
    let value_bytes: [u8; 32] = header[64..96].try_into().expect("fixed hash slice");
    let value_hash = if flags & 2 == 0 {
        require_zero(&value_bytes)?;
        None
    } else {
        Some(
            ContentHash::new(value_bytes)
                .ok_or(CatalogError::InvalidDescriptor("zero generated-value hash"))?,
        )
    };
    let generated_value = read_u64(header, 56);
    let generated_at_unix_micros = if flags & 2 == 0 {
        if generated_value != 0 {
            return Err(CatalogError::InvalidReservedBytes);
        }
        None
    } else {
        Some(generated_value)
    };
    let source_count = read_count(header, 12)?;
    let mut sources = Vec::with_capacity(source_count);
    for _ in 0..source_count {
        let source = input.take(64)?;
        sources.push(GeneratedValueSource {
            table_id: ObjectId::new(read_u64(source, 0)).ok_or(CatalogError::ReservedObjectId)?,
            row_id: read_u64(source, 8),
            column_id: ColumnId::new(read_u64(source, 16)).ok_or(CatalogError::ReservedColumnId)?,
            source_version: read_u64(source, 24),
            source_hash: ContentHash::new(source[32..64].try_into().expect("fixed hash slice"))
                .ok_or(CatalogError::InvalidDescriptor(
                    "zero generated source hash",
                ))?,
        });
    }
    Ok(AiCatalogObject::GeneratedValue(GeneratedValueDescriptor {
        object_id,
        output_table_id: ObjectId::new(read_u64(header, 16))
            .ok_or(CatalogError::ReservedObjectId)?,
        output_row_id: read_u64(header, 24),
        output_column_id: ColumnId::new(read_u64(header, 32))
            .ok_or(CatalogError::ReservedColumnId)?,
        sources,
        model_id: ObjectId::new(read_u64(header, 40)).ok_or(CatalogError::ReservedObjectId)?,
        prompt_id,
        parameters_hash: ContentHash::new(header[96..128].try_into().expect("fixed hash slice"))
            .ok_or(CatalogError::InvalidDescriptor(
                "zero generated parameters hash",
            ))?,
        state: GeneratedValueState::try_from(header[9])?,
        validation: GeneratedValueValidation::try_from(header[10])?,
        value_hash,
        generated_at_unix_micros,
    }))
}

fn decode_provider(
    input: &mut Decoder<'_>,
    header: &[u8],
    object_id: ObjectId,
) -> Result<AiCatalogObject, CatalogError> {
    let flags = read_u16(header, 10);
    if flags & !3 != 0 || header[24..].iter().any(|byte| *byte != 0) {
        return Err(CatalogError::InvalidReservedBytes);
    }
    let name = input.take_string(read_count(header, 12)?)?;
    let endpoint = decode_optional_string(input, read_count(header, 16)?, flags & 1 != 0)?;
    let secret_reference = decode_optional_string(input, read_count(header, 20)?, flags & 2 != 0)?;
    Ok(AiCatalogObject::Provider(ModelProviderDescriptor {
        object_id,
        name,
        kind: ModelProviderKind::try_from(header[9])?,
        endpoint,
        secret_reference,
    }))
}

fn decode_model(
    input: &mut Decoder<'_>,
    header: &[u8],
    object_id: ObjectId,
) -> Result<AiCatalogObject, CatalogError> {
    let flags = read_u16(header, 10);
    if flags & !1 != 0 || header[112..].iter().any(|byte| *byte != 0) {
        return Err(CatalogError::InvalidReservedBytes);
    }
    let dimensions = read_u32(header, 36);
    let provider_id = ObjectId::new(read_u64(header, 40)).ok_or(CatalogError::ReservedObjectId)?;
    let artifact_hash = ContentHash::new(header[48..80].try_into().expect("fixed hash slice"))
        .ok_or(CatalogError::InvalidDescriptor("zero model artifact hash"))?;
    let space_bytes: [u8; 32] = header[80..112].try_into().expect("fixed space slice");
    let vector_space_id = if dimensions == 0 {
        require_zero(&space_bytes)?;
        None
    } else {
        Some(
            coheryn_vector::VectorSpaceId::new(space_bytes)
                .ok_or(CatalogError::InvalidDescriptor("zero model vector space"))?,
        )
    };
    Ok(AiCatalogObject::Model(ModelDescriptor {
        object_id,
        name: input.take_string(read_count(header, 12)?)?,
        kind: ModelKind::try_from(header[9])?,
        version: input.take_string(read_count(header, 16)?)?,
        artifact_hash,
        provider_id,
        location: input.take_string(read_count(header, 20)?)?,
        input_schema: input.take_string(read_count(header, 24)?)?,
        output_schema: input.take_string(read_count(header, 28)?)?,
        embedding_dimensions: (dimensions != 0).then_some(dimensions),
        vector_space_id,
        license_identifier: decode_optional_string(input, read_count(header, 32)?, flags & 1 != 0)?,
    }))
}

fn decode_prompt(
    input: &mut Decoder<'_>,
    header: &[u8],
    object_id: ObjectId,
) -> Result<AiCatalogObject, CatalogError> {
    if header[9..12].iter().any(|byte| *byte != 0)
        || header[32..48].iter().any(|byte| *byte != 0)
        || header[80..].iter().any(|byte| *byte != 0)
    {
        return Err(CatalogError::InvalidReservedBytes);
    }
    let name = input.take_string(read_count(header, 12)?)?;
    let version = input.take_string(read_count(header, 16)?)?;
    let content = input.take_string(read_count(header, 20)?)?;
    let expected_output_schema = input.take_string(read_count(header, 24)?)?;
    let variable_count = read_count(header, 28)?;
    let content_hash = ContentHash::new(header[48..80].try_into().expect("fixed hash slice"))
        .ok_or(CatalogError::InvalidDescriptor("zero prompt content hash"))?;
    let mut input_variables = Vec::with_capacity(variable_count);
    for _ in 0..variable_count {
        let length = usize::from(read_u16(input.take(2)?, 0));
        input_variables.push(input.take_string(length)?);
    }
    Ok(AiCatalogObject::Prompt(PromptDescriptor {
        object_id,
        name,
        version,
        content,
        content_hash,
        input_variables,
        expected_output_schema,
    }))
}

fn decode_optional_string(
    input: &mut Decoder<'_>,
    length: usize,
    present: bool,
) -> Result<Option<String>, CatalogError> {
    if present {
        Ok(Some(input.take_string(length)?))
    } else if length == 0 {
        Ok(None)
    } else {
        Err(CatalogError::InvalidReservedBytes)
    }
}

fn decode_full_text_indexes(
    input: &mut Decoder<'_>,
    count: usize,
) -> Result<Vec<FullTextIndexDescriptor>, CatalogError> {
    let mut indexes = Vec::with_capacity(count);
    for _ in 0..count {
        let header = input.take(FULL_TEXT_INDEX_HEADER_SIZE)?;
        require_zero(&header[39..40])?;
        require_zero(&header[56..])?;
        indexes.push(FullTextIndexDescriptor {
            object_id: ObjectId::new(read_u64(header, 0)).ok_or(CatalogError::ReservedObjectId)?,
            table_id: ObjectId::new(read_u64(header, 8)).ok_or(CatalogError::ReservedObjectId)?,
            column_id: super::ColumnId::new(read_u64(header, 16))
                .ok_or(CatalogError::ReservedColumnId)?,
            root: PageId(read_u64(header, 24)),
            schema_version: read_u32(header, 32),
            tokenizer_version: coheryn_fulltext::TokenizerVersion::new(read_u16(header, 36))
                .ok_or(CatalogError::InvalidDescriptor(
                    "invalid full-text tokenizer version",
                ))?,
            state: FullTextIndexState::try_from(header[38])?,
            build_generation: read_u64(header, 40),
            applied_commit_sequence: read_u64(header, 48),
        });
    }
    Ok(indexes)
}

fn decode_hnsw_indexes(
    input: &mut Decoder<'_>,
    count: usize,
) -> Result<Vec<HnswIndexDescriptor>, CatalogError> {
    let mut indexes = Vec::with_capacity(count);
    for _ in 0..count {
        let header = input.take(HNSW_INDEX_HEADER_SIZE)?;
        require_zero(&header[42..44])?;
        require_zero(&header[96..])?;
        let element_type = match header[36] {
            1 => VectorElementType::F32,
            2 => VectorElementType::F16,
            3 => VectorElementType::I8,
            _ => {
                return Err(CatalogError::InvalidDescriptor(
                    "invalid HNSW vector element type",
                ))
            }
        };
        let metric = match header[37] {
            1 => DistanceMetric::Cosine,
            2 => DistanceMetric::NegativeDotProduct,
            3 => DistanceMetric::SquaredEuclidean,
            _ => {
                return Err(CatalogError::InvalidDescriptor(
                    "invalid HNSW vector metric",
                ))
            }
        };
        let normalization = match header[38] {
            1 => NormalizationPolicy::Unrestricted,
            2 => NormalizationPolicy::RequiredUnit,
            _ => {
                return Err(CatalogError::InvalidDescriptor(
                    "invalid HNSW vector normalization",
                ))
            }
        };
        let space = VectorSpaceId::new(
            header[64..96]
                .try_into()
                .map_err(|_| CatalogError::InvalidDescriptor("invalid HNSW vector space"))?,
        )
        .ok_or(CatalogError::InvalidDescriptor(
            "reserved HNSW vector space",
        ))?;
        indexes.push(HnswIndexDescriptor {
            object_id: ObjectId::new(read_u64(header, 0)).ok_or(CatalogError::ReservedObjectId)?,
            segment_id: ObjectId::new(read_u64(header, 8)).ok_or(CatalogError::ReservedObjectId)?,
            root: PageId(read_u64(header, 16)),
            source_root: PageId(read_u64(header, 24)),
            vector_type: VectorType::new(
                element_type,
                read_u32(header, 32),
                metric,
                normalization,
                space,
            )
            .map_err(|_| CatalogError::InvalidDescriptor("invalid HNSW vector dimensions"))?,
            state: HnswIndexState::try_from(header[39])?,
            m: read_u16(header, 40),
            ef_construction: read_u32(header, 44),
            build_generation: read_u64(header, 48),
            applied_commit_sequence: read_u64(header, 56),
        });
    }
    Ok(indexes)
}

fn decode_vector_segments(
    input: &mut Decoder<'_>,
    count: usize,
) -> Result<Vec<VectorSegmentDescriptor>, CatalogError> {
    let mut segments = Vec::with_capacity(count);
    for _ in 0..count {
        let header = input.take(VECTOR_SEGMENT_HEADER_SIZE)?;
        require_zero(&header[23..32])?;
        require_zero(&header[64..80])?;
        let element_type = match header[20] {
            1 => VectorElementType::F32,
            2 => VectorElementType::F16,
            3 => VectorElementType::I8,
            _ => {
                return Err(CatalogError::InvalidDescriptor(
                    "invalid vector element type",
                ))
            }
        };
        let metric = match header[21] {
            1 => DistanceMetric::Cosine,
            2 => DistanceMetric::NegativeDotProduct,
            3 => DistanceMetric::SquaredEuclidean,
            _ => return Err(CatalogError::InvalidDescriptor("invalid vector metric")),
        };
        let normalization = match header[22] {
            1 => NormalizationPolicy::Unrestricted,
            2 => NormalizationPolicy::RequiredUnit,
            _ => {
                return Err(CatalogError::InvalidDescriptor(
                    "invalid vector normalization",
                ))
            }
        };
        let space = VectorSpaceId::new(
            header[32..64]
                .try_into()
                .map_err(|_| CatalogError::InvalidDescriptor("invalid vector space"))?,
        )
        .ok_or(CatalogError::InvalidDescriptor("reserved vector space"))?;
        segments.push(VectorSegmentDescriptor {
            object_id: ObjectId::new(read_u64(header, 0)).ok_or(CatalogError::ReservedObjectId)?,
            root: PageId(read_u64(header, 8)),
            vector_type: VectorType::new(
                element_type,
                read_u32(header, 16),
                metric,
                normalization,
                space,
            )
            .map_err(|_| CatalogError::InvalidDescriptor("invalid vector dimensions"))?,
        });
    }
    Ok(segments)
}

fn decode_statistics(
    input: &mut Decoder<'_>,
    count: usize,
) -> Result<Vec<TableStatisticsDescriptor>, CatalogError> {
    let mut statistics = Vec::with_capacity(count);
    for _ in 0..count {
        let header = input.take(STATISTICS_HEADER_SIZE)?;
        require_zero(&header[32..])?;
        let column_count = read_count(header, 12)?;
        let mut columns = Vec::with_capacity(column_count);
        for _ in 0..column_count {
            let column = input.take(COLUMN_STATISTICS_SIZE)?;
            require_zero(&column[24..])?;
            columns.push(ColumnStatisticsDescriptor {
                column_id: ColumnId::new(read_u64(column, 0))
                    .ok_or(CatalogError::ReservedColumnId)?,
                null_count: read_u64(column, 8),
                distinct_count: read_u64(column, 16),
            });
        }
        let average = read_u64(header, 24);
        statistics.push(TableStatisticsDescriptor {
            table_id: ObjectId::new(read_u64(header, 0)).ok_or(CatalogError::ReservedObjectId)?,
            schema_version: read_u32(header, 8),
            row_count: read_u64(header, 16),
            average_row_bytes: (average != u64::MAX).then_some(average),
            columns,
        });
    }
    Ok(statistics)
}

fn decode_objects(input: &mut Decoder<'_>, count: usize) -> Result<Vec<OwnedObject>, CatalogError> {
    let mut objects = Vec::with_capacity(count);
    for _ in 0..count {
        let header = input.take(OBJECT_HEADER_SIZE)?;
        require_zero(&header[10..16])?;
        require_zero(&header[28..32])?;
        let page_count = read_count(header, 24)?;
        let mut pages = Vec::with_capacity(page_count);
        for _ in 0..page_count {
            pages.push(PageId(input.u64()?));
        }
        objects.push(OwnedObject {
            object_id: ObjectId::new(read_u64(header, 0)).ok_or(CatalogError::ReservedObjectId)?,
            kind: ObjectKind::try_from(read_u16(header, 8))?,
            root: PageId(read_u64(header, 16)),
            pages,
        });
    }
    Ok(objects)
}

fn decode_tables(
    input: &mut Decoder<'_>,
    count: usize,
    version: u16,
) -> Result<Vec<TableDescriptor>, CatalogError> {
    let mut tables = Vec::with_capacity(count);
    for _ in 0..count {
        let header = input.take(TABLE_HEADER_SIZE)?;
        require_zero(&header[26..32])?;
        let column_count = read_count(header, 20)?;
        let name = input.name(read_u16(header, 24))?;
        let mut columns = Vec::with_capacity(column_count);
        for _ in 0..column_count {
            columns.push(decode_column(input, version)?);
        }
        tables.push(TableDescriptor {
            object_id: ObjectId::new(read_u64(header, 0)).ok_or(CatalogError::ReservedObjectId)?,
            schema_version: read_u32(header, 16),
            name,
            row_directory_root: PageId(read_u64(header, 8)),
            columns,
        });
    }
    Ok(tables)
}

fn decode_column(input: &mut Decoder<'_>, version: u16) -> Result<ColumnDescriptor, CatalogError> {
    let header = if version >= VECTOR_SYSTEM_VERSION {
        input.take(COLUMN_HEADER_SIZE)?
    } else {
        input.take(LEGACY_COLUMN_HEADER_SIZE)?
    };
    let flags = read_u16(header, 14);
    if flags & !COLUMN_NULLABLE != 0 {
        return Err(CatalogError::InvalidReservedBytes);
    }
    let tag = read_u16(header, 12);
    let logical_type = if tag == 7 && version >= VECTOR_SYSTEM_VERSION {
        require_zero(&header[18..20])?;
        require_zero(&header[27..32])?;
        let space: [u8; 32] = header[32..64]
            .try_into()
            .map_err(|_| CatalogError::InvalidDescriptor("invalid vector metadata"))?;
        let element_type = match header[24] {
            1 => VectorElementType::F32,
            2 => VectorElementType::F16,
            3 => VectorElementType::I8,
            _ => {
                return Err(CatalogError::InvalidDescriptor(
                    "invalid vector element type",
                ))
            }
        };
        let metric = match header[25] {
            1 => DistanceMetric::Cosine,
            2 => DistanceMetric::NegativeDotProduct,
            3 => DistanceMetric::SquaredEuclidean,
            _ => return Err(CatalogError::InvalidDescriptor("invalid vector metric")),
        };
        let normalization = match header[26] {
            1 => NormalizationPolicy::Unrestricted,
            2 => NormalizationPolicy::RequiredUnit,
            _ => {
                return Err(CatalogError::InvalidDescriptor(
                    "invalid vector normalization",
                ))
            }
        };
        let space_id = VectorSpaceId::new(space)
            .ok_or(CatalogError::InvalidDescriptor("reserved vector space"))?;
        LogicalType::Vector(
            VectorType::new(
                element_type,
                read_u32(header, 20),
                metric,
                normalization,
                space_id,
            )
            .map_err(|_| CatalogError::InvalidDescriptor("invalid vector dimensions"))?,
        )
    } else {
        require_zero(&header[18..])?;
        LogicalType::try_from(tag)?
    };
    Ok(ColumnDescriptor {
        column_id: ColumnId::new(read_u64(header, 0)).ok_or(CatalogError::ReservedColumnId)?,
        ordinal: read_u32(header, 8),
        name: input.name(read_u16(header, 16))?,
        logical_type,
        nullable: flags & COLUMN_NULLABLE != 0,
    })
}

fn decode_indexes(
    input: &mut Decoder<'_>,
    count: usize,
) -> Result<Vec<IndexDescriptor>, CatalogError> {
    let mut indexes = Vec::with_capacity(count);
    for _ in 0..count {
        let header = input.take(INDEX_HEADER_SIZE)?;
        require_zero(&header[32..40])?;
        let flags = read_u16(header, 30);
        if flags & !INDEX_UNIQUE != 0 {
            return Err(CatalogError::InvalidReservedBytes);
        }
        let column_count = read_count(header, 24)?;
        let name = input.name(read_u16(header, 28))?;
        let mut column_ids = Vec::with_capacity(column_count);
        for _ in 0..column_count {
            column_ids.push(ColumnId::new(input.u64()?).ok_or(CatalogError::ReservedColumnId)?);
        }
        indexes.push(IndexDescriptor {
            object_id: ObjectId::new(read_u64(header, 0)).ok_or(CatalogError::ReservedObjectId)?,
            table_id: ObjectId::new(read_u64(header, 8)).ok_or(CatalogError::ReservedObjectId)?,
            name,
            root: PageId(read_u64(header, 16)),
            unique: flags & INDEX_UNIQUE != 0,
            column_ids,
        });
    }
    Ok(indexes)
}

struct Decoder<'a> {
    bytes: &'a [u8],
    cursor: usize,
}

impl<'a> Decoder<'a> {
    const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, cursor: 0 }
    }

    fn take(&mut self, length: usize) -> Result<&'a [u8], CatalogError> {
        let end = self
            .cursor
            .checked_add(length)
            .ok_or(CatalogError::CatalogTooLarge)?;
        let result = self
            .bytes
            .get(self.cursor..end)
            .ok_or(CatalogError::Truncated)?;
        self.cursor = end;
        Ok(result)
    }

    fn u64(&mut self) -> Result<u64, CatalogError> {
        Ok(read_u64(self.take(8)?, 0))
    }

    fn name(&mut self, length: u16) -> Result<String, CatalogError> {
        let bytes = self.take(usize::from(length))?;
        String::from_utf8(bytes.to_vec()).map_err(|_| CatalogError::InvalidName)
    }

    fn take_string(&mut self, length: usize) -> Result<String, CatalogError> {
        let bytes = self.take(length)?;
        String::from_utf8(bytes.to_vec()).map_err(|_| CatalogError::InvalidName)
    }

    fn is_empty(&self) -> bool {
        self.cursor == self.bytes.len()
    }
}

fn extend_zeroed(output: &mut Vec<u8>, length: usize) -> Result<usize, CatalogError> {
    let start = output.len();
    let end = start
        .checked_add(length)
        .ok_or(CatalogError::CatalogTooLarge)?;
    output.resize(end, 0);
    Ok(start)
}

fn put_count(output: &mut [u8], offset: usize, count: usize) -> Result<(), CatalogError> {
    put_u32(
        output,
        offset,
        u32::try_from(count).map_err(|_| CatalogError::CatalogTooLarge)?,
    );
    Ok(())
}

fn put_name_length(output: &mut [u8], offset: usize, name: &str) -> Result<(), CatalogError> {
    put_u16(
        output,
        offset,
        u16::try_from(name.len()).map_err(|_| CatalogError::CatalogTooLarge)?,
    );
    Ok(())
}

fn require_zero(bytes: &[u8]) -> Result<(), CatalogError> {
    if bytes.iter().any(|byte| *byte != 0) {
        Err(CatalogError::InvalidReservedBytes)
    } else {
        Ok(())
    }
}

fn read_count(bytes: &[u8], offset: usize) -> Result<usize, CatalogError> {
    usize::try_from(read_u32(bytes, offset)).map_err(|_| CatalogError::CatalogTooLarge)
}

fn put_u16(bytes: &mut [u8], offset: usize, value: u16) {
    bytes[offset..offset + 2].copy_from_slice(&value.to_le_bytes());
}

fn put_u32(bytes: &mut [u8], offset: usize, value: u32) {
    bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}

fn put_u64(bytes: &mut [u8], offset: usize, value: u64) {
    bytes[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
}

fn read_u16(bytes: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes(
        bytes[offset..offset + 2]
            .try_into()
            .expect("checked bounds"),
    )
}

fn read_u32(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(
        bytes[offset..offset + 4]
            .try_into()
            .expect("checked bounds"),
    )
}

fn read_u64(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(
        bytes[offset..offset + 8]
            .try_into()
            .expect("checked bounds"),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use coheryn_page::PageType;
    use coheryn_storage::{CreateOptions, DatabaseFile};

    fn snapshot(table_root: PageId, heap: PageId, columns: usize) -> SystemCatalogSnapshot {
        let table_id = ObjectId::new(1).unwrap();
        SystemCatalogSnapshot {
            generation: 1,
            next_object_id: 2,
            next_column_id: columns as u64 + 1,
            objects: vec![OwnedObject {
                object_id: table_id,
                kind: ObjectKind::Table,
                root: table_root,
                pages: vec![table_root, heap],
            }],
            tables: vec![TableDescriptor {
                object_id: table_id,
                schema_version: 1,
                name: "Documents".into(),
                row_directory_root: table_root,
                columns: (0..columns)
                    .map(|ordinal| ColumnDescriptor {
                        column_id: ColumnId::new(ordinal as u64 + 1).unwrap(),
                        ordinal: u32::try_from(ordinal).unwrap(),
                        name: format!("column_{ordinal}"),
                        logical_type: LogicalType::Text,
                        nullable: ordinal % 2 == 0,
                    })
                    .collect(),
            }],
            indexes: Vec::new(),
            statistics: Vec::new(),
            vector_segments: Vec::new(),
            hnsw_indexes: Vec::new(),
            full_text_indexes: Vec::new(),
            ai_objects: Vec::new(),
        }
    }

    #[test]
    fn system_catalog_round_trips_across_multiple_pages() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("system-catalog.coh");
        let mut database = DatabaseFile::create(&path, CreateOptions::default()).unwrap();
        let table_root = database.allocate_page(PageType::BTreeInternal).unwrap();
        let heap = database.allocate_page(PageType::Heap).unwrap();
        let expected = snapshot(table_root, heap, 800);
        let pool = Arc::new(BufferPool::new(database, 2).unwrap());
        let catalog = SystemCatalog::publish(Arc::clone(&pool), expected.clone()).unwrap();
        assert!(catalog.catalog_pages.len() >= 3);
        let root = catalog.root_page();
        drop(catalog);
        drop(pool);

        let database = DatabaseFile::open(path).unwrap();
        assert_eq!(database.metadata().catalog_root, root);
        let pool = Arc::new(BufferPool::new(database, 2).unwrap());
        let reopened = SystemCatalog::open(pool, root).unwrap();
        assert_eq!(reopened.snapshot(), &expected);
        assert!(reopened.protected_pages().contains(&heap));
    }

    #[test]
    fn decoder_rejects_unknown_logical_type() {
        let mut encoded = encode_system(&snapshot(PageId(20), PageId(21), 1)).unwrap();
        let column_header =
            SYSTEM_HEADER_SIZE + OBJECT_HEADER_SIZE + 16 + TABLE_HEADER_SIZE + "Documents".len();
        put_u16(&mut encoded, column_header + 12, 99);
        assert!(matches!(
            decode_system(&encoded),
            Err(CatalogError::InvalidLogicalType(99))
        ));
    }

    #[test]
    fn statistics_round_trip_and_version_two_remains_readable() {
        let mut expected = snapshot(PageId(20), PageId(21), 1);
        expected.statistics.push(TableStatisticsDescriptor {
            table_id: ObjectId::new(1).unwrap(),
            schema_version: 1,
            row_count: 7,
            average_row_bytes: Some(24),
            columns: vec![ColumnStatisticsDescriptor {
                column_id: ColumnId::new(1).unwrap(),
                null_count: 2,
                distinct_count: 4,
            }],
        });
        let encoded = encode_system(&expected).unwrap();
        assert_eq!(decode_system(&encoded).unwrap(), expected);
        let previous = snapshot(PageId(20), PageId(21), 1);
        for version in [RELATIONAL_SYSTEM_VERSION, STATISTICS_SYSTEM_VERSION] {
            let encoded = encode_system_version(&previous, version).unwrap();
            assert_eq!(decode_system(&encoded).unwrap(), previous);
        }
    }

    #[test]
    fn vector_column_metadata_round_trips_from_version_four_forward() {
        let mut expected = snapshot(PageId(20), PageId(21), 1);
        let vector_type = VectorType::new(
            VectorElementType::F16,
            768,
            DistanceMetric::Cosine,
            NormalizationPolicy::RequiredUnit,
            VectorSpaceId::new([7; 32]).unwrap(),
        )
        .unwrap();
        expected.tables[0].columns[0].logical_type = LogicalType::Vector(vector_type);
        let encoded = encode_system(&expected).unwrap();
        assert_eq!(decode_system(&encoded).unwrap(), expected);
        let encoded = encode_system_version(&expected, VECTOR_SYSTEM_VERSION).unwrap();
        assert_eq!(decode_system(&encoded).unwrap(), expected);
        assert!(matches!(
            encode_system_version(&expected, STATISTICS_SYSTEM_VERSION),
            Err(CatalogError::InvalidDescriptor(_))
        ));
    }

    #[test]
    fn hnsw_metadata_round_trips_from_version_five() {
        let mut expected = snapshot(PageId(20), PageId(21), 1);
        let segment_id = ObjectId::new(2).unwrap();
        let index_id = ObjectId::new(3).unwrap();
        let vector_type = VectorType::new(
            VectorElementType::F32,
            384,
            DistanceMetric::Cosine,
            NormalizationPolicy::Unrestricted,
            VectorSpaceId::new([9; 32]).unwrap(),
        )
        .unwrap();
        expected.next_object_id = 4;
        expected.objects.extend([
            OwnedObject {
                object_id: segment_id,
                kind: ObjectKind::VectorSegment,
                root: PageId(30),
                pages: vec![PageId(30)],
            },
            OwnedObject {
                object_id: index_id,
                kind: ObjectKind::HnswIndex,
                root: PageId(40),
                pages: vec![PageId(40), PageId(41)],
            },
        ]);
        expected.vector_segments.push(VectorSegmentDescriptor {
            object_id: segment_id,
            root: PageId(30),
            vector_type,
        });
        expected.hnsw_indexes.push(HnswIndexDescriptor {
            object_id: index_id,
            segment_id,
            root: PageId(40),
            source_root: PageId(30),
            vector_type,
            m: 16,
            ef_construction: 200,
            build_generation: 1,
            applied_commit_sequence: 0,
            state: HnswIndexState::Current,
        });
        let encoded = encode_system(&expected).unwrap();
        assert_eq!(decode_system(&encoded).unwrap(), expected);
        let encoded = encode_system_version(&expected, HNSW_SYSTEM_VERSION).unwrap();
        assert_eq!(decode_system(&encoded).unwrap(), expected);
        assert!(matches!(
            encode_system_version(&expected, VECTOR_SYSTEM_VERSION),
            Err(CatalogError::InvalidDescriptor(_))
        ));
    }

    #[test]
    fn full_text_metadata_round_trips_from_version_six() {
        let mut expected = snapshot(PageId(20), PageId(21), 1);
        let index_id = ObjectId::new(2).unwrap();
        expected.next_object_id = 3;
        expected.objects.push(OwnedObject {
            object_id: index_id,
            kind: ObjectKind::FullTextIndex,
            root: PageId(30),
            pages: vec![PageId(30), PageId(31)],
        });
        expected.full_text_indexes.push(FullTextIndexDescriptor {
            object_id: index_id,
            table_id: ObjectId::new(1).unwrap(),
            column_id: ColumnId::new(1).unwrap(),
            root: PageId(30),
            schema_version: 1,
            tokenizer_version: coheryn_fulltext::TokenizerVersion::UNICODE_ALPHANUMERIC_V1,
            build_generation: 2,
            applied_commit_sequence: 7,
            state: FullTextIndexState::Current,
        });
        let encoded = encode_system(&expected).unwrap();
        assert_eq!(decode_system(&encoded).unwrap(), expected);
        let encoded_v8 = encode_system_version(&expected, GENERATED_VALUE_SYSTEM_VERSION).unwrap();
        assert_eq!(decode_system(&encoded_v8).unwrap(), expected);
        assert!(matches!(
            encode_system_version(&expected, HNSW_SYSTEM_VERSION),
            Err(CatalogError::InvalidDescriptor(_))
        ));
    }

    #[test]
    fn ai_identity_metadata_round_trips_from_version_seven() {
        let mut expected = snapshot(PageId(20), PageId(21), 1);
        expected.next_object_id = 5;
        let provider_id = ObjectId::new(2).unwrap();
        expected
            .ai_objects
            .push(AiCatalogObject::Provider(ModelProviderDescriptor {
                object_id: provider_id,
                name: "local_onnx".into(),
                kind: ModelProviderKind::Onnx,
                endpoint: Some("file://models".into()),
                secret_reference: None,
            }));
        expected
            .ai_objects
            .push(AiCatalogObject::Model(ModelDescriptor {
                object_id: ObjectId::new(3).unwrap(),
                name: "embedder".into(),
                kind: ModelKind::Embedding,
                version: "2.1".into(),
                artifact_hash: ContentHash::sha256(b"model artifact"),
                provider_id,
                location: "file://models/embedder.onnx".into(),
                input_schema: "TEXT".into(),
                output_schema: "VECTOR<F32,384>".into(),
                embedding_dimensions: Some(384),
                vector_space_id: Some(coheryn_vector::VectorSpaceId::new([7; 32]).unwrap()),
                license_identifier: Some("Apache-2.0".into()),
            }));
        let content = "Summarize {{history}}".to_owned();
        expected
            .ai_objects
            .push(AiCatalogObject::Prompt(PromptDescriptor {
                object_id: ObjectId::new(4).unwrap(),
                name: "summary".into(),
                version: "4".into(),
                content_hash: ContentHash::sha256(content.as_bytes()),
                content,
                input_variables: vec!["history".into()],
                expected_output_schema: "TEXT".into(),
            }));
        expected.validate().unwrap();
        let encoded = encode_system(&expected).unwrap();
        assert_eq!(decode_system(&encoded).unwrap(), expected);
        let encoded_v7 = encode_system_version(&expected, AI_IDENTITY_SYSTEM_VERSION).unwrap();
        assert_eq!(decode_system(&encoded_v7).unwrap(), expected);
        let mut prefix = expected.clone();
        prefix.ai_objects.clear();
        let ai_offset = encode_system(&prefix).unwrap().len();
        let mut corrupt = encoded.clone();
        corrupt[ai_offset + 120] = 1;
        assert!(matches!(
            decode_system(&corrupt),
            Err(CatalogError::InvalidReservedBytes)
        ));
        assert!(matches!(
            encode_system_version(&expected, FULL_TEXT_SYSTEM_VERSION),
            Err(CatalogError::InvalidDescriptor(_))
        ));
    }

    #[test]
    fn generated_value_metadata_round_trips_only_in_version_eight() {
        let mut expected = snapshot(PageId(20), PageId(21), 2);
        let provider_id = ObjectId::new(2).unwrap();
        let model_id = ObjectId::new(3).unwrap();
        let prompt_id = ObjectId::new(4).unwrap();
        expected.next_object_id = 6;
        expected.ai_objects.extend([
            AiCatalogObject::Provider(ModelProviderDescriptor {
                object_id: provider_id,
                name: "local".into(),
                kind: ModelProviderKind::Onnx,
                endpoint: None,
                secret_reference: None,
            }),
            AiCatalogObject::Model(ModelDescriptor {
                object_id: model_id,
                name: "summarizer".into(),
                kind: ModelKind::Generative,
                version: "1".into(),
                artifact_hash: ContentHash::sha256(b"summarizer-v1"),
                provider_id,
                location: "summarizer.onnx".into(),
                input_schema: "TEXT".into(),
                output_schema: "TEXT".into(),
                embedding_dimensions: None,
                vector_space_id: None,
                license_identifier: None,
            }),
            AiCatalogObject::Prompt(PromptDescriptor {
                object_id: prompt_id,
                name: "summary".into(),
                version: "3".into(),
                content: "Summarize {{body}}".into(),
                content_hash: ContentHash::sha256(b"Summarize {{body}}"),
                input_variables: vec!["body".into()],
                expected_output_schema: "TEXT".into(),
            }),
            AiCatalogObject::GeneratedValue(GeneratedValueDescriptor {
                object_id: ObjectId::new(5).unwrap(),
                output_table_id: ObjectId::new(1).unwrap(),
                output_row_id: 9,
                output_column_id: ColumnId::new(2).unwrap(),
                sources: vec![GeneratedValueSource {
                    table_id: ObjectId::new(1).unwrap(),
                    row_id: 9,
                    column_id: ColumnId::new(1).unwrap(),
                    source_version: 7,
                    source_hash: ContentHash::sha256(b"source-v7"),
                }],
                model_id,
                prompt_id: Some(prompt_id),
                parameters_hash: ContentHash::sha256(b"temperature=0"),
                state: GeneratedValueState::Current,
                validation: GeneratedValueValidation::Valid,
                value_hash: Some(ContentHash::sha256(b"summary")),
                generated_at_unix_micros: Some(1_725_000_000_000_000),
            }),
        ]);
        expected.validate().unwrap();
        let encoded = encode_system(&expected).unwrap();
        assert_eq!(decode_system(&encoded).unwrap(), expected);
        assert!(matches!(
            encode_system_version(&expected, AI_IDENTITY_SYSTEM_VERSION),
            Err(CatalogError::InvalidDescriptor(
                "legacy AI catalogs cannot encode generated values"
            ))
        ));

        let mut prefix = expected.clone();
        prefix.ai_objects.pop();
        let generated_offset = encode_system(&prefix).unwrap().len();
        let mut corrupt = encoded;
        corrupt[generated_offset + 11] = 4;
        assert!(matches!(
            decode_system(&corrupt),
            Err(CatalogError::InvalidReservedBytes)
        ));
    }

    #[test]
    fn inference_job_queue_roots_round_trip_only_in_version_nine() {
        let mut expected = snapshot(PageId(20), PageId(21), 1);
        let queue_id = ObjectId::new(2).unwrap();
        let storage_id = ObjectId::new(3).unwrap();
        expected.next_object_id = 4;
        expected.objects.push(OwnedObject {
            object_id: storage_id,
            kind: ObjectKind::AiJobQueue,
            root: PageId(30),
            pages: vec![PageId(30), PageId(31)],
        });
        expected
            .ai_objects
            .push(AiCatalogObject::JobQueue(InferenceJobQueueDescriptor {
                object_id: queue_id,
                storage_id,
                heap_root: PageId(30),
                idempotency_index_root: PageId(31),
            }));
        expected.validate().unwrap();
        let encoded = encode_system(&expected).unwrap();
        assert_eq!(decode_system(&encoded).unwrap(), expected);
        assert!(matches!(
            encode_system_version(&expected, GENERATED_VALUE_SYSTEM_VERSION),
            Err(CatalogError::InvalidDescriptor(
                "legacy AI catalogs cannot encode an inference job queue"
            ))
        ));
        let mut corrupt = encoded;
        let mut prefix = expected.clone();
        prefix.ai_objects.clear();
        let queue_offset = encode_system(&prefix).unwrap().len();
        corrupt[queue_offset + 40] = 1;
        assert!(matches!(
            decode_system(&corrupt),
            Err(CatalogError::InvalidReservedBytes)
        ));
    }
}
