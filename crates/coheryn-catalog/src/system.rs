use super::{
    publish_chain, read_snapshot, reclaim_pages, CatalogError, ColumnDescriptor, ColumnId,
    ColumnStatisticsDescriptor, IndexDescriptor, LogicalType, ObjectId, ObjectKind, OwnedObject,
    ReclamationReport, SystemCatalogSnapshot, TableDescriptor, TableStatisticsDescriptor,
};
use coheryn_buffer::BufferPool;
use coheryn_page::PageId;
use coheryn_storage::PageStore;
use std::sync::atomic::AtomicU64;
use std::sync::Arc;

const SYSTEM_MAGIC: u32 = u32::from_le_bytes(*b"COHS");
const SYSTEM_VERSION: u16 = 3;
const PREVIOUS_SYSTEM_VERSION: u16 = 2;
const SYSTEM_HEADER_SIZE: usize = 64;
const OBJECT_HEADER_SIZE: usize = 32;
const TABLE_HEADER_SIZE: usize = 32;
const COLUMN_HEADER_SIZE: usize = 24;
const INDEX_HEADER_SIZE: usize = 40;
const STATISTICS_HEADER_SIZE: usize = 40;
const COLUMN_STATISTICS_SIZE: usize = 32;
const COLUMN_NULLABLE: u16 = 1;
const INDEX_UNIQUE: u16 = 1;

/// Durable version-3 relational system catalog.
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

    /// Opens and fully validates a version-2 or version-3 catalog at `root`.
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
    let mut output = vec![0; SYSTEM_HEADER_SIZE];
    put_u32(&mut output, 0, SYSTEM_MAGIC);
    put_u16(&mut output, 4, SYSTEM_VERSION);
    put_u64(&mut output, 8, snapshot.generation);
    put_u64(&mut output, 16, snapshot.next_object_id);
    put_u64(&mut output, 24, snapshot.next_column_id);
    put_count(&mut output, 32, snapshot.objects.len())?;
    put_count(&mut output, 36, snapshot.tables.len())?;
    put_count(&mut output, 40, snapshot.indexes.len())?;
    put_count(&mut output, 44, snapshot.statistics.len())?;
    encode_objects(&mut output, &snapshot.objects)?;
    encode_tables(&mut output, &snapshot.tables)?;
    encode_indexes(&mut output, &snapshot.indexes)?;
    encode_statistics(&mut output, &snapshot.statistics)?;
    Ok(output)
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

fn encode_tables(output: &mut Vec<u8>, tables: &[TableDescriptor]) -> Result<(), CatalogError> {
    for table in tables {
        let start = extend_zeroed(output, TABLE_HEADER_SIZE)?;
        put_u64(output, start, table.object_id.get());
        put_u64(output, start + 8, table.row_directory_root.0);
        put_u32(output, start + 16, table.schema_version);
        put_count(output, start + 20, table.columns.len())?;
        put_name_length(output, start + 24, &table.name)?;
        output.extend_from_slice(table.name.as_bytes());
        for column in &table.columns {
            let start = extend_zeroed(output, COLUMN_HEADER_SIZE)?;
            put_u64(output, start, column.column_id.get());
            put_u32(output, start + 8, column.ordinal);
            put_u16(output, start + 12, column.logical_type as u16);
            put_u16(
                output,
                start + 14,
                if column.nullable { COLUMN_NULLABLE } else { 0 },
            );
            put_name_length(output, start + 16, &column.name)?;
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
        || !matches!(version, PREVIOUS_SYSTEM_VERSION | SYSTEM_VERSION)
        || header[6..8].iter().any(|byte| *byte != 0)
        || (version == PREVIOUS_SYSTEM_VERSION && header[44..].iter().any(|byte| *byte != 0))
        || (version == SYSTEM_VERSION && header[48..].iter().any(|byte| *byte != 0))
    {
        return Err(CatalogError::InvalidHeader);
    }
    let object_count = read_count(header, 32)?;
    let table_count = read_count(header, 36)?;
    let index_count = read_count(header, 40)?;
    let statistics_count = if version == SYSTEM_VERSION {
        read_count(header, 44)?
    } else {
        0
    };
    let objects = decode_objects(&mut input, object_count)?;
    let tables = decode_tables(&mut input, table_count)?;
    let indexes = decode_indexes(&mut input, index_count)?;
    let statistics = decode_statistics(&mut input, statistics_count)?;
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
    })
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
) -> Result<Vec<TableDescriptor>, CatalogError> {
    let mut tables = Vec::with_capacity(count);
    for _ in 0..count {
        let header = input.take(TABLE_HEADER_SIZE)?;
        require_zero(&header[26..32])?;
        let column_count = read_count(header, 20)?;
        let name = input.name(read_u16(header, 24))?;
        let mut columns = Vec::with_capacity(column_count);
        for _ in 0..column_count {
            columns.push(decode_column(input)?);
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

fn decode_column(input: &mut Decoder<'_>) -> Result<ColumnDescriptor, CatalogError> {
    let header = input.take(COLUMN_HEADER_SIZE)?;
    require_zero(&header[18..24])?;
    let flags = read_u16(header, 14);
    if flags & !COLUMN_NULLABLE != 0 {
        return Err(CatalogError::InvalidReservedBytes);
    }
    Ok(ColumnDescriptor {
        column_id: ColumnId::new(read_u64(header, 0)).ok_or(CatalogError::ReservedColumnId)?,
        ordinal: read_u32(header, 8),
        name: input.name(read_u16(header, 16))?,
        logical_type: LogicalType::try_from(read_u16(header, 12))?,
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
        let mut encoded = encode_system(&previous).unwrap();
        put_u16(&mut encoded, 4, PREVIOUS_SYSTEM_VERSION);
        encoded[44..48].fill(0);
        assert_eq!(decode_system(&encoded).unwrap(), previous);
    }
}
