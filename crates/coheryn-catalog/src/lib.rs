//! Durable catalog snapshots describing physical page ownership.

mod model;
mod system;

pub use model::{
    AiCatalogObject, ColumnDescriptor, ColumnId, ColumnStatisticsDescriptor, ContentHash,
    FullTextIndexDescriptor, FullTextIndexState, GeneratedValueDescriptor, GeneratedValueSource,
    GeneratedValueState, GeneratedValueValidation, HnswIndexDescriptor, HnswIndexState,
    IndexDescriptor, InferenceJobQueueDescriptor, LogicalType, ModelDescriptor, ModelKind,
    ModelProviderDescriptor, ModelProviderKind, PromptDescriptor, SystemCatalogSnapshot,
    TableDescriptor, TableStatisticsDescriptor, VectorSegmentDescriptor,
};
pub use system::SystemCatalog;

use coheryn_buffer::{BufferError, BufferPool};
use coheryn_page::{PageError, PageId, PageType, PAGE_HEADER_SIZE};
use coheryn_storage::PageStore;
use std::collections::HashSet;
use std::error::Error;
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

const MAGIC: u32 = u32::from_le_bytes(*b"COHC");
const VERSION: u16 = 1;
const HEADER_SIZE: usize = 32;
const OBJECT_HEADER_SIZE: usize = 32;
const CHAIN_MAGIC: u32 = u32::from_le_bytes(*b"COCC");
const CHAIN_VERSION: u16 = 1;
const CHAIN_HEADER_SIZE: usize = 32;
const CHAIN_FIRST: u16 = 1;
const CHAIN_LAST: u16 = 2;

/// Stable catalog object identity. Zero is reserved for system metadata.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct ObjectId(u64);

impl ObjectId {
    /// Creates a nonzero catalog identity.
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

/// Durable kind of one catalog-owned page graph.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u16)]
pub enum ObjectKind {
    /// Transactional heap and its row directory.
    Table = 1,
    /// Secondary ordered index.
    Index = 2,
    /// Internal engine-owned structure.
    System = 3,
    /// Authoritative dense-vector record segment.
    VectorSegment = 4,
    /// Rebuildable HNSW vector acceleration graph.
    HnswIndex = 5,
    /// Rebuildable full-text acceleration segment.
    FullTextIndex = 6,
    /// Authoritative transactional AI inference job queue and idempotency index.
    AiJobQueue = 7,
}

impl TryFrom<u16> for ObjectKind {
    type Error = CatalogError;

    fn try_from(value: u16) -> Result<Self, Self::Error> {
        match value {
            1 => Ok(Self::Table),
            2 => Ok(Self::Index),
            3 => Ok(Self::System),
            4 => Ok(Self::VectorSegment),
            5 => Ok(Self::HnswIndex),
            6 => Ok(Self::FullTextIndex),
            7 => Ok(Self::AiJobQueue),
            _ => Err(CatalogError::InvalidObjectKind(value)),
        }
    }
}

/// One catalog object and its complete currently reachable page mark set.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OwnedObject {
    /// Stable object identity.
    pub object_id: ObjectId,
    /// Object storage kind.
    pub kind: ObjectKind,
    /// Stable entry root for this object.
    pub root: PageId,
    /// Sorted unique pages reachable from `root`, including the root.
    pub pages: Vec<PageId>,
}

/// Immutable durable ownership snapshot.
pub struct OwnershipCatalog<S: PageStore> {
    pool: Arc<BufferPool<S>>,
    root: PageId,
    catalog_pages: Vec<PageId>,
    objects: Vec<OwnedObject>,
    sweep_cursor: AtomicU64,
}

/// Counts from one bounded global ownership sweep.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ReclamationReport {
    /// Allocated page IDs examined.
    pub pages_scanned: usize,
    /// Unowned clean pages durably released.
    pub pages_reclaimed: usize,
    /// Unowned pages deferred because they were pinned or dirty.
    pub pages_deferred: usize,
}

impl<S: PageStore> OwnershipCatalog<S> {
    /// Validates and copy-on-write publishes a new ownership snapshot.
    ///
    /// # Errors
    ///
    /// Returns [`CatalogError`] for invalid ownership or durable publication failure.
    pub fn publish(
        pool: Arc<BufferPool<S>>,
        objects: Vec<OwnedObject>,
    ) -> Result<Self, CatalogError> {
        validate_objects(&objects)?;
        let payload = encode(&objects)?;
        let catalog_pages = publish_chain(&pool, &payload)?;
        let root = catalog_pages[0];
        Ok(Self {
            pool,
            root,
            catalog_pages,
            objects,
            sweep_cursor: AtomicU64::new(2),
        })
    }

    /// Opens and validates a catalog snapshot at the superblock-selected root.
    ///
    /// # Errors
    ///
    /// Returns [`CatalogError`] for wrong page type, malformed ownership, or I/O failure.
    pub fn open(pool: Arc<BufferPool<S>>, root: PageId) -> Result<Self, CatalogError> {
        let (payload, catalog_pages) = read_snapshot(&pool, root)?;
        let objects = decode(&payload)?;
        let catalog_page_set: HashSet<_> = catalog_pages.iter().copied().collect();
        if let Some(page) = objects
            .iter()
            .flat_map(|object| object.pages.iter())
            .find(|page| catalog_page_set.contains(page))
        {
            return Err(CatalogError::DuplicateOwnership(*page));
        }
        Ok(Self {
            pool,
            root,
            catalog_pages,
            objects,
            sweep_cursor: AtomicU64::new(2),
        })
    }

    /// Returns the superblock-published catalog root.
    pub const fn root_page(&self) -> PageId {
        self.root
    }

    /// Returns the validated object descriptors.
    pub fn objects(&self) -> &[OwnedObject] {
        &self.objects
    }

    /// Returns all protected catalog and object pages in sorted order.
    pub fn protected_pages(&self) -> Vec<PageId> {
        let mut pages = self.catalog_pages.clone();
        for object in &self.objects {
            pages.extend(object.pages.iter().copied());
        }
        pages.sort_unstable();
        pages.dedup();
        pages
    }

    /// Re-publishes this catalog after replacing its object set.
    ///
    /// # Errors
    ///
    /// Returns [`CatalogError`] for invalid ownership or durable publication failure.
    pub fn replace(&self, objects: Vec<OwnedObject>) -> Result<Self, CatalogError> {
        Self::publish(Arc::clone(&self.pool), objects)
    }

    /// Reclaims a bounded number of pages absent from every published owner graph.
    ///
    /// Callers must establish a clean checkpoint and safe reclamation horizon
    /// before invoking this physical sweep. Catalog/free-space roots, pages
    /// already free, and all object mark sets are protected automatically.
    ///
    /// # Errors
    ///
    /// Returns [`CatalogError`] when the catalog root changed, allocator metadata
    /// is corrupt, or durable release fails. Pinned/dirty pages are deferred.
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

fn reclaim_pages<S: PageStore>(
    pool: &Arc<BufferPool<S>>,
    root: PageId,
    protected_pages: Vec<PageId>,
    sweep_cursor: &AtomicU64,
    max_pages: usize,
) -> Result<ReclamationReport, CatalogError> {
    if max_pages == 0 {
        return Err(CatalogError::ZeroReclamationBudget);
    }
    let allocation = pool.allocation_snapshot()?;
    if allocation.catalog_root != root {
        return Err(CatalogError::CatalogRootChanged {
            expected: root,
            actual: allocation.catalog_root,
        });
    }
    let allocatable = allocation.page_count.saturating_sub(2);
    let count = max_pages.min(usize::try_from(allocatable).unwrap_or(usize::MAX));
    if count == 0 {
        return Ok(ReclamationReport::default());
    }
    let mut protected: HashSet<_> = protected_pages.into_iter().collect();
    protected.insert(PageId(0));
    protected.insert(PageId(1));
    if allocation.free_space_root.0 != 0 {
        protected.insert(allocation.free_space_root);
    }
    protected.extend(allocation.free_pages);
    let start = sweep_cursor.fetch_add(count as u64, Ordering::AcqRel);
    let mut report = ReclamationReport {
        pages_scanned: count,
        ..ReclamationReport::default()
    };
    for offset in 0..count as u64 {
        let page_id = PageId(2 + (start.saturating_sub(2) + offset) % allocatable);
        if protected.contains(&page_id) {
            continue;
        }
        match pool.release(page_id) {
            Ok(()) => report.pages_reclaimed += 1,
            Err(BufferError::PagePinned(_) | BufferError::DirtyPageRelease(_)) => {
                report.pages_deferred += 1;
            }
            Err(error) => return Err(error.into()),
        }
    }
    Ok(report)
}

fn publish_chain<S: PageStore>(
    pool: &Arc<BufferPool<S>>,
    snapshot: &[u8],
) -> Result<Vec<PageId>, CatalogError> {
    if snapshot.is_empty() {
        return Err(CatalogError::InvalidLength);
    }
    let chunk_capacity = pool
        .page_size()?
        .checked_sub(PAGE_HEADER_SIZE + CHAIN_HEADER_SIZE)
        .ok_or(CatalogError::CatalogTooLarge)?;
    if chunk_capacity == 0 {
        return Err(CatalogError::CatalogTooLarge);
    }
    let page_count = snapshot
        .len()
        .checked_add(chunk_capacity - 1)
        .ok_or(CatalogError::CatalogTooLarge)?
        / chunk_capacity;
    let mut page_ids = Vec::with_capacity(page_count);
    for _ in 0..page_count {
        let guard = pool.allocate(PageType::Catalog)?;
        page_ids.push(guard.page_id());
    }
    for (index, chunk) in snapshot.chunks(chunk_capacity).enumerate() {
        let mut payload = vec![0_u8; CHAIN_HEADER_SIZE + chunk.len()];
        put_u32(&mut payload, 0, CHAIN_MAGIC);
        put_u16(&mut payload, 4, CHAIN_VERSION);
        let mut flags = 0;
        if index == 0 {
            flags |= CHAIN_FIRST;
            put_u64(
                &mut payload,
                16,
                u64::try_from(snapshot.len()).map_err(|_| CatalogError::CatalogTooLarge)?,
            );
        }
        if index + 1 == page_count {
            flags |= CHAIN_LAST;
        } else {
            put_u64(&mut payload, 8, page_ids[index + 1].0);
        }
        put_u16(&mut payload, 6, flags);
        put_u32(
            &mut payload,
            24,
            u32::try_from(chunk.len()).map_err(|_| CatalogError::CatalogTooLarge)?,
        );
        payload[CHAIN_HEADER_SIZE..].copy_from_slice(chunk);
        let guard = pool.pin(page_ids[index])?;
        guard.write()?.replace_payload(&payload)?;
    }
    pool.flush_pages(&page_ids)?;
    pool.publish_catalog_root(page_ids[0])?;
    Ok(page_ids)
}

fn read_snapshot<S: PageStore>(
    pool: &Arc<BufferPool<S>>,
    root: PageId,
) -> Result<(Vec<u8>, Vec<PageId>), CatalogError> {
    let root_payload = read_catalog_payload(pool, root)?;
    if root_payload.len() >= 4 && get_u32(&root_payload, 0) == MAGIC {
        return Ok((root_payload, vec![root]));
    }
    let chunk_capacity = pool
        .page_size()?
        .checked_sub(PAGE_HEADER_SIZE + CHAIN_HEADER_SIZE)
        .ok_or(CatalogError::InvalidChain)?;
    let first = decode_chain_header(&root_payload)?;
    if first.flags != CHAIN_FIRST && first.flags != CHAIN_FIRST | CHAIN_LAST {
        return Err(CatalogError::InvalidChain);
    }
    let total_length =
        usize::try_from(first.total_length).map_err(|_| CatalogError::CatalogTooLarge)?;
    if total_length == 0 || chunk_capacity == 0 {
        return Err(CatalogError::InvalidChain);
    }
    let expected_pages = total_length
        .checked_add(chunk_capacity - 1)
        .ok_or(CatalogError::CatalogTooLarge)?
        / chunk_capacity;
    let mut bytes = Vec::with_capacity(total_length);
    let mut pages = Vec::with_capacity(expected_pages);
    let mut visited = HashSet::with_capacity(expected_pages);
    let mut page_id = root;
    for index in 0..expected_pages {
        if !visited.insert(page_id) {
            return Err(CatalogError::CatalogCycle(page_id));
        }
        let payload = if index == 0 {
            root_payload.clone()
        } else {
            read_catalog_payload(pool, page_id)?
        };
        let header = decode_chain_header(&payload)?;
        let expected_first = index == 0;
        let expected_last = index + 1 == expected_pages;
        if (header.flags & CHAIN_FIRST != 0) != expected_first
            || (header.flags & CHAIN_LAST != 0) != expected_last
            || (index != 0 && header.total_length != 0)
            || (expected_last && header.next.0 != 0)
            || (!expected_last && header.next.0 < 2)
        {
            return Err(CatalogError::InvalidChain);
        }
        let chunk = payload
            .get(CHAIN_HEADER_SIZE..CHAIN_HEADER_SIZE + header.chunk_length)
            .ok_or(CatalogError::Truncated)?;
        bytes.extend_from_slice(chunk);
        pages.push(page_id);
        page_id = header.next;
    }
    if bytes.len() != total_length {
        return Err(CatalogError::InvalidLength);
    }
    Ok((bytes, pages))
}

fn read_catalog_payload<S: PageStore>(
    pool: &Arc<BufferPool<S>>,
    page_id: PageId,
) -> Result<Vec<u8>, CatalogError> {
    let guard = pool.pin(page_id)?;
    let read = guard.read()?;
    if read.header()?.page_type != PageType::Catalog {
        return Err(CatalogError::WrongPageType(page_id));
    }
    Ok(read.payload()?.to_vec())
}

struct ChainHeader {
    flags: u16,
    next: PageId,
    total_length: u64,
    chunk_length: usize,
}

fn decode_chain_header(payload: &[u8]) -> Result<ChainHeader, CatalogError> {
    if payload.len() < CHAIN_HEADER_SIZE
        || get_u32(payload, 0) != CHAIN_MAGIC
        || get_u16(payload, 4) != CHAIN_VERSION
        || get_u16(payload, 6) & !(CHAIN_FIRST | CHAIN_LAST) != 0
        || payload[28..CHAIN_HEADER_SIZE].iter().any(|byte| *byte != 0)
    {
        return Err(CatalogError::InvalidChain);
    }
    let chunk_length =
        usize::try_from(get_u32(payload, 24)).map_err(|_| CatalogError::CatalogTooLarge)?;
    if payload.len() != CHAIN_HEADER_SIZE + chunk_length {
        return Err(CatalogError::InvalidLength);
    }
    Ok(ChainHeader {
        flags: get_u16(payload, 6),
        next: PageId(get_u64(payload, 8)),
        total_length: get_u64(payload, 16),
        chunk_length,
    })
}

fn validate_objects(objects: &[OwnedObject]) -> Result<(), CatalogError> {
    let mut prior_object = None;
    let mut globally_owned = HashSet::new();
    for object in objects {
        if prior_object.is_some_and(|prior| prior >= object.object_id) {
            return Err(CatalogError::UnorderedObjects);
        }
        prior_object = Some(object.object_id);
        if object.root.0 < 2 || object.pages.binary_search(&object.root).is_err() {
            return Err(CatalogError::RootNotOwned(object.object_id));
        }
        let mut prior_page = None;
        for page in &object.pages {
            if page.0 < 2 || prior_page.is_some_and(|prior| prior >= *page) {
                return Err(CatalogError::UnorderedPages(object.object_id));
            }
            if !globally_owned.insert(*page) {
                return Err(CatalogError::DuplicateOwnership(*page));
            }
            prior_page = Some(*page);
        }
    }
    Ok(())
}

fn encode(objects: &[OwnedObject]) -> Result<Vec<u8>, CatalogError> {
    let mut output = vec![0_u8; HEADER_SIZE];
    put_u32(&mut output, 0, MAGIC);
    put_u16(&mut output, 4, VERSION);
    put_u32(
        &mut output,
        8,
        u32::try_from(objects.len()).map_err(|_| CatalogError::CatalogTooLarge)?,
    );
    for object in objects {
        let start = output.len();
        output.resize(start + OBJECT_HEADER_SIZE, 0);
        put_u64(&mut output, start, object.object_id.get());
        put_u16(&mut output, start + 8, object.kind as u16);
        put_u64(&mut output, start + 16, object.root.0);
        put_u32(
            &mut output,
            start + 24,
            u32::try_from(object.pages.len()).map_err(|_| CatalogError::CatalogTooLarge)?,
        );
        for page in &object.pages {
            output.extend_from_slice(&page.0.to_le_bytes());
        }
    }
    Ok(output)
}

fn decode(payload: &[u8]) -> Result<Vec<OwnedObject>, CatalogError> {
    if payload.len() < HEADER_SIZE
        || get_u32(payload, 0) != MAGIC
        || get_u16(payload, 4) != VERSION
        || payload[6..8].iter().any(|byte| *byte != 0)
        || payload[12..HEADER_SIZE].iter().any(|byte| *byte != 0)
    {
        return Err(CatalogError::InvalidHeader);
    }
    let count = usize::try_from(get_u32(payload, 8)).map_err(|_| CatalogError::CatalogTooLarge)?;
    let mut cursor = HEADER_SIZE;
    let mut objects = Vec::with_capacity(count);
    for _ in 0..count {
        let header = payload
            .get(cursor..cursor + OBJECT_HEADER_SIZE)
            .ok_or(CatalogError::Truncated)?;
        if header[10..16].iter().any(|byte| *byte != 0)
            || header[28..32].iter().any(|byte| *byte != 0)
        {
            return Err(CatalogError::InvalidReservedBytes);
        }
        let object_id = ObjectId::new(get_u64(header, 0)).ok_or(CatalogError::ReservedObjectId)?;
        let kind = ObjectKind::try_from(get_u16(header, 8))?;
        let root = PageId(get_u64(header, 16));
        let page_count =
            usize::try_from(get_u32(header, 24)).map_err(|_| CatalogError::CatalogTooLarge)?;
        cursor += OBJECT_HEADER_SIZE;
        let end = cursor
            .checked_add(
                page_count
                    .checked_mul(8)
                    .ok_or(CatalogError::CatalogTooLarge)?,
            )
            .ok_or(CatalogError::CatalogTooLarge)?;
        let bytes = payload.get(cursor..end).ok_or(CatalogError::Truncated)?;
        let pages = bytes
            .chunks_exact(8)
            .map(|chunk| PageId(get_u64(chunk, 0)))
            .collect();
        objects.push(OwnedObject {
            object_id,
            kind,
            root,
            pages,
        });
        cursor = end;
    }
    if cursor != payload.len() {
        return Err(CatalogError::InvalidLength);
    }
    validate_objects(&objects)?;
    Ok(objects)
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
fn get_u16(bytes: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes(
        bytes[offset..offset + 2]
            .try_into()
            .expect("checked catalog bounds"),
    )
}
fn get_u32(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(
        bytes[offset..offset + 4]
            .try_into()
            .expect("checked catalog bounds"),
    )
}
fn get_u64(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(
        bytes[offset..offset + 8]
            .try_into()
            .expect("checked catalog bounds"),
    )
}

/// Ownership catalog encoding, validation, or storage failure.
#[derive(Debug)]
pub enum CatalogError {
    /// Buffer or storage failure.
    Buffer(BufferError),
    /// Physical page validation failure.
    Page(PageError),
    /// Catalog root has the wrong physical type.
    WrongPageType(PageId),
    /// Catalog header is malformed.
    InvalidHeader,
    /// Catalog bytes are truncated.
    Truncated,
    /// Multi-page catalog envelope or chain topology is invalid.
    InvalidChain,
    /// Multi-page catalog chain contains a cycle.
    CatalogCycle(PageId),
    /// Trailing or declared lengths disagree.
    InvalidLength,
    /// Reserved bytes are nonzero.
    InvalidReservedBytes,
    /// Object ID zero is reserved.
    ReservedObjectId,
    /// Column ID zero is reserved.
    ReservedColumnId,
    /// Object kind is unknown.
    InvalidObjectKind(u16),
    /// Logical scalar type tag is unknown.
    InvalidLogicalType(u16),
    /// A relational catalog name violates the persistent name contract.
    InvalidName,
    /// Two live descriptors collide under unquoted-name lookup.
    DuplicateName(String),
    /// A column identity appears more than once.
    DuplicateColumnId(ColumnId),
    /// A logical descriptor has no matching physical ownership descriptor.
    MissingOwnership(ObjectId),
    /// Logical root or kind disagrees with physical ownership.
    OwnershipMismatch(ObjectId),
    /// An index refers to a table absent from this snapshot.
    DanglingTable(ObjectId),
    /// A relational descriptor invariant is invalid.
    InvalidDescriptor(&'static str),
    /// Object descriptors are not strictly ordered.
    UnorderedObjects,
    /// Object page IDs are not strictly ordered.
    UnorderedPages(ObjectId),
    /// Stable object root is absent from its ownership set.
    RootNotOwned(ObjectId),
    /// One page is assigned to more than one object.
    DuplicateOwnership(PageId),
    /// Snapshot exceeds persistent or page payload bounds.
    CatalogTooLarge,
    /// Incremental global reclamation requires a nonzero budget.
    ZeroReclamationBudget,
    /// A newer catalog became authoritative during use of this snapshot.
    CatalogRootChanged {
        /// Root represented by this catalog instance.
        expected: PageId,
        /// Current superblock-selected root.
        actual: PageId,
    },
}

impl fmt::Display for CatalogError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Buffer(source) => source.fmt(formatter),
            Self::Page(source) => source.fmt(formatter),
            Self::WrongPageType(page) => write!(formatter, "page {} is not a catalog", page.0),
            Self::InvalidHeader => write!(formatter, "invalid ownership catalog header"),
            Self::Truncated => write!(formatter, "ownership catalog is truncated"),
            Self::InvalidChain => write!(formatter, "invalid catalog page chain"),
            Self::CatalogCycle(page) => {
                write!(formatter, "catalog page chain cycles at page {}", page.0)
            }
            Self::InvalidLength => write!(formatter, "invalid ownership catalog length"),
            Self::InvalidReservedBytes => {
                write!(formatter, "nonzero ownership catalog reserved bytes")
            }
            Self::ReservedObjectId => write!(formatter, "catalog object ID zero is reserved"),
            Self::ReservedColumnId => write!(formatter, "catalog column ID zero is reserved"),
            Self::InvalidObjectKind(kind) => {
                write!(formatter, "invalid catalog object kind {kind}")
            }
            Self::InvalidLogicalType(kind) => write!(formatter, "invalid logical type {kind}"),
            Self::InvalidName => write!(formatter, "invalid catalog name"),
            Self::DuplicateName(name) => write!(formatter, "duplicate catalog name '{name}'"),
            Self::DuplicateColumnId(column) => {
                write!(formatter, "duplicate column ID {}", column.get())
            }
            Self::MissingOwnership(object) => {
                write!(
                    formatter,
                    "object {} has no ownership descriptor",
                    object.get()
                )
            }
            Self::OwnershipMismatch(object) => {
                write!(
                    formatter,
                    "object {} ownership does not match metadata",
                    object.get()
                )
            }
            Self::DanglingTable(object) => {
                write!(formatter, "table {} does not exist", object.get())
            }
            Self::InvalidDescriptor(reason) => {
                write!(formatter, "invalid catalog descriptor: {reason}")
            }
            Self::UnorderedObjects => write!(formatter, "catalog objects are not strictly ordered"),
            Self::UnorderedPages(object) => write!(
                formatter,
                "pages for object {} are not strictly ordered",
                object.get()
            ),
            Self::RootNotOwned(object) => {
                write!(formatter, "root for object {} is not owned", object.get())
            }
            Self::DuplicateOwnership(page) => {
                write!(formatter, "page {} has duplicate ownership", page.0)
            }
            Self::CatalogTooLarge => write!(formatter, "ownership catalog is too large"),
            Self::ZeroReclamationBudget => write!(formatter, "reclamation budget must be nonzero"),
            Self::CatalogRootChanged { expected, actual } => write!(
                formatter,
                "catalog root changed from {} to {}",
                expected.0, actual.0
            ),
        }
    }
}

impl Error for CatalogError {}
impl From<BufferError> for CatalogError {
    fn from(value: BufferError) -> Self {
        Self::Buffer(value)
    }
}
impl From<PageError> for CatalogError {
    fn from(value: PageError) -> Self {
        Self::Page(value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use coheryn_storage::{CreateOptions, DatabaseFile};

    #[test]
    fn ownership_snapshot_publishes_reopens_and_rotates() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("catalog.coh");
        let mut database = DatabaseFile::create(&path, CreateOptions::default()).unwrap();
        let table_root = database.allocate_page(PageType::BTreeInternal).unwrap();
        let heap = database.allocate_page(PageType::Heap).unwrap();
        let index_root = database.allocate_page(PageType::BTreeInternal).unwrap();
        let pool = Arc::new(BufferPool::new(database, 8).unwrap());
        let table_id = ObjectId::new(1).unwrap();
        let index_id = ObjectId::new(2).unwrap();
        let catalog = OwnershipCatalog::publish(
            Arc::clone(&pool),
            vec![
                OwnedObject {
                    object_id: table_id,
                    kind: ObjectKind::Table,
                    root: table_root,
                    pages: vec![table_root, heap],
                },
                OwnedObject {
                    object_id: index_id,
                    kind: ObjectKind::Index,
                    root: index_root,
                    pages: vec![index_root],
                },
            ],
        )
        .unwrap();
        let first_root = catalog.root_page();
        let replacement = catalog.replace(catalog.objects().to_vec()).unwrap();
        assert_ne!(replacement.root_page(), first_root);
        assert!(matches!(
            catalog.reclaim_unowned(1),
            Err(CatalogError::CatalogRootChanged { .. })
        ));
        drop(catalog);
        drop(replacement);
        drop(pool);

        let database = DatabaseFile::open(path).unwrap();
        let selected_root = database.metadata().catalog_root;
        let pool = Arc::new(BufferPool::new(database, 8).unwrap());
        let reopened = OwnershipCatalog::open(pool, selected_root).unwrap();
        assert_eq!(reopened.objects().len(), 2);
        assert_eq!(
            reopened.protected_pages(),
            vec![table_root, heap, index_root, selected_root]
        );
    }

    #[test]
    fn ownership_snapshot_scales_across_catalog_pages() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("large-catalog.coh");
        let database = DatabaseFile::create(&path, CreateOptions::default()).unwrap();
        let pool = Arc::new(BufferPool::new(database, 2).unwrap());
        let pages: Vec<_> = (10_000..13_000).map(PageId).collect();
        let catalog = OwnershipCatalog::publish(
            Arc::clone(&pool),
            vec![OwnedObject {
                object_id: ObjectId::new(1).unwrap(),
                kind: ObjectKind::Table,
                root: pages[0],
                pages: pages.clone(),
            }],
        )
        .unwrap();
        assert!(catalog.catalog_pages.len() >= 3);
        let root = catalog.root_page();
        drop(catalog);
        drop(pool);

        let database = DatabaseFile::open(path).unwrap();
        assert_eq!(database.metadata().catalog_root, root);
        let pool = Arc::new(BufferPool::new(database, 2).unwrap());
        let reopened = OwnershipCatalog::open(pool, root).unwrap();
        assert_eq!(reopened.objects()[0].pages, pages);
        assert!(reopened.catalog_pages.len() >= 3);
    }

    #[test]
    fn rejects_a_catalog_page_cycle_before_decoding_metadata() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("catalog-cycle.coh");
        let database = DatabaseFile::create(path, CreateOptions::default()).unwrap();
        let pool = Arc::new(BufferPool::new(database, 3).unwrap());
        let pages: Vec<_> = (20_000..23_000).map(PageId).collect();
        let catalog = OwnershipCatalog::publish(
            Arc::clone(&pool),
            vec![OwnedObject {
                object_id: ObjectId::new(1).unwrap(),
                kind: ObjectKind::Table,
                root: pages[0],
                pages,
            }],
        )
        .unwrap();
        assert!(catalog.catalog_pages.len() > 1);
        let root = catalog.root_page();
        let guard = pool.pin(root).unwrap();
        let mut payload = guard.read().unwrap().payload().unwrap().to_vec();
        put_u64(&mut payload, 8, root.0);
        guard.write().unwrap().replace_payload(&payload).unwrap();
        drop(guard);
        pool.flush_page(root).unwrap();
        assert!(matches!(
            OwnershipCatalog::open(pool, root),
            Err(CatalogError::CatalogCycle(page)) if page == root
        ));
    }

    #[test]
    fn opens_legacy_single_page_snapshot() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("legacy-catalog.coh");
        let database = DatabaseFile::create(path, CreateOptions::default()).unwrap();
        let pool = Arc::new(BufferPool::new(database, 4).unwrap());
        let object = OwnedObject {
            object_id: ObjectId::new(7).unwrap(),
            kind: ObjectKind::System,
            root: PageId(40),
            pages: vec![PageId(40)],
        };
        let root = pool
            .publish_catalog(&encode(&[object.clone()]).unwrap())
            .unwrap();
        let reopened = OwnershipCatalog::open(pool, root).unwrap();
        assert_eq!(reopened.objects(), &[object]);
        assert_eq!(reopened.catalog_pages, vec![root]);
    }

    #[test]
    fn rejects_duplicate_page_ownership() {
        let object = |id| OwnedObject {
            object_id: ObjectId::new(id).unwrap(),
            kind: ObjectKind::Index,
            root: PageId(9),
            pages: vec![PageId(9)],
        };
        assert!(matches!(
            validate_objects(&[object(1), object(2)]),
            Err(CatalogError::DuplicateOwnership(PageId(9)))
        ));
    }

    #[test]
    fn bounded_sweep_reclaims_only_unowned_pages() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("sweep.coh");
        let mut database = DatabaseFile::create(path, CreateOptions::default()).unwrap();
        let owned = database.allocate_page(PageType::BTreeInternal).unwrap();
        let unreachable = database.allocate_page(PageType::BTreeLeaf).unwrap();
        let pool = Arc::new(BufferPool::new(database, 8).unwrap());
        let catalog = OwnershipCatalog::publish(
            Arc::clone(&pool),
            vec![OwnedObject {
                object_id: ObjectId::new(1).unwrap(),
                kind: ObjectKind::Index,
                root: owned,
                pages: vec![owned],
            }],
        )
        .unwrap();
        let report = catalog.reclaim_unowned(32).unwrap();
        assert_eq!(report.pages_reclaimed, 1);
        let reused = pool.allocate(PageType::Heap).unwrap();
        assert_eq!(reused.page_id(), unreachable);
        assert_ne!(reused.page_id(), owned);
    }

    #[test]
    fn sweep_defers_pinned_and_dirty_unowned_pages() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("deferred.coh");
        let mut database = DatabaseFile::create(path, CreateOptions::default()).unwrap();
        let owned = database.allocate_page(PageType::BTreeInternal).unwrap();
        let pool = Arc::new(BufferPool::new(database, 8).unwrap());
        let unowned = pool.allocate(PageType::BTreeLeaf).unwrap();
        let unowned_id = unowned.page_id();
        unowned.write().unwrap().replace_payload(b"dirty").unwrap();
        let catalog = OwnershipCatalog::publish(
            Arc::clone(&pool),
            vec![OwnedObject {
                object_id: ObjectId::new(1).unwrap(),
                kind: ObjectKind::Index,
                root: owned,
                pages: vec![owned],
            }],
        )
        .unwrap();
        assert_eq!(catalog.reclaim_unowned(32).unwrap().pages_deferred, 1);
        drop(unowned);
        assert_eq!(catalog.reclaim_unowned(32).unwrap().pages_deferred, 1);
        pool.flush_page(unowned_id).unwrap();
        assert_eq!(catalog.reclaim_unowned(32).unwrap().pages_reclaimed, 1);
    }
}
