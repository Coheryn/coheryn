use crate::{
    decode_row, encode_row, HeapError, HeapPage, RowError, RowMetadata, RowRecord, SlotId,
    StoredValue,
};
use coheryn_buffer::{BufferError, BufferPool};
use coheryn_page::{PageId, PageType, PAGE_HEADER_SIZE};
use coheryn_storage::PageStore;
use coheryn_types::RowId;
use std::collections::HashMap;
use std::error::Error;
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, RwLock, RwLockReadGuard, RwLockWriteGuard};

/// Physical location currently resolving a stable logical row ID.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RowLocation {
    /// Heap physical page.
    pub page_id: PageId,
    /// Slot-directory entry within that page.
    pub slot_id: SlotId,
}

/// Typed heap operations backed by the concurrent page buffer.
///
/// The row directory and page list are currently reconstructed from catalog-
/// supplied heap page IDs. A durable B+Tree row directory will replace the
/// in-memory map without changing [`RowId`] semantics.
pub struct HeapFile<S: PageStore> {
    pool: Arc<BufferPool<S>>,
    pages: RwLock<Vec<PageId>>,
    directory: RwLock<HashMap<RowId, RowLocation>>,
    free_space: Mutex<HashMap<PageId, usize>>,
    next_row_id: AtomicU64,
    writer: Mutex<()>,
}

impl<S: PageStore> HeapFile<S> {
    /// Opens a logical heap from its catalog-owned page list and rebuilds row
    /// locations after validating every supplied page.
    ///
    /// # Errors
    ///
    /// Returns [`HeapFileError`] for duplicate page/row IDs, wrong physical
    /// page kinds, corrupt heap payloads, or buffer/storage failures.
    pub fn open(pool: Arc<BufferPool<S>>, pages: Vec<PageId>) -> Result<Self, HeapFileError> {
        let mut directory = HashMap::new();
        let mut free_space = HashMap::new();
        let mut unique_pages = std::collections::HashSet::new();
        let mut greatest_row_id = 0_u64;
        for page_id in &pages {
            if !unique_pages.insert(*page_id) {
                return Err(HeapFileError::DuplicatePage(*page_id));
            }
            let guard = pool.pin(*page_id)?;
            let read = guard.read()?;
            if read.header()?.page_type != PageType::Heap {
                return Err(HeapFileError::WrongPageType(*page_id));
            }
            let heap = HeapPage::from_bytes(read.payload()?.to_vec())?;
            free_space.insert(*page_id, heap.total_free_space());
            for slot_id in heap.live_slots() {
                let row_id = heap.row_id(slot_id)?;
                greatest_row_id = greatest_row_id.max(row_id.get());
                if directory
                    .insert(
                        row_id,
                        RowLocation {
                            page_id: *page_id,
                            slot_id,
                        },
                    )
                    .is_some()
                {
                    return Err(HeapFileError::DuplicateRow(row_id));
                }
            }
        }
        let next_row_id = greatest_row_id
            .checked_add(1)
            .ok_or(HeapFileError::RowIdExhausted)?
            .max(1);
        Ok(Self {
            pool,
            pages: RwLock::new(pages),
            directory: RwLock::new(directory),
            free_space: Mutex::new(free_space),
            next_row_id: AtomicU64::new(next_row_id),
            writer: Mutex::new(()),
        })
    }

    /// Inserts a typed row and returns its stable logical identity.
    ///
    /// # Errors
    ///
    /// Returns [`HeapFileError`] when encoding, allocation, latching, or heap
    /// insertion fails. Rows larger than one heap page require an overflow
    /// reference in their physical values.
    pub fn insert(
        &self,
        metadata: RowMetadata,
        values: &[StoredValue],
    ) -> Result<RowId, HeapFileError> {
        let _writer = self.lock_writer()?;
        let tuple = encode_row(metadata, values)?;
        let raw_row_id = self
            .next_row_id
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |current| {
                current.checked_add(1)
            })
            .map_err(|_| HeapFileError::RowIdExhausted)?;
        let row_id = RowId::new(raw_row_id).ok_or(HeapFileError::RowIdExhausted)?;

        let candidates = self.page_candidates()?;
        for page_id in candidates {
            match self.insert_into_page(page_id, row_id, &tuple) {
                Ok(location) => {
                    self.write_directory()?.insert(row_id, location);
                    return Ok(row_id);
                }
                Err(HeapFileError::Heap(HeapError::NoSpace)) => {}
                Err(error) => return Err(error),
            }
        }

        let guard = self.pool.allocate(PageType::Heap)?;
        let page_id = guard.page_id();
        let payload_capacity = self
            .pool
            .page_size()?
            .checked_sub(PAGE_HEADER_SIZE)
            .ok_or(HeapFileError::InvalidPageSize)?;
        let mut heap = HeapPage::new(payload_capacity)?;
        let slot_id = heap.insert(row_id, &tuple)?;
        let free = heap.total_free_space();
        guard.write()?.replace_payload(heap.as_bytes())?;
        self.write_pages()?.push(page_id);
        self.lock_free_space()?.insert(page_id, free);
        let location = RowLocation { page_id, slot_id };
        self.write_directory()?.insert(row_id, location);
        Ok(row_id)
    }

    /// Reads and decodes a row by stable logical identity.
    ///
    /// # Errors
    ///
    /// Returns [`HeapFileError`] when the row is absent, its location is stale,
    /// or persistent page/tuple bytes are malformed.
    pub fn get(&self, row_id: RowId) -> Result<RowRecord, HeapFileError> {
        let location = *self
            .read_directory()?
            .get(&row_id)
            .ok_or(HeapFileError::RowNotFound(row_id))?;
        let guard = self.pool.pin(location.page_id)?;
        let read = guard.read()?;
        let heap = HeapPage::from_bytes(read.payload()?.to_vec())?;
        if heap.row_id(location.slot_id)? != row_id {
            return Err(HeapFileError::StaleDirectory(row_id));
        }
        Ok(decode_row(heap.tuple(location.slot_id)?)?)
    }

    /// Replaces a row in place while retaining its logical ID and slot.
    ///
    /// # Errors
    ///
    /// Returns [`HeapFileError`] when the row is absent, encoding fails, or the
    /// current page lacks space. Cross-page movement begins with WAL support.
    pub fn update(
        &self,
        row_id: RowId,
        metadata: RowMetadata,
        values: &[StoredValue],
    ) -> Result<(), HeapFileError> {
        let _writer = self.lock_writer()?;
        let tuple = encode_row(metadata, values)?;
        let location = *self
            .read_directory()?
            .get(&row_id)
            .ok_or(HeapFileError::RowNotFound(row_id))?;
        let guard = self.pool.pin(location.page_id)?;
        let read = guard.read()?;
        let mut heap = HeapPage::from_bytes(read.payload()?.to_vec())?;
        drop(read);
        if heap.row_id(location.slot_id)? != row_id {
            return Err(HeapFileError::StaleDirectory(row_id));
        }
        heap.update(location.slot_id, &tuple)?;
        let free = heap.total_free_space();
        guard.write()?.replace_payload(heap.as_bytes())?;
        self.lock_free_space()?.insert(location.page_id, free);
        Ok(())
    }

    /// Deletes a row and makes its slot reusable.
    ///
    /// # Errors
    ///
    /// Returns [`HeapFileError`] when the row is absent or storage is corrupt.
    pub fn delete(&self, row_id: RowId) -> Result<(), HeapFileError> {
        let _writer = self.lock_writer()?;
        let location = *self
            .read_directory()?
            .get(&row_id)
            .ok_or(HeapFileError::RowNotFound(row_id))?;
        let guard = self.pool.pin(location.page_id)?;
        let read = guard.read()?;
        let mut heap = HeapPage::from_bytes(read.payload()?.to_vec())?;
        drop(read);
        if heap.row_id(location.slot_id)? != row_id {
            return Err(HeapFileError::StaleDirectory(row_id));
        }
        heap.delete(location.slot_id)?;
        let free = heap.total_free_space();
        guard.write()?.replace_payload(heap.as_bytes())?;
        self.write_directory()?.remove(&row_id);
        self.lock_free_space()?.insert(location.page_id, free);
        Ok(())
    }

    /// Returns the catalog page list needed to reopen this logical heap.
    ///
    /// # Errors
    ///
    /// Returns [`HeapFileError`] if page-list synchronization is poisoned.
    pub fn pages(&self) -> Result<Vec<PageId>, HeapFileError> {
        Ok(self.read_pages()?.clone())
    }

    /// Flushes all dirty heap pages through the backing store.
    ///
    /// # Errors
    ///
    /// Returns [`HeapFileError`] when a page write or durable sync fails.
    pub fn flush(&self) -> Result<(), HeapFileError> {
        self.pool.flush_all()?;
        Ok(())
    }

    fn insert_into_page(
        &self,
        page_id: PageId,
        row_id: RowId,
        tuple: &[u8],
    ) -> Result<RowLocation, HeapFileError> {
        let guard = self.pool.pin(page_id)?;
        let read = guard.read()?;
        let mut heap = HeapPage::from_bytes(read.payload()?.to_vec())?;
        drop(read);
        let slot_id = heap.insert(row_id, tuple)?;
        let free = heap.total_free_space();
        guard.write()?.replace_payload(heap.as_bytes())?;
        self.lock_free_space()?.insert(page_id, free);
        Ok(RowLocation { page_id, slot_id })
    }

    fn page_candidates(&self) -> Result<Vec<PageId>, HeapFileError> {
        let mut candidates: Vec<_> = self
            .lock_free_space()?
            .iter()
            .map(|(page_id, free)| (*page_id, *free))
            .collect();
        candidates.sort_unstable_by_key(|(_, free)| std::cmp::Reverse(*free));
        Ok(candidates.into_iter().map(|(page_id, _)| page_id).collect())
    }

    fn lock_writer(&self) -> Result<MutexGuard<'_, ()>, HeapFileError> {
        self.writer
            .lock()
            .map_err(|_| HeapFileError::Poisoned("heap writer"))
    }
    fn lock_free_space(&self) -> Result<MutexGuard<'_, HashMap<PageId, usize>>, HeapFileError> {
        self.free_space
            .lock()
            .map_err(|_| HeapFileError::Poisoned("heap free-space map"))
    }
    fn read_directory(
        &self,
    ) -> Result<RwLockReadGuard<'_, HashMap<RowId, RowLocation>>, HeapFileError> {
        self.directory
            .read()
            .map_err(|_| HeapFileError::Poisoned("heap row directory"))
    }
    fn write_directory(
        &self,
    ) -> Result<RwLockWriteGuard<'_, HashMap<RowId, RowLocation>>, HeapFileError> {
        self.directory
            .write()
            .map_err(|_| HeapFileError::Poisoned("heap row directory"))
    }
    fn read_pages(&self) -> Result<RwLockReadGuard<'_, Vec<PageId>>, HeapFileError> {
        self.pages
            .read()
            .map_err(|_| HeapFileError::Poisoned("heap page list"))
    }
    fn write_pages(&self) -> Result<RwLockWriteGuard<'_, Vec<PageId>>, HeapFileError> {
        self.pages
            .write()
            .map_err(|_| HeapFileError::Poisoned("heap page list"))
    }
}

/// Integrated logical heap failure.
#[derive(Debug)]
pub enum HeapFileError {
    /// Buffer or backing-store failure.
    Buffer(BufferError),
    /// Physical heap-page failure.
    Heap(HeapError),
    /// Persistent tuple encoding failure.
    Row(RowError),
    /// Physical page encoding failure.
    Page(coheryn_page::PageError),
    /// Catalog page list repeats a page.
    DuplicatePage(PageId),
    /// Catalog page is not a heap page.
    WrongPageType(PageId),
    /// Logical row occurs more than once while rebuilding the directory.
    DuplicateRow(RowId),
    /// Logical row is absent.
    RowNotFound(RowId),
    /// Directory points at a slot containing another row.
    StaleDirectory(RowId),
    /// Logical row identity space is exhausted.
    RowIdExhausted,
    /// Physical page is smaller than its generic header.
    InvalidPageSize,
    /// A synchronization primitive was poisoned.
    Poisoned(&'static str),
}

impl fmt::Display for HeapFileError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Buffer(source) => source.fmt(formatter),
            Self::Heap(source) => source.fmt(formatter),
            Self::Row(source) => source.fmt(formatter),
            Self::Page(source) => source.fmt(formatter),
            Self::DuplicatePage(page) => write!(formatter, "heap page {} is listed twice", page.0),
            Self::WrongPageType(page) => write!(formatter, "page {} is not a heap page", page.0),
            Self::DuplicateRow(row) => write!(formatter, "row {row} occurs on multiple heap pages"),
            Self::RowNotFound(row) => write!(formatter, "row {row} was not found"),
            Self::StaleDirectory(row) => write!(formatter, "row {row} has a stale heap location"),
            Self::RowIdExhausted => write!(formatter, "logical row ID space exhausted"),
            Self::InvalidPageSize => write!(formatter, "physical page cannot contain a payload"),
            Self::Poisoned(component) => write!(formatter, "{component} is poisoned"),
        }
    }
}

impl Error for HeapFileError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Buffer(source) => Some(source),
            Self::Heap(source) => Some(source),
            Self::Row(source) => Some(source),
            Self::Page(source) => Some(source),
            _ => None,
        }
    }
}

impl From<BufferError> for HeapFileError {
    fn from(value: BufferError) -> Self {
        Self::Buffer(value)
    }
}
impl From<HeapError> for HeapFileError {
    fn from(value: HeapError) -> Self {
        Self::Heap(value)
    }
}
impl From<RowError> for HeapFileError {
    fn from(value: RowError) -> Self {
        Self::Row(value)
    }
}
impl From<coheryn_page::PageError> for HeapFileError {
    fn from(value: coheryn_page::PageError) -> Self {
        Self::Page(value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use coheryn_storage::{CreateOptions, DatabaseFile};

    #[test]
    fn typed_rows_survive_flush_reopen_and_directory_rebuild() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("heap-file.coh");
        let pages;
        let row_id;
        {
            let store = DatabaseFile::create(&path, CreateOptions::default()).unwrap();
            let pool = Arc::new(BufferPool::new(store, 8).unwrap());
            let heap = HeapFile::open(pool, Vec::new()).unwrap();
            row_id = heap
                .insert(
                    RowMetadata {
                        schema_version: 1,
                        ..RowMetadata::default()
                    },
                    &[
                        StoredValue::Text("persistent".into()),
                        StoredValue::UInt64(7),
                    ],
                )
                .unwrap();
            assert_eq!(
                heap.get(row_id).unwrap().values[0],
                StoredValue::Text("persistent".into())
            );
            pages = heap.pages().unwrap();
            heap.flush().unwrap();
        }
        let store = DatabaseFile::open(path).unwrap();
        let pool = Arc::new(BufferPool::new(store, 8).unwrap());
        let heap = HeapFile::open(pool, pages).unwrap();
        assert_eq!(heap.get(row_id).unwrap().values[1], StoredValue::UInt64(7));
        heap.update(
            row_id,
            RowMetadata {
                schema_version: 2,
                ..RowMetadata::default()
            },
            &[StoredValue::Text("updated".into())],
        )
        .unwrap();
        assert_eq!(heap.get(row_id).unwrap().metadata.schema_version, 2);
        heap.delete(row_id).unwrap();
        assert!(matches!(
            heap.get(row_id),
            Err(HeapFileError::RowNotFound(_))
        ));
    }

    #[test]
    fn page_selection_scales_across_multiple_heap_pages() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("multi-page.coh");
        let store = DatabaseFile::create(path, CreateOptions::default()).unwrap();
        let pool = Arc::new(BufferPool::new(store, 4).unwrap());
        let heap = HeapFile::open(pool, Vec::new()).unwrap();
        let mut rows = Vec::new();
        for number in 0..12_u64 {
            let value = vec![u8::try_from(number).unwrap(); 1_500];
            let row_id = heap
                .insert(RowMetadata::default(), &[StoredValue::Blob(value.clone())])
                .unwrap();
            rows.push((row_id, value));
        }
        assert!(heap.pages().unwrap().len() >= 3);
        for (row_id, expected) in rows {
            assert_eq!(
                heap.get(row_id).unwrap().values,
                vec![StoredValue::Blob(expected)]
            );
        }
        heap.flush().unwrap();
    }
}
