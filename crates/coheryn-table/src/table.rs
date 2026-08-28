use coheryn_btree::{BTreeError, RowDirectory};
use coheryn_buffer::{BufferError, BufferPool};
use coheryn_catalog::{ObjectId, ObjectKind, OwnedObject};
use coheryn_heap::{
    decode_row, encode_row, HeapError, HeapPage, RowError, RowLocation, RowMetadata, RowRecord,
    StoredValue,
};
use coheryn_mvcc::{Snapshot, Transaction, TransactionError, TransactionManager};
use coheryn_page::{PageId, PageType, PAGE_HEADER_SIZE};
use coheryn_storage::PageStore;
use coheryn_types::RowId;
use coheryn_wal::{PageDelta, RecordType};
use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::fmt;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, RwLock, RwLockReadGuard, RwLockWriteGuard};

/// Counts produced by one bounded transactional vacuum pass.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct VacuumReport {
    /// Heap pages inspected during this pass.
    pub pages_scanned: usize,
    /// Heap pages whose payload was compacted.
    pub pages_changed: usize,
    /// Physical tuple versions removed.
    pub versions_reclaimed: usize,
    /// Changed pages left completely empty and available for table reuse.
    pub empty_pages: usize,
    /// Obsolete row-directory location versions removed.
    pub directory_entries_reclaimed: usize,
}

/// Transactional heap composed from slotted pages and a durable row directory.
pub struct TransactionalHeap<S: PageStore> {
    pool: Arc<BufferPool<S>>,
    directory: RowDirectory<S>,
    transactions: Arc<TransactionManager>,
    pages: RwLock<Vec<PageId>>,
    free_space: Mutex<HashMap<PageId, usize>>,
    next_row_id: AtomicU64,
    vacuum_cursor: AtomicUsize,
    writer: Mutex<()>,
}

impl<S: PageStore> TransactionalHeap<S> {
    /// Creates an empty transactional heap and its durable row directory.
    ///
    /// # Errors
    ///
    /// Returns [`TransactionalHeapError`] when directory pages cannot be
    /// initialized and synchronized.
    pub fn create(
        pool: Arc<BufferPool<S>>,
        transactions: Arc<TransactionManager>,
    ) -> Result<Self, TransactionalHeapError> {
        let directory = RowDirectory::create(Arc::clone(&pool), Arc::clone(&transactions))?;
        Ok(Self {
            pool,
            directory,
            transactions,
            pages: RwLock::new(Vec::new()),
            free_space: Mutex::new(HashMap::new()),
            next_row_id: AtomicU64::new(1),
            vacuum_cursor: AtomicUsize::new(0),
            writer: Mutex::new(()),
        })
    }

    /// Opens a transactional heap from catalog-owned roots and heap pages.
    ///
    /// Physical tuple versions are scanned to restore the non-reuse row-ID
    /// watermark and free-space hints. Duplicate logical IDs are expected MVCC
    /// versions, while duplicate page ownership is rejected.
    ///
    /// # Errors
    ///
    /// Returns [`TransactionalHeapError`] for invalid page ownership, corrupt
    /// heap/tree pages, or exhausted row identity space.
    pub fn open(
        pool: Arc<BufferPool<S>>,
        transactions: Arc<TransactionManager>,
        directory_root: PageId,
        pages: Vec<PageId>,
    ) -> Result<Self, TransactionalHeapError> {
        let directory =
            RowDirectory::open(Arc::clone(&pool), Arc::clone(&transactions), directory_root)?;
        Self::open_validated(pool, transactions, directory, pages)
    }

    /// Opens a transactional heap using only its stable row-directory root.
    ///
    /// All heap pages referenced by retained physical directory versions are
    /// discovered conservatively, sorted, and validated. Empty unreferenced
    /// heap pages are disposable capacity and need not survive restart.
    ///
    /// # Errors
    ///
    /// Returns [`TransactionalHeapError`] for corrupt directory locations,
    /// heap pages, or exhausted row identity space.
    pub fn open_from_directory(
        pool: Arc<BufferPool<S>>,
        transactions: Arc<TransactionManager>,
        directory_root: PageId,
    ) -> Result<Self, TransactionalHeapError> {
        let directory =
            RowDirectory::open(Arc::clone(&pool), Arc::clone(&transactions), directory_root)?;
        let mut pages: Vec<_> = directory
            .physical_locations()?
            .into_iter()
            .map(|location| location.page_id)
            .collect();
        pages.sort_unstable();
        pages.dedup();
        Self::open_validated(pool, transactions, directory, pages)
    }

    fn open_validated(
        pool: Arc<BufferPool<S>>,
        transactions: Arc<TransactionManager>,
        directory: RowDirectory<S>,
        pages: Vec<PageId>,
    ) -> Result<Self, TransactionalHeapError> {
        let mut unique = HashSet::new();
        let mut free_space = HashMap::new();
        let mut greatest_row_id = 0_u64;
        for page_id in &pages {
            if !unique.insert(*page_id) {
                return Err(TransactionalHeapError::DuplicatePage(*page_id));
            }
            let guard = pool.pin(*page_id)?;
            let read = guard.read()?;
            if read.header()?.page_type != PageType::Heap {
                return Err(TransactionalHeapError::WrongPageType(*page_id));
            }
            let heap = HeapPage::from_bytes(read.payload()?.to_vec())?;
            free_space.insert(*page_id, heap.total_free_space());
            for slot_id in heap.live_slots() {
                greatest_row_id = greatest_row_id.max(heap.row_id(slot_id)?.get());
                decode_row(heap.tuple(slot_id)?)?;
            }
        }
        let next_row_id = greatest_row_id
            .checked_add(1)
            .ok_or(TransactionalHeapError::RowIdExhausted)?
            .max(1);
        Ok(Self {
            pool,
            directory,
            transactions,
            pages: RwLock::new(pages),
            free_space: Mutex::new(free_space),
            next_row_id: AtomicU64::new(next_row_id),
            vacuum_cursor: AtomicUsize::new(0),
            writer: Mutex::new(()),
        })
    }

    /// Returns the stable row-directory root for catalog persistence.
    pub fn directory_root(&self) -> PageId {
        self.directory.root_page()
    }

    /// Returns the catalog-owned heap page list.
    ///
    /// # Errors
    ///
    /// Returns [`TransactionalHeapError`] if page-list synchronization is poisoned.
    pub fn pages(&self) -> Result<Vec<PageId>, TransactionalHeapError> {
        Ok(self.read_pages()?.clone())
    }

    /// Returns every physical page currently reachable from this table.
    ///
    /// The result combines catalog-listed heap pages with the deeply validated
    /// row-directory node/overflow graph and is sorted without duplicates.
    /// Global reclamation uses this as the table's mark set.
    ///
    /// # Errors
    ///
    /// Returns [`TransactionalHeapError`] for corrupt directory pages or
    /// poisoned table page-list synchronization.
    pub fn reachable_pages(&self) -> Result<Vec<PageId>, TransactionalHeapError> {
        let mut pages = self.directory.reachable_pages()?;
        pages.extend(self.read_pages()?.iter().copied());
        pages.sort_unstable();
        pages.dedup();
        Ok(pages)
    }

    /// Builds the durable ownership descriptor for catalog publication.
    ///
    /// # Errors
    ///
    /// Returns [`TransactionalHeapError`] if the table page graph cannot be validated.
    pub fn ownership_descriptor(
        &self,
        object_id: ObjectId,
    ) -> Result<OwnedObject, TransactionalHeapError> {
        Ok(OwnedObject {
            object_id,
            kind: ObjectKind::Table,
            root: self.directory_root(),
            pages: self.reachable_pages()?,
        })
    }

    /// Inserts a new logical row version under the supplied transaction.
    ///
    /// Transaction identity fields supplied in `metadata` are ignored; the
    /// operation installs the active transaction as creator.
    ///
    /// # Errors
    ///
    /// Returns [`TransactionalHeapError`] for encoding, identity, conflict,
    /// page allocation, WAL, or directory failure.
    pub fn insert(
        &self,
        transaction: Transaction,
        metadata: RowMetadata,
        values: &[StoredValue],
    ) -> Result<RowId, TransactionalHeapError> {
        let _writer = self.lock_writer()?;
        let raw_row_id = self
            .next_row_id
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |current| {
                current.checked_add(1)
            })
            .map_err(|_| TransactionalHeapError::RowIdExhausted)?;
        let row_id = RowId::new(raw_row_id).ok_or(TransactionalHeapError::RowIdExhausted)?;
        let tuple = encode_row(created_metadata(metadata, transaction), values)?;
        let location = self.insert_version(transaction, row_id, &tuple, None)?;
        self.directory.insert(transaction, row_id, location)?;
        Ok(row_id)
    }

    /// Reads the tuple version visible to `snapshot`.
    ///
    /// # Errors
    ///
    /// Returns [`TransactionalHeapError`] when the row is absent, directory and
    /// heap identity disagree, the tuple is not visible, or bytes are corrupt.
    pub fn get(
        &self,
        snapshot: Snapshot,
        row_id: RowId,
    ) -> Result<RowRecord, TransactionalHeapError> {
        let location = self.directory.resolve(snapshot, row_id)?;
        let record = self.read_location(row_id, location)?;
        if !self.transactions.is_visible(
            snapshot,
            record.metadata.created_tx,
            record.metadata.deleted_tx,
        )? {
            return Err(TransactionalHeapError::VisibilityMismatch(row_id));
        }
        Ok(record)
    }

    /// Scans all rows visible to `snapshot` in stable logical row-ID order.
    ///
    /// # Errors
    ///
    /// Returns [`TransactionalHeapError`] for directory corruption, stale
    /// locations, tuple corruption, or visibility disagreement.
    pub fn scan(
        &self,
        snapshot: Snapshot,
    ) -> Result<Vec<(RowId, RowRecord)>, TransactionalHeapError> {
        let locations = self.directory.visible_rows(snapshot)?;
        let mut rows = Vec::with_capacity(locations.len());
        for (row_id, location) in locations {
            let record = self.read_location(row_id, location)?;
            if !self.transactions.is_visible(
                snapshot,
                record.metadata.created_tx,
                record.metadata.deleted_tx,
            )? {
                return Err(TransactionalHeapError::VisibilityMismatch(row_id));
            }
            rows.push((row_id, record));
        }
        Ok(rows)
    }

    /// Visits every retained physical tuple version without applying visibility.
    ///
    /// This conservative maintenance boundary includes current, historical,
    /// aborted, and not-yet-vacuumed deleted versions. It is intended for
    /// dependent-object retention proofs such as vector-generation compaction,
    /// where over-retention is safe and omitting a physical reference is not.
    ///
    /// # Errors
    ///
    /// Returns [`TransactionalHeapError`] for poisoned synchronization, wrong
    /// page types, malformed heap pages, or row decoding failures.
    pub fn visit_physical_records(
        &self,
        mut visitor: impl FnMut(&RowRecord),
    ) -> Result<usize, TransactionalHeapError> {
        let _writer = self.lock_writer()?;
        let pages = self.read_pages()?.clone();
        let mut visited = 0_usize;
        for page_id in pages {
            let guard = self.pool.pin(page_id)?;
            let read = guard.read()?;
            if read.header()?.page_type != PageType::Heap {
                return Err(TransactionalHeapError::WrongPageType(page_id));
            }
            let heap = HeapPage::from_bytes(read.payload()?.to_vec())?;
            for slot_id in heap.live_slots() {
                let record = decode_row(heap.tuple(slot_id)?)?;
                visitor(&record);
                visited = visited
                    .checked_add(1)
                    .ok_or(TransactionalHeapError::PhysicalRecordCountOverflow)?;
            }
        }
        Ok(visited)
    }

    /// Scans a bounded page of rows strictly after `after` in logical row-ID order.
    ///
    /// # Errors
    ///
    /// Returns the same failures as [`Self::scan`].
    pub fn scan_after(
        &self,
        snapshot: Snapshot,
        after: Option<RowId>,
        limit: usize,
    ) -> Result<Vec<(RowId, RowRecord)>, TransactionalHeapError> {
        let locations = self.directory.visible_rows_after(snapshot, after, limit)?;
        let mut rows = Vec::with_capacity(locations.len());
        for (row_id, location) in locations {
            let record = self.read_location(row_id, location)?;
            if !self.transactions.is_visible(
                snapshot,
                record.metadata.created_tx,
                record.metadata.deleted_tx,
            )? {
                return Err(TransactionalHeapError::VisibilityMismatch(row_id));
            }
            rows.push((row_id, record));
        }
        Ok(rows)
    }

    /// Appends a new tuple version and retires the snapshot-visible version.
    ///
    /// The new version may share the old page or relocate to another page. Both
    /// heap changes and both directory versions belong to one WAL transaction.
    ///
    /// # Errors
    ///
    /// Returns [`TransactionalHeapError`] for row/page conflicts, missing or
    /// corrupt versions, encoding, WAL, allocation, or directory failure.
    pub fn update(
        &self,
        transaction: Transaction,
        row_id: RowId,
        metadata: RowMetadata,
        values: &[StoredValue],
    ) -> Result<(), TransactionalHeapError> {
        let _writer = self.lock_writer()?;
        self.transactions.acquire_write(transaction, row_id)?;
        let old_location = self.directory.resolve(transaction.snapshot, row_id)?;
        let guard = self.pool.pin(old_location.page_id)?;
        let read = guard.read()?;
        if read.header()?.page_type != PageType::Heap {
            return Err(TransactionalHeapError::WrongPageType(old_location.page_id));
        }
        let old_payload = read.payload()?.to_vec();
        drop(read);
        drop(guard);
        let mut old_heap = HeapPage::from_bytes(old_payload.clone())?;
        if old_heap.row_id(old_location.slot_id)? != row_id {
            return Err(TransactionalHeapError::StaleDirectory(row_id));
        }
        let mut old_record = decode_row(old_heap.tuple(old_location.slot_id)?)?;
        if !self.transactions.is_visible(
            transaction.snapshot,
            old_record.metadata.created_tx,
            old_record.metadata.deleted_tx,
        )? {
            return Err(TransactionalHeapError::VisibilityMismatch(row_id));
        }
        old_record.metadata.deleted_tx = transaction.id.0;
        old_record.metadata.commit_sequence = 0;
        let retired_tuple = encode_row(old_record.metadata, &old_record.values)?;
        old_heap.update(old_location.slot_id, &retired_tuple)?;
        let new_tuple = encode_row(created_metadata(metadata, transaction), values)?;

        let new_location = match old_heap.insert(row_id, &new_tuple) {
            Ok(slot_id) => {
                self.publish_heap_page(
                    transaction,
                    old_location.page_id,
                    RecordType::Update,
                    &old_payload,
                    &old_heap,
                )?;
                RowLocation {
                    page_id: old_location.page_id,
                    slot_id,
                }
            }
            Err(HeapError::NoSpace) => {
                self.publish_heap_page(
                    transaction,
                    old_location.page_id,
                    RecordType::Update,
                    &old_payload,
                    &old_heap,
                )?;
                self.insert_version(transaction, row_id, &new_tuple, Some(old_location.page_id))?
            }
            Err(error) => return Err(error.into()),
        };
        self.directory.relocate(transaction, row_id, new_location)?;
        Ok(())
    }

    /// Logically deletes the snapshot-visible tuple version.
    ///
    /// Physical bytes remain until a safe vacuum horizon passes.
    ///
    /// # Errors
    ///
    /// Returns [`TransactionalHeapError`] for conflicts, missing/corrupt rows,
    /// encoding, WAL, or directory failure.
    pub fn delete(
        &self,
        transaction: Transaction,
        row_id: RowId,
    ) -> Result<(), TransactionalHeapError> {
        let _writer = self.lock_writer()?;
        self.transactions.acquire_write(transaction, row_id)?;
        let location = self.directory.resolve(transaction.snapshot, row_id)?;
        let guard = self.pool.pin(location.page_id)?;
        let read = guard.read()?;
        if read.header()?.page_type != PageType::Heap {
            return Err(TransactionalHeapError::WrongPageType(location.page_id));
        }
        let old_payload = read.payload()?.to_vec();
        drop(read);
        drop(guard);
        let mut heap = HeapPage::from_bytes(old_payload.clone())?;
        if heap.row_id(location.slot_id)? != row_id {
            return Err(TransactionalHeapError::StaleDirectory(row_id));
        }
        let mut record = decode_row(heap.tuple(location.slot_id)?)?;
        if !self.transactions.is_visible(
            transaction.snapshot,
            record.metadata.created_tx,
            record.metadata.deleted_tx,
        )? {
            return Err(TransactionalHeapError::VisibilityMismatch(row_id));
        }
        record.metadata.deleted_tx = transaction.id.0;
        record.metadata.commit_sequence = 0;
        let retired = encode_row(record.metadata, &record.values)?;
        heap.update(location.slot_id, &retired)?;
        self.publish_heap_page(
            transaction,
            location.page_id,
            RecordType::Delete,
            &old_payload,
            &heap,
        )?;
        self.directory.remove(transaction, row_id)?;
        Ok(())
    }

    /// Reclaims obsolete tuple and directory versions from a bounded page set.
    ///
    /// `max_pages` must be nonzero. Repeated calls advance a circular cursor so
    /// normal maintenance does not require a full-database rewrite.
    ///
    /// # Errors
    ///
    /// Returns [`TransactionalHeapError`] for invalid bounds, transaction state,
    /// malformed tuples/pages, WAL failure, or directory compaction failure.
    pub fn vacuum(
        &self,
        transaction: Transaction,
        max_pages: usize,
    ) -> Result<VacuumReport, TransactionalHeapError> {
        if max_pages == 0 {
            return Err(TransactionalHeapError::ZeroVacuumBudget);
        }
        let _writer = self.lock_writer()?;
        let pages = self.read_pages()?.clone();
        if pages.is_empty() {
            return Ok(VacuumReport {
                directory_entries_reclaimed: self.directory.compact(transaction)?,
                ..VacuumReport::default()
            });
        }
        let horizon = self.transactions.reclamation_horizon()?;
        let start = self.vacuum_cursor.fetch_add(max_pages, Ordering::AcqRel) % pages.len();
        let count = max_pages.min(pages.len());
        let mut report = VacuumReport {
            pages_scanned: count,
            ..VacuumReport::default()
        };
        for offset in 0..count {
            let page_id = pages[(start + offset) % pages.len()];
            let guard = self.pool.pin(page_id)?;
            let read = guard.read()?;
            if read.header()?.page_type != PageType::Heap {
                return Err(TransactionalHeapError::WrongPageType(page_id));
            }
            let old_payload = read.payload()?.to_vec();
            drop(read);
            drop(guard);
            let mut heap = HeapPage::from_bytes(old_payload.clone())?;
            let mut reclaim = Vec::new();
            for slot_id in heap.live_slots() {
                let record = decode_row(heap.tuple(slot_id)?)?;
                if self.transactions.version_reclaimable(
                    record.metadata.created_tx,
                    record.metadata.deleted_tx,
                    horizon,
                )? {
                    reclaim.push(slot_id);
                }
            }
            if reclaim.is_empty() {
                continue;
            }
            for slot_id in &reclaim {
                heap.delete(*slot_id)?;
            }
            heap.compact()?;
            self.publish_heap_page(
                transaction,
                page_id,
                RecordType::Delete,
                &old_payload,
                &heap,
            )?;
            report.pages_changed += 1;
            report.versions_reclaimed += reclaim.len();
            if heap.live_count() == 0 {
                report.empty_pages += 1;
            }
        }
        report.directory_entries_reclaimed = self.directory.compact(transaction)?;
        Ok(report)
    }

    /// Flushes committed heap and row-directory page changes.
    ///
    /// # Errors
    ///
    /// Returns [`TransactionalHeapError`] when WAL enforcement or storage sync fails.
    pub fn flush(&self) -> Result<(), TransactionalHeapError> {
        self.pool.flush_all()?;
        Ok(())
    }

    fn read_location(
        &self,
        row_id: RowId,
        location: RowLocation,
    ) -> Result<RowRecord, TransactionalHeapError> {
        let guard = self.pool.pin(location.page_id)?;
        let read = guard.read()?;
        if read.header()?.page_type != PageType::Heap {
            return Err(TransactionalHeapError::WrongPageType(location.page_id));
        }
        let heap = HeapPage::from_bytes(read.payload()?.to_vec())?;
        if heap.row_id(location.slot_id)? != row_id {
            return Err(TransactionalHeapError::StaleDirectory(row_id));
        }
        Ok(decode_row(heap.tuple(location.slot_id)?)?)
    }

    fn insert_version(
        &self,
        transaction: Transaction,
        row_id: RowId,
        tuple: &[u8],
        excluded_page: Option<PageId>,
    ) -> Result<RowLocation, TransactionalHeapError> {
        let candidates = self.page_candidates()?;
        for page_id in candidates {
            if Some(page_id) == excluded_page {
                continue;
            }
            let guard = self.pool.pin(page_id)?;
            let read = guard.read()?;
            let old_payload = read.payload()?.to_vec();
            drop(read);
            drop(guard);
            let mut heap = HeapPage::from_bytes(old_payload.clone())?;
            let slot_id = match heap.insert(row_id, tuple) {
                Ok(slot_id) => slot_id,
                Err(HeapError::NoSpace) => continue,
                Err(error) => return Err(error.into()),
            };
            match self.transactions.acquire_page_write(transaction, page_id) {
                Ok(()) => {}
                Err(TransactionError::PageWriteConflict(_)) => continue,
                Err(error) => return Err(error.into()),
            }
            self.publish_heap_page(
                transaction,
                page_id,
                RecordType::Insert,
                &old_payload,
                &heap,
            )?;
            return Ok(RowLocation { page_id, slot_id });
        }

        let capacity = self
            .pool
            .page_size()?
            .checked_sub(PAGE_HEADER_SIZE)
            .ok_or(TransactionalHeapError::InvalidPageSize)?;
        let guard = self.pool.allocate(PageType::Heap)?;
        let page_id = guard.page_id();
        let empty = HeapPage::new(capacity)?;
        guard.write()?.replace_payload(empty.as_bytes())?;
        drop(guard);
        self.pool.flush_pages(&[page_id])?;
        self.write_pages()?.push(page_id);
        self.lock_free_space()?
            .insert(page_id, empty.total_free_space());

        let mut heap = empty;
        let slot_id = heap.insert(row_id, tuple)?;
        self.publish_heap_page(
            transaction,
            page_id,
            RecordType::Insert,
            &HeapPage::new(capacity)?.into_bytes(),
            &heap,
        )?;
        Ok(RowLocation { page_id, slot_id })
    }

    fn publish_heap_page(
        &self,
        transaction: Transaction,
        page_id: PageId,
        record_type: RecordType,
        old_payload: &[u8],
        heap: &HeapPage,
    ) -> Result<(), TransactionalHeapError> {
        self.transactions.acquire_page_write(transaction, page_id)?;
        if old_payload.len() != heap.as_bytes().len() {
            return Err(TransactionalHeapError::NonCanonicalHeapPage(page_id));
        }
        let lsn = self.transactions.log_page_delta(
            transaction,
            page_id.0,
            record_type,
            &PageDelta {
                offset: 0,
                redo: heap.as_bytes().to_vec(),
                undo: old_payload.to_vec(),
            },
        )?;
        self.pool
            .pin(page_id)?
            .write()?
            .replace_payload_at_lsn(heap.as_bytes(), lsn.0)?;
        self.lock_free_space()?
            .insert(page_id, heap.total_free_space());
        Ok(())
    }

    fn page_candidates(&self) -> Result<Vec<PageId>, TransactionalHeapError> {
        let mut candidates: Vec<_> = self
            .lock_free_space()?
            .iter()
            .map(|(page_id, free)| (*page_id, *free))
            .collect();
        candidates.sort_unstable_by_key(|(_, free)| std::cmp::Reverse(*free));
        Ok(candidates.into_iter().map(|(page_id, _)| page_id).collect())
    }

    fn lock_writer(&self) -> Result<MutexGuard<'_, ()>, TransactionalHeapError> {
        self.writer
            .lock()
            .map_err(|_| TransactionalHeapError::Poisoned("transactional heap writer"))
    }

    fn lock_free_space(
        &self,
    ) -> Result<MutexGuard<'_, HashMap<PageId, usize>>, TransactionalHeapError> {
        self.free_space
            .lock()
            .map_err(|_| TransactionalHeapError::Poisoned("heap free-space map"))
    }

    fn read_pages(&self) -> Result<RwLockReadGuard<'_, Vec<PageId>>, TransactionalHeapError> {
        self.pages
            .read()
            .map_err(|_| TransactionalHeapError::Poisoned("heap page list"))
    }

    fn write_pages(&self) -> Result<RwLockWriteGuard<'_, Vec<PageId>>, TransactionalHeapError> {
        self.pages
            .write()
            .map_err(|_| TransactionalHeapError::Poisoned("heap page list"))
    }
}

fn created_metadata(metadata: RowMetadata, transaction: Transaction) -> RowMetadata {
    RowMetadata {
        created_tx: transaction.id.0,
        deleted_tx: 0,
        commit_sequence: 0,
        ..metadata
    }
}

/// Transactional heap, row-directory, or vacuum failure.
#[derive(Debug)]
pub enum TransactionalHeapError {
    /// Buffer or backing-store failure.
    Buffer(BufferError),
    /// Slotted heap-page failure.
    Heap(HeapError),
    /// Tuple codec failure.
    Row(RowError),
    /// Generic page validation failure.
    Page(coheryn_page::PageError),
    /// Durable row-directory failure.
    BTree(BTreeError),
    /// Transaction, visibility, or WAL failure.
    Transaction(TransactionError),
    /// Catalog lists a heap page more than once.
    DuplicatePage(PageId),
    /// A catalog-owned page is not a heap page.
    WrongPageType(PageId),
    /// Directory location does not contain the requested logical row.
    StaleDirectory(RowId),
    /// Directory and tuple visibility metadata disagree.
    VisibilityMismatch(RowId),
    /// Logical row identity space is exhausted.
    RowIdExhausted,
    /// A conservative physical-record maintenance count exceeded host bounds.
    PhysicalRecordCountOverflow,
    /// Physical page cannot hold the fixed heap payload.
    InvalidPageSize,
    /// Existing and replacement heap payload lengths differ.
    NonCanonicalHeapPage(PageId),
    /// Incremental vacuum requires a nonzero page budget.
    ZeroVacuumBudget,
    /// Synchronization primitive was poisoned.
    Poisoned(&'static str),
}

impl fmt::Display for TransactionalHeapError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Buffer(source) => source.fmt(formatter),
            Self::Heap(source) => source.fmt(formatter),
            Self::Row(source) => source.fmt(formatter),
            Self::Page(source) => source.fmt(formatter),
            Self::BTree(source) => source.fmt(formatter),
            Self::Transaction(source) => source.fmt(formatter),
            Self::DuplicatePage(page) => write!(formatter, "heap page {} is listed twice", page.0),
            Self::WrongPageType(page) => write!(formatter, "page {} is not a heap page", page.0),
            Self::StaleDirectory(row) => write!(formatter, "row {row} has a stale directory entry"),
            Self::VisibilityMismatch(row) => {
                write!(
                    formatter,
                    "row {row} directory and tuple visibility disagree"
                )
            }
            Self::RowIdExhausted => write!(formatter, "logical row ID space exhausted"),
            Self::PhysicalRecordCountOverflow => {
                write!(formatter, "physical heap record count overflow")
            }
            Self::InvalidPageSize => write!(formatter, "invalid heap physical page size"),
            Self::NonCanonicalHeapPage(page) => {
                write!(formatter, "heap page {} has a noncanonical payload", page.0)
            }
            Self::ZeroVacuumBudget => write!(formatter, "vacuum page budget must be nonzero"),
            Self::Poisoned(component) => write!(formatter, "{component} is poisoned"),
        }
    }
}

impl Error for TransactionalHeapError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Buffer(source) => Some(source),
            Self::Heap(source) => Some(source),
            Self::Row(source) => Some(source),
            Self::Page(source) => Some(source),
            Self::BTree(source) => Some(source),
            Self::Transaction(source) => Some(source),
            _ => None,
        }
    }
}

impl From<BufferError> for TransactionalHeapError {
    fn from(value: BufferError) -> Self {
        Self::Buffer(value)
    }
}
impl From<HeapError> for TransactionalHeapError {
    fn from(value: HeapError) -> Self {
        Self::Heap(value)
    }
}
impl From<RowError> for TransactionalHeapError {
    fn from(value: RowError) -> Self {
        Self::Row(value)
    }
}
impl From<coheryn_page::PageError> for TransactionalHeapError {
    fn from(value: coheryn_page::PageError) -> Self {
        Self::Page(value)
    }
}
impl From<BTreeError> for TransactionalHeapError {
    fn from(value: BTreeError) -> Self {
        Self::BTree(value)
    }
}
impl From<TransactionError> for TransactionalHeapError {
    fn from(value: TransactionError) -> Self {
        Self::Transaction(value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use coheryn_catalog::OwnershipCatalog;
    use coheryn_mvcc::{execute_recovery, IsolationLevel, WalProtectedStore};
    use coheryn_storage::{CreateOptions, DatabaseFile, PageSize};
    use coheryn_wal::{Wal, WalOptions};
    use tempfile::{tempdir, TempDir};

    type TestStore = WalProtectedStore<DatabaseFile>;

    fn setup(
        directory: &TempDir,
        name: &str,
    ) -> (
        Arc<BufferPool<TestStore>>,
        Arc<TransactionManager>,
        Arc<Mutex<Wal>>,
    ) {
        let database = DatabaseFile::create(
            directory.path().join(format!("{name}.coh")),
            CreateOptions {
                page_size: PageSize::KiB4,
                feature_bits: 0,
            },
        )
        .unwrap();
        let wal = Arc::new(Mutex::new(
            Wal::create(
                directory.path().join(format!("{name}.coh-wal")),
                database.metadata().database_uuid,
                WalOptions::default(),
            )
            .unwrap(),
        ));
        let transactions = Arc::new(TransactionManager::new(Arc::clone(&wal)).unwrap());
        let pool = Arc::new(
            BufferPool::new(WalProtectedStore::new(database, Arc::clone(&wal)), 16).unwrap(),
        );
        (pool, transactions, wal)
    }

    #[test]
    fn update_preserves_old_snapshot_and_vacuum_waits_for_it() {
        let directory = tempdir().unwrap();
        let (pool, transactions, _wal) = setup(&directory, "versions");
        let table = TransactionalHeap::create(pool, Arc::clone(&transactions)).unwrap();
        let writer = transactions.begin(IsolationLevel::Snapshot).unwrap();
        let row_id = table
            .insert(
                writer,
                RowMetadata {
                    schema_version: 1,
                    ..RowMetadata::default()
                },
                &[StoredValue::Text("first".into())],
            )
            .unwrap();
        assert_eq!(
            table.get(writer.snapshot, row_id).unwrap().values,
            vec![StoredValue::Text("first".into())]
        );
        transactions.commit(writer).unwrap();

        let old_reader = transactions.begin(IsolationLevel::Snapshot).unwrap();
        let updater = transactions.begin(IsolationLevel::Snapshot).unwrap();
        table
            .update(
                updater,
                row_id,
                RowMetadata {
                    schema_version: 2,
                    ..RowMetadata::default()
                },
                &[StoredValue::Text("second".into())],
            )
            .unwrap();
        assert_eq!(
            table.get(updater.snapshot, row_id).unwrap().values,
            vec![StoredValue::Text("second".into())]
        );
        transactions.commit(updater).unwrap();
        assert_eq!(
            table.get(old_reader.snapshot, row_id).unwrap().values,
            vec![StoredValue::Text("first".into())]
        );

        let early_vacuum = transactions.begin(IsolationLevel::Snapshot).unwrap();
        let report = table.vacuum(early_vacuum, 1).unwrap();
        assert_eq!(report.versions_reclaimed, 0);
        assert_eq!(report.directory_entries_reclaimed, 0);
        transactions.commit(early_vacuum).unwrap();
        transactions.abort(old_reader).unwrap();

        let vacuum = transactions.begin(IsolationLevel::Snapshot).unwrap();
        let report = table.vacuum(vacuum, 1).unwrap();
        assert_eq!(report.versions_reclaimed, 1);
        assert_eq!(report.directory_entries_reclaimed, 1);
        transactions.commit(vacuum).unwrap();
        let current = transactions.begin(IsolationLevel::Snapshot).unwrap();
        assert_eq!(
            table
                .get(current.snapshot, row_id)
                .unwrap()
                .metadata
                .schema_version,
            2
        );
        transactions.abort(current).unwrap();
    }

    #[test]
    fn aborted_update_remains_invisible_and_is_reclaimed() {
        let directory = tempdir().unwrap();
        let (pool, transactions, _wal) = setup(&directory, "abort");
        let table = TransactionalHeap::create(pool, Arc::clone(&transactions)).unwrap();
        let writer = transactions.begin(IsolationLevel::Snapshot).unwrap();
        let row_id = table
            .insert(writer, RowMetadata::default(), &[StoredValue::UInt64(1)])
            .unwrap();
        transactions.commit(writer).unwrap();
        let loser = transactions.begin(IsolationLevel::Snapshot).unwrap();
        table
            .update(
                loser,
                row_id,
                RowMetadata::default(),
                &[StoredValue::UInt64(2)],
            )
            .unwrap();
        transactions.abort(loser).unwrap();

        let reader = transactions.begin(IsolationLevel::Snapshot).unwrap();
        assert_eq!(
            table.get(reader.snapshot, row_id).unwrap().values,
            vec![StoredValue::UInt64(1)]
        );
        transactions.abort(reader).unwrap();
        let vacuum = transactions.begin(IsolationLevel::Snapshot).unwrap();
        let report = table.vacuum(vacuum, 1).unwrap();
        assert_eq!(report.versions_reclaimed, 1);
        assert_eq!(report.directory_entries_reclaimed, 1);
        transactions.commit(vacuum).unwrap();
    }

    #[test]
    fn concurrent_updaters_follow_first_updater_wins() {
        let directory = tempdir().unwrap();
        let (pool, transactions, _wal) = setup(&directory, "conflict");
        let table = TransactionalHeap::create(pool, Arc::clone(&transactions)).unwrap();
        let creator = transactions.begin(IsolationLevel::Snapshot).unwrap();
        let row_id = table
            .insert(creator, RowMetadata::default(), &[StoredValue::UInt64(1)])
            .unwrap();
        transactions.commit(creator).unwrap();

        let first = transactions.begin(IsolationLevel::Snapshot).unwrap();
        let second = transactions.begin(IsolationLevel::Snapshot).unwrap();
        table
            .update(
                first,
                row_id,
                RowMetadata::default(),
                &[StoredValue::UInt64(2)],
            )
            .unwrap();
        assert!(matches!(
            table.update(
                second,
                row_id,
                RowMetadata::default(),
                &[StoredValue::UInt64(3)]
            ),
            Err(TransactionalHeapError::Transaction(
                TransactionError::WriteConflict(conflict)
            )) if conflict == row_id
        ));
        transactions.abort(second).unwrap();
        transactions.commit(first).unwrap();
    }

    #[test]
    fn directory_tuple_disagreement_fails_closed() {
        let directory = tempdir().unwrap();
        let (pool, transactions, _wal) = setup(&directory, "mismatch");
        let table = TransactionalHeap::create(pool, Arc::clone(&transactions)).unwrap();
        let creator = transactions.begin(IsolationLevel::Snapshot).unwrap();
        let first = table
            .insert(creator, RowMetadata::default(), &[StoredValue::UInt64(1)])
            .unwrap();
        let second = table
            .insert(creator, RowMetadata::default(), &[StoredValue::UInt64(2)])
            .unwrap();
        transactions.commit(creator).unwrap();

        let corruptor = transactions.begin(IsolationLevel::Snapshot).unwrap();
        let wrong_location = table.directory.resolve(corruptor.snapshot, second).unwrap();
        table
            .directory
            .relocate(corruptor, first, wrong_location)
            .unwrap();
        transactions.commit(corruptor).unwrap();

        let reader = transactions.begin(IsolationLevel::Snapshot).unwrap();
        assert!(matches!(
            table.get(reader.snapshot, first),
            Err(TransactionalHeapError::StaleDirectory(row)) if row == first
        ));
        transactions.abort(reader).unwrap();
    }

    #[test]
    fn publishes_complete_table_ownership_to_the_catalog() {
        let directory = tempdir().unwrap();
        let (pool, transactions, _wal) = setup(&directory, "ownership");
        let table =
            TransactionalHeap::create(Arc::clone(&pool), Arc::clone(&transactions)).unwrap();
        let writer = transactions.begin(IsolationLevel::Snapshot).unwrap();
        table
            .insert(
                writer,
                RowMetadata::default(),
                &[StoredValue::Blob(vec![7; 3_500])],
            )
            .unwrap();
        transactions.commit(writer).unwrap();
        table.flush().unwrap();
        let descriptor = table
            .ownership_descriptor(ObjectId::new(11).unwrap())
            .unwrap();
        let expected = descriptor.pages.clone();
        let catalog = OwnershipCatalog::publish(pool, vec![descriptor]).unwrap();
        assert!(catalog.protected_pages().contains(&catalog.root_page()));
        assert!(expected
            .iter()
            .all(|page| catalog.protected_pages().contains(page)));
    }

    #[test]
    fn cross_page_update_recovers_after_commit_without_page_flush() {
        let directory = tempdir().unwrap();
        let database_path = directory.path().join("recovery.coh");
        let wal_path = directory.path().join("recovery.coh-wal");
        let (pool, transactions, wal) = setup(&directory, "recovery");
        let table =
            TransactionalHeap::create(Arc::clone(&pool), Arc::clone(&transactions)).unwrap();
        let initial = transactions.begin(IsolationLevel::Snapshot).unwrap();
        let row_id = table
            .insert(
                initial,
                RowMetadata::default(),
                &[StoredValue::Blob(vec![1; 3_500])],
            )
            .unwrap();
        transactions.commit(initial).unwrap();
        table.flush().unwrap();

        let updater = transactions.begin(IsolationLevel::Snapshot).unwrap();
        table
            .update(
                updater,
                row_id,
                RowMetadata {
                    schema_version: 9,
                    ..RowMetadata::default()
                },
                &[StoredValue::Blob(vec![2; 3_500])],
            )
            .unwrap();
        transactions.commit(updater).unwrap();
        let root = table.directory_root();
        let pages = table.pages().unwrap();
        assert!(pages.len() >= 2);
        let database_uuid = wal.lock().unwrap().database_uuid();
        drop(table);
        drop(pool);
        drop(transactions);
        drop(wal);

        let mut database = DatabaseFile::open(database_path).unwrap();
        let (mut wal, _) = Wal::open(wal_path, database_uuid).unwrap();
        let report = execute_recovery(&mut database, &mut wal).unwrap();
        assert!(report.redo_applied >= 4);
        let wal = Arc::new(Mutex::new(wal));
        let transactions = Arc::new(TransactionManager::new(Arc::clone(&wal)).unwrap());
        let pool = Arc::new(BufferPool::new(WalProtectedStore::new(database, wal), 16).unwrap());
        let reopened =
            TransactionalHeap::open_from_directory(pool, Arc::clone(&transactions), root).unwrap();
        let reader = transactions.begin(IsolationLevel::Snapshot).unwrap();
        let record = reopened.get(reader.snapshot, row_id).unwrap();
        assert_eq!(record.metadata.schema_version, 9);
        assert_eq!(record.values, vec![StoredValue::Blob(vec![2; 3_500])]);
        transactions.abort(reader).unwrap();
    }

    #[test]
    fn crash_recovery_undoes_an_uncommitted_cross_page_update() {
        let directory = tempdir().unwrap();
        let database_path = directory.path().join("loser.coh");
        let wal_path = directory.path().join("loser.coh-wal");
        let (pool, transactions, wal) = setup(&directory, "loser");
        let table =
            TransactionalHeap::create(Arc::clone(&pool), Arc::clone(&transactions)).unwrap();
        let initial = transactions.begin(IsolationLevel::Snapshot).unwrap();
        let row_id = table
            .insert(
                initial,
                RowMetadata::default(),
                &[StoredValue::Blob(vec![1; 3_500])],
            )
            .unwrap();
        transactions.commit(initial).unwrap();
        table.flush().unwrap();

        let loser = transactions.begin(IsolationLevel::Snapshot).unwrap();
        table
            .update(
                loser,
                row_id,
                RowMetadata::default(),
                &[StoredValue::Blob(vec![2; 3_500])],
            )
            .unwrap();
        wal.lock().unwrap().flush().unwrap();
        table.flush().unwrap();
        let root = table.directory_root();
        let pages = table.pages().unwrap();
        let database_uuid = wal.lock().unwrap().database_uuid();
        drop(table);
        drop(pool);
        drop(transactions);
        drop(wal);

        let mut database = DatabaseFile::open(database_path).unwrap();
        let (mut wal, _) = Wal::open(wal_path, database_uuid).unwrap();
        let report = execute_recovery(&mut database, &mut wal).unwrap();
        assert!(report.undo_applied >= 4);
        assert_eq!(report.losers_aborted, 1);
        let wal = Arc::new(Mutex::new(wal));
        let transactions = Arc::new(TransactionManager::new(Arc::clone(&wal)).unwrap());
        let pool = Arc::new(BufferPool::new(WalProtectedStore::new(database, wal), 16).unwrap());
        let reopened =
            TransactionalHeap::open(pool, Arc::clone(&transactions), root, pages).unwrap();
        let reader = transactions.begin(IsolationLevel::Snapshot).unwrap();
        assert_eq!(
            reopened.get(reader.snapshot, row_id).unwrap().values,
            vec![StoredValue::Blob(vec![1; 3_500])]
        );
        transactions.abort(reader).unwrap();
    }

    #[test]
    fn delete_is_snapshot_visible_then_reuses_vacuumed_capacity() {
        let directory = tempdir().unwrap();
        let (pool, transactions, _wal) = setup(&directory, "delete");
        let table = TransactionalHeap::create(pool, Arc::clone(&transactions)).unwrap();
        let writer = transactions.begin(IsolationLevel::Snapshot).unwrap();
        let row_id = table
            .insert(
                writer,
                RowMetadata::default(),
                &[StoredValue::Text("retained".into())],
            )
            .unwrap();
        transactions.commit(writer).unwrap();
        let old_reader = transactions.begin(IsolationLevel::Snapshot).unwrap();
        let deleter = transactions.begin(IsolationLevel::Snapshot).unwrap();
        table.delete(deleter, row_id).unwrap();
        transactions.commit(deleter).unwrap();
        assert!(table.get(old_reader.snapshot, row_id).is_ok());
        transactions.abort(old_reader).unwrap();

        let current = transactions.begin(IsolationLevel::Snapshot).unwrap();
        assert!(matches!(
            table.get(current.snapshot, row_id),
            Err(TransactionalHeapError::BTree(BTreeError::RowNotFound(_)))
        ));
        transactions.abort(current).unwrap();
        let vacuum = transactions.begin(IsolationLevel::Snapshot).unwrap();
        let report = table.vacuum(vacuum, 1).unwrap();
        assert_eq!(report.versions_reclaimed, 1);
        assert_eq!(report.empty_pages, 1);
        transactions.commit(vacuum).unwrap();
        let page_count = table.pages().unwrap().len();
        let reachable = table.reachable_pages().unwrap();
        assert!(reachable.contains(&table.directory_root()));
        assert!(table
            .pages()
            .unwrap()
            .iter()
            .all(|page_id| reachable.contains(page_id)));

        let next = transactions.begin(IsolationLevel::Snapshot).unwrap();
        table
            .insert(
                next,
                RowMetadata::default(),
                &[StoredValue::Text("replacement".into())],
            )
            .unwrap();
        transactions.commit(next).unwrap();
        assert_eq!(table.pages().unwrap().len(), page_count);
    }

    #[test]
    fn randomized_version_history_matches_snapshot_reference_model() {
        let directory = tempdir().unwrap();
        let (pool, transactions, _wal) = setup(&directory, "version-model");
        let table = TransactionalHeap::create(pool, Arc::clone(&transactions)).unwrap();
        let creator = transactions.begin(IsolationLevel::Snapshot).unwrap();
        let row_id = table
            .insert(creator, RowMetadata::default(), &[StoredValue::UInt64(0)])
            .unwrap();
        transactions.commit(creator).unwrap();

        let mut expected = 0_u64;
        let mut random = 0x4d59_5df4_d0f3_3173_u64;
        for candidate in 1..=96_u64 {
            random = random
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let should_commit = random & 3 != 0;
            let before = expected;
            let old_reader = transactions.begin(IsolationLevel::Snapshot).unwrap();
            let writer = transactions.begin(IsolationLevel::Snapshot).unwrap();
            table
                .update(
                    writer,
                    row_id,
                    RowMetadata::default(),
                    &[StoredValue::UInt64(candidate)],
                )
                .unwrap();
            if should_commit {
                transactions.commit(writer).unwrap();
                expected = candidate;
            } else {
                transactions.abort(writer).unwrap();
            }
            assert_eq!(
                table.get(old_reader.snapshot, row_id).unwrap().values,
                vec![StoredValue::UInt64(before)]
            );
            transactions.abort(old_reader).unwrap();
            let current = transactions.begin(IsolationLevel::Snapshot).unwrap();
            assert_eq!(
                table.get(current.snapshot, row_id).unwrap().values,
                vec![StoredValue::UInt64(expected)]
            );
            transactions.abort(current).unwrap();
            let vacuum = transactions.begin(IsolationLevel::Snapshot).unwrap();
            let page_budget = table.pages().unwrap().len().max(1);
            table.vacuum(vacuum, page_budget).unwrap();
            transactions.commit(vacuum).unwrap();
        }
    }
}
