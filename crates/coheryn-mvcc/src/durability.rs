use coheryn_page::{validate_page, PageId, PageType};
use coheryn_storage::{AllocationSnapshot, PageStore, StorageError};
use coheryn_wal::{Lsn, Wal};
use std::sync::{Arc, Mutex};

/// Page-store wrapper enforcing the write-ahead rule on every ordinary write.
pub struct WalProtectedStore<S: PageStore> {
    inner: S,
    wal: Arc<Mutex<Wal>>,
}

impl<S: PageStore> WalProtectedStore<S> {
    /// Wraps a page store with a shared WAL durability boundary.
    pub fn new(inner: S, wal: Arc<Mutex<Wal>>) -> Self {
        Self { inner, wal }
    }

    /// Returns the underlying store after removing WAL enforcement.
    pub fn into_inner(self) -> S {
        self.inner
    }
}

impl<S: PageStore> PageStore for WalProtectedStore<S> {
    fn page_size(&self) -> usize {
        self.inner.page_size()
    }

    fn page_count(&self) -> u64 {
        self.inner.page_count()
    }

    fn read_page(&mut self, page_id: PageId) -> Result<Vec<u8>, StorageError> {
        self.inner.read_page(page_id)
    }

    fn write_page(&mut self, page_id: PageId, page: &[u8]) -> Result<(), StorageError> {
        let header = validate_page(page, Some(page_id))?;
        if header.page_lsn != 0 {
            let wal = self
                .wal
                .lock()
                .map_err(|_| StorageError::WriteAheadViolation {
                    page_lsn: header.page_lsn,
                    durable_lsn: 0,
                })?;
            let durable_lsn = wal.durable_lsn();
            if !wal.is_durable(Lsn(header.page_lsn)) {
                return Err(StorageError::WriteAheadViolation {
                    page_lsn: header.page_lsn,
                    durable_lsn: durable_lsn.0,
                });
            }
        }
        self.inner.write_page(page_id, page)
    }

    fn allocate_page(&mut self, page_type: PageType) -> Result<PageId, StorageError> {
        self.inner.allocate_page(page_type)
    }

    fn release_page(&mut self, page_id: PageId) -> Result<(), StorageError> {
        self.inner.release_page(page_id)
    }

    fn publish_catalog(&mut self, payload: &[u8]) -> Result<PageId, StorageError> {
        self.inner.publish_catalog(payload)
    }

    fn publish_catalog_root(&mut self, root: PageId) -> Result<(), StorageError> {
        self.inner.publish_catalog_root(root)
    }

    fn allocation_snapshot(&mut self) -> Result<AllocationSnapshot, StorageError> {
        self.inner.allocation_snapshot()
    }

    fn publish_checkpoint(&mut self, checkpoint_lsn: u64) -> Result<(), StorageError> {
        self.inner.publish_checkpoint(checkpoint_lsn)
    }

    fn sync_pages(&mut self) -> Result<(), StorageError> {
        self.inner.sync_pages()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use coheryn_page::{encode_page, set_page_lsn, PageHeader};
    use coheryn_storage::{CreateOptions, DatabaseFile};
    use coheryn_wal::{PageDelta, RecordType, TransactionId, WalOptions};
    use tempfile::tempdir;

    #[test]
    fn rejects_page_write_until_its_wal_record_is_durable() {
        let directory = tempdir().unwrap();
        let database_path = directory.path().join("durability.coh");
        let wal_path = directory.path().join("durability.coh-wal");
        let database = DatabaseFile::create(database_path, CreateOptions::default()).unwrap();
        let database_uuid = database.metadata().database_uuid;
        let wal = Arc::new(Mutex::new(
            Wal::create(wal_path, database_uuid, WalOptions::default()).unwrap(),
        ));
        let mut store = WalProtectedStore::new(database, Arc::clone(&wal));
        let page_id = store.allocate_page(PageType::Catalog).unwrap();
        let mut page = encode_page(
            store.page_size(),
            PageHeader::new(PageType::Catalog, page_id, 0, 0, 0, 0),
            b"new",
        )
        .unwrap();

        let transaction_id = TransactionId(1);
        let lsn = {
            let mut wal = wal.lock().unwrap();
            wal.begin_transaction(transaction_id).unwrap();
            wal.append_page_delta(
                transaction_id,
                page_id.0,
                RecordType::Update,
                &PageDelta {
                    offset: 0,
                    redo: b"new".to_vec(),
                    undo: b"old".to_vec(),
                },
            )
            .unwrap()
        };
        set_page_lsn(&mut page, lsn.0).unwrap();

        assert!(matches!(
            store.write_page(page_id, &page),
            Err(StorageError::WriteAheadViolation { page_lsn, .. }) if page_lsn == lsn.0
        ));
        wal.lock().unwrap().flush().unwrap();
        store.write_page(page_id, &page).unwrap();
    }
}
