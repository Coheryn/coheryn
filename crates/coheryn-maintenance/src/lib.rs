//! Ordered clean checkpoint, WAL recycling, and physical reclamation.

use coheryn_buffer::{BufferError, BufferPool};
use coheryn_catalog::{CatalogError, OwnedObject, OwnershipCatalog, ReclamationReport};
use coheryn_mvcc::{TransactionError, TransactionManager};
use coheryn_page::PageId;
use coheryn_storage::PageStore;
use coheryn_wal::{Lsn, Wal, WalError};
use std::error::Error;
use std::fmt;
use std::sync::{Arc, Mutex, MutexGuard};

/// Options for one coordinated clean-maintenance pass.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MaintenanceOptions {
    /// Physically discard the WAL prefix below the new clean checkpoint.
    pub recycle_wal: bool,
    /// Maximum allocated page IDs inspected by global reclamation.
    pub reclamation_page_budget: usize,
}

impl Default for MaintenanceOptions {
    fn default() -> Self {
        Self {
            recycle_wal: true,
            reclamation_page_budget: 128,
        }
    }
}

/// Durable results of one completed maintenance pass.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MaintenanceReport {
    /// Outcome checkpoint published in the database superblock.
    pub checkpoint_lsn: Lsn,
    /// Newly published ownership-catalog root.
    pub catalog_root: PageId,
    /// Whether the WAL prefix was physically replaced.
    pub wal_recycled: bool,
    /// Bounded global reclamation counts.
    pub reclamation: ReclamationReport,
}

/// Serializes and executes the RFC-0027 clean-maintenance protocol.
pub struct MaintenanceCoordinator<S: PageStore> {
    pool: Arc<BufferPool<S>>,
    transactions: Arc<TransactionManager>,
    wal: Arc<Mutex<Wal>>,
    serial: Mutex<()>,
}

impl<S: PageStore> MaintenanceCoordinator<S> {
    /// Creates a coordinator over one database's shared storage components.
    pub fn new(
        pool: Arc<BufferPool<S>>,
        transactions: Arc<TransactionManager>,
        wal: Arc<Mutex<Wal>>,
    ) -> Self {
        Self {
            pool,
            transactions,
            wal,
            serial: Mutex::new(()),
        }
    }

    /// Executes the complete clean-maintenance ordering.
    ///
    /// `objects` must contain the complete current ownership set. Logical MVCC
    /// vacuum should run before this method; physical ownership sweep runs last.
    ///
    /// # Errors
    ///
    /// Returns [`MaintenanceError`] for active transactions, invalid ownership,
    /// page flush, checkpoint publication, WAL recycling, or reclamation failure.
    pub fn run(
        &self,
        objects: Vec<OwnedObject>,
        options: MaintenanceOptions,
    ) -> Result<MaintenanceReport, MaintenanceError> {
        if options.reclamation_page_budget == 0 {
            return Err(MaintenanceError::ZeroReclamationBudget);
        }
        let _serial = self.lock_serial()?;
        let clean = self.transactions.begin_clean_maintenance()?;
        self.pool.flush_all()?;
        let catalog = OwnershipCatalog::publish(Arc::clone(&self.pool), objects)?;
        let checkpoint_lsn = clean.checkpoint_outcomes()?;
        self.pool.publish_checkpoint(checkpoint_lsn.0)?;
        let wal_recycled = if options.recycle_wal {
            let recycled = self.lock_wal()?.recycle_to_clean_checkpoint()?;
            if recycled != checkpoint_lsn {
                return Err(MaintenanceError::CheckpointMismatch {
                    expected: checkpoint_lsn,
                    actual: recycled,
                });
            }
            true
        } else {
            false
        };
        let reclamation = catalog.reclaim_unowned(options.reclamation_page_budget)?;
        Ok(MaintenanceReport {
            checkpoint_lsn,
            catalog_root: catalog.root_page(),
            wal_recycled,
            reclamation,
        })
    }

    fn lock_serial(&self) -> Result<MutexGuard<'_, ()>, MaintenanceError> {
        self.serial
            .lock()
            .map_err(|_| MaintenanceError::Poisoned("maintenance coordinator"))
    }

    fn lock_wal(&self) -> Result<MutexGuard<'_, Wal>, MaintenanceError> {
        self.wal
            .lock()
            .map_err(|_| MaintenanceError::Poisoned("write-ahead log"))
    }
}

/// Coordinated maintenance failure.
#[derive(Debug)]
pub enum MaintenanceError {
    /// Buffer, storage, or checkpoint publication failure.
    Buffer(BufferError),
    /// Transaction state or outcome-checkpoint failure.
    Transaction(TransactionError),
    /// Ownership publication or global reclamation failure.
    Catalog(CatalogError),
    /// WAL replacement failure.
    Wal(WalError),
    /// Reclamation must remain explicitly bounded and nonzero.
    ZeroReclamationBudget,
    /// WAL retained a checkpoint other than the database-published boundary.
    CheckpointMismatch {
        /// Database-published checkpoint.
        expected: Lsn,
        /// WAL-retained checkpoint.
        actual: Lsn,
    },
    /// A synchronization primitive was poisoned.
    Poisoned(&'static str),
}

impl fmt::Display for MaintenanceError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Buffer(source) => source.fmt(formatter),
            Self::Transaction(source) => source.fmt(formatter),
            Self::Catalog(source) => source.fmt(formatter),
            Self::Wal(source) => source.fmt(formatter),
            Self::ZeroReclamationBudget => write!(formatter, "reclamation budget must be nonzero"),
            Self::CheckpointMismatch { expected, actual } => write!(
                formatter,
                "database checkpoint {} differs from recycled WAL checkpoint {}",
                expected.0, actual.0
            ),
            Self::Poisoned(component) => write!(formatter, "{component} is poisoned"),
        }
    }
}

impl Error for MaintenanceError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Buffer(source) => Some(source),
            Self::Transaction(source) => Some(source),
            Self::Catalog(source) => Some(source),
            Self::Wal(source) => Some(source),
            _ => None,
        }
    }
}

impl From<BufferError> for MaintenanceError {
    fn from(value: BufferError) -> Self {
        Self::Buffer(value)
    }
}
impl From<TransactionError> for MaintenanceError {
    fn from(value: TransactionError) -> Self {
        Self::Transaction(value)
    }
}
impl From<CatalogError> for MaintenanceError {
    fn from(value: CatalogError) -> Self {
        Self::Catalog(value)
    }
}
impl From<WalError> for MaintenanceError {
    fn from(value: WalError) -> Self {
        Self::Wal(value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use coheryn_catalog::{ObjectId, ObjectKind};
    use coheryn_mvcc::{IsolationLevel, WalProtectedStore};
    use coheryn_page::PageType;
    use coheryn_storage::{AllocationSnapshot, CreateOptions, DatabaseFile, StorageError};
    use coheryn_wal::WalOptions;
    use std::io;
    use std::sync::atomic::{AtomicUsize, Ordering};

    type TestStore = WalProtectedStore<DatabaseFile>;

    struct ScheduledStore<S> {
        inner: S,
        fail_stage: usize,
        fail_after: bool,
        stage: AtomicUsize,
    }

    impl<S> ScheduledStore<S> {
        fn new(inner: S, fail_stage: usize, fail_after: bool) -> Self {
            Self {
                inner,
                fail_stage,
                fail_after,
                stage: AtomicUsize::new(0),
            }
        }

        fn boundary(&self, after: bool) -> Result<(), StorageError> {
            if after == self.fail_after && self.stage.load(Ordering::Acquire) == self.fail_stage {
                return Err(StorageError::FileIo(io::Error::new(
                    io::ErrorKind::Other,
                    "injected maintenance failure",
                )));
            }
            Ok(())
        }

        fn begin_stage(&self) -> Result<(), StorageError> {
            self.stage.fetch_add(1, Ordering::AcqRel);
            self.boundary(false)
        }
    }

    impl<S: PageStore> PageStore for ScheduledStore<S> {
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
            self.begin_stage()?;
            self.inner.write_page(page_id, page)?;
            self.boundary(true)
        }
        fn allocate_page(&mut self, page_type: PageType) -> Result<PageId, StorageError> {
            self.inner.allocate_page(page_type)
        }
        fn release_page(&mut self, page_id: PageId) -> Result<(), StorageError> {
            self.begin_stage()?;
            self.inner.release_page(page_id)?;
            self.boundary(true)
        }
        fn publish_catalog(&mut self, payload: &[u8]) -> Result<PageId, StorageError> {
            self.begin_stage()?;
            let root = self.inner.publish_catalog(payload)?;
            self.boundary(true)?;
            Ok(root)
        }
        fn publish_catalog_root(&mut self, root: PageId) -> Result<(), StorageError> {
            self.begin_stage()?;
            self.inner.publish_catalog_root(root)?;
            self.boundary(true)
        }
        fn allocation_snapshot(&mut self) -> Result<AllocationSnapshot, StorageError> {
            self.inner.allocation_snapshot()
        }
        fn publish_checkpoint(&mut self, checkpoint_lsn: u64) -> Result<(), StorageError> {
            self.begin_stage()?;
            self.inner.publish_checkpoint(checkpoint_lsn)?;
            self.boundary(true)
        }
        fn sync_pages(&mut self) -> Result<(), StorageError> {
            self.begin_stage()?;
            self.inner.sync_pages()?;
            self.boundary(true)
        }
    }

    fn setup(
        directory: &tempfile::TempDir,
        name: &str,
    ) -> (
        Arc<BufferPool<TestStore>>,
        Arc<TransactionManager>,
        Arc<Mutex<Wal>>,
    ) {
        let database = DatabaseFile::create(
            directory.path().join(format!("{name}.coh")),
            CreateOptions::default(),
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
            BufferPool::new(WalProtectedStore::new(database, Arc::clone(&wal)), 8).unwrap(),
        );
        (pool, transactions, wal)
    }

    #[test]
    fn maintenance_publishes_one_reopenable_clean_boundary() {
        let directory = tempfile::tempdir().unwrap();
        let database_path = directory.path().join("clean.coh");
        let wal_path = directory.path().join("clean.coh-wal");
        let (pool, transactions, wal) = setup(&directory, "clean");
        let owned = pool.allocate(PageType::BTreeInternal).unwrap().page_id();
        let unowned = pool.allocate(PageType::BTreeLeaf).unwrap().page_id();
        let transaction = transactions.begin(IsolationLevel::Snapshot).unwrap();
        transactions.commit(transaction).unwrap();
        let coordinator = MaintenanceCoordinator::new(
            Arc::clone(&pool),
            Arc::clone(&transactions),
            Arc::clone(&wal),
        );
        let report = coordinator
            .run(
                vec![OwnedObject {
                    object_id: ObjectId::new(1).unwrap(),
                    kind: ObjectKind::Index,
                    root: owned,
                    pages: vec![owned],
                }],
                MaintenanceOptions {
                    recycle_wal: true,
                    reclamation_page_budget: 32,
                },
            )
            .unwrap();
        assert!(report.wal_recycled);
        assert_eq!(report.reclamation.pages_reclaimed, 1);
        assert_eq!(pool.allocate(PageType::Heap).unwrap().page_id(), unowned);
        let database_uuid = wal.lock().unwrap().database_uuid();
        drop(coordinator);
        drop(pool);
        drop(transactions);
        drop(wal);

        let database = DatabaseFile::open(database_path).unwrap();
        assert_eq!(database.metadata().checkpoint_lsn, report.checkpoint_lsn.0);
        assert_eq!(database.metadata().catalog_root, report.catalog_root);
        let (wal, _) = Wal::open(wal_path, database_uuid).unwrap();
        assert_eq!(wal.base_lsn(), report.checkpoint_lsn);
        TransactionManager::new(Arc::new(Mutex::new(wal))).unwrap();
    }

    #[test]
    fn active_transaction_rejection_precedes_catalog_publication() {
        let directory = tempfile::tempdir().unwrap();
        let (pool, transactions, wal) = setup(&directory, "active");
        let owned = pool.allocate(PageType::BTreeInternal).unwrap().page_id();
        let active = transactions.begin(IsolationLevel::Snapshot).unwrap();
        let coordinator =
            MaintenanceCoordinator::new(Arc::clone(&pool), Arc::clone(&transactions), wal);
        assert!(matches!(
            coordinator.run(
                vec![OwnedObject {
                    object_id: ObjectId::new(1).unwrap(),
                    kind: ObjectKind::Index,
                    root: owned,
                    pages: vec![owned],
                }],
                MaintenanceOptions::default()
            ),
            Err(MaintenanceError::Transaction(
                TransactionError::ActiveTransactionsAtCheckpoint
            ))
        ));
        assert_eq!(pool.allocation_snapshot().unwrap().catalog_root, PageId(0));
        transactions.abort(active).unwrap();
    }

    #[test]
    fn every_storage_boundary_reopens_after_before_and_after_failures() {
        use coheryn_mvcc::execute_recovery;

        for fail_stage in 1..=5 {
            for fail_after in [false, true] {
                let directory = tempfile::tempdir().unwrap();
                let database_path = directory.path().join("fault.coh");
                let wal_path = directory.path().join("fault.coh-wal");
                let database =
                    DatabaseFile::create(&database_path, CreateOptions::default()).unwrap();
                let database_uuid = database.metadata().database_uuid;
                let wal = Arc::new(Mutex::new(
                    Wal::create(&wal_path, database_uuid, WalOptions::default()).unwrap(),
                ));
                let transactions = Arc::new(TransactionManager::new(Arc::clone(&wal)).unwrap());
                let store = ScheduledStore::new(
                    WalProtectedStore::new(database, Arc::clone(&wal)),
                    fail_stage,
                    fail_after,
                );
                let pool = Arc::new(BufferPool::new(store, 8).unwrap());
                let owned = pool.allocate(PageType::BTreeInternal).unwrap();
                let owned_id = owned.page_id();
                owned.write().unwrap().replace_payload(b"owned").unwrap();
                drop(owned);
                pool.allocate(PageType::BTreeLeaf).unwrap();
                let transaction = transactions.begin(IsolationLevel::Snapshot).unwrap();
                transactions.commit(transaction).unwrap();
                let coordinator = MaintenanceCoordinator::new(
                    Arc::clone(&pool),
                    Arc::clone(&transactions),
                    Arc::clone(&wal),
                );
                let result = coordinator.run(
                    vec![OwnedObject {
                        object_id: ObjectId::new(1).unwrap(),
                        kind: ObjectKind::Index,
                        root: owned_id,
                        pages: vec![owned_id],
                    }],
                    MaintenanceOptions {
                        recycle_wal: false,
                        reclamation_page_budget: 32,
                    },
                );
                assert!(result.is_err(), "stage {fail_stage}, after={fail_after}");
                drop(coordinator);
                drop(pool);
                drop(transactions);
                drop(wal);

                let mut database = DatabaseFile::open(&database_path).unwrap();
                database.integrity_check().unwrap();
                let (mut wal, _) = Wal::open(&wal_path, database_uuid).unwrap();
                execute_recovery(&mut database, &mut wal).unwrap();
                TransactionManager::new(Arc::new(Mutex::new(wal))).unwrap();
            }
        }
    }
}
