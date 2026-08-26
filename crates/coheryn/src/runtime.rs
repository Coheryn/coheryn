use coheryn_btree::{BPlusTree, BTreeError};
use coheryn_buffer::{BufferError, BufferPool};
use coheryn_catalog::{
    CatalogError, ColumnDescriptor, ColumnId, ColumnStatisticsDescriptor, IndexDescriptor,
    LogicalType, ObjectId, ObjectKind, OwnedObject, OwnershipCatalog, SystemCatalog,
    SystemCatalogSnapshot, TableDescriptor, TableStatisticsDescriptor,
};
use coheryn_heap::{RowMetadata, StoredValue};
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
    BatchResult, BoundColumnDefinition, BoundTargetColumn, CancellationToken, CardinalityEstimate,
    ColumnStatistics, Diagnostic, DirectContext, DirectIndexDefinition, DirectRow, ExecutionBudget,
    ExecutionError, ExecutionMode, IndexEvidence, LogicalPlan, Parameters, PhysicalPlan,
    PlanningError, QueryResult, ScalarValue, StatisticsError, StatisticsProvider, TableStatistics,
};
use coheryn_storage::{CreateOptions, DatabaseFile, StorageError};
use coheryn_table::{TransactionalHeap, TransactionalHeapError};
use coheryn_types::RowId;
use coheryn_wal::{RecordType, Wal, WalError, WalOptions};
use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::ffi::OsString;
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use crate::admin::{
    AnalyzeReport, DeepIntegrityReport, ReindexReport, RuntimeVacuumReport, TableVacuumReport,
    VacuumOptions,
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

    /// Parses, binds, logically plans, and selects physical execution for SQL.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeError`] for lexical, grammar, catalog, name, or type failures.
    pub fn prepare_physical(&self, sql: &str) -> Result<PhysicalPlan, RuntimeError> {
        self.prepare_physical_with_statistics(sql, self)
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
        let mut next = current.clone();
        let index_ids: Vec<_> = next
            .indexes
            .iter()
            .filter(|index| index.table_id == table_id)
            .map(|index| index.object_id)
            .collect();
        next.tables.retain(|table| table.object_id != table_id);
        next.statistics
            .retain(|statistics| statistics.table_id != table_id);
        next.indexes.retain(|index| index.table_id != table_id);
        next.objects.retain(|object| {
            object.object_id != table_id && !index_ids.contains(&object.object_id)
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
        self.pool.flush_all()?;
        let mut next = catalog_state.clone().unwrap_or_else(empty_catalog);
        let mut objects: Vec<_> = std::mem::take(&mut next.objects)
            .into_iter()
            .filter(|object| !matches!(object.kind, ObjectKind::Table | ObjectKind::Index))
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
    pub fn deep_integrity_check(&self) -> Result<DeepIntegrityReport, RuntimeError> {
        let _serial = self.lock_catalog_serial()?;
        let catalog = self.lock_catalog()?.clone().unwrap_or_else(empty_catalog);
        catalog.validate()?;
        let allocation = self.pool.allocation_snapshot()?;
        for page_number in 0..allocation.page_count {
            drop(self.pool.pin(PageId(page_number))?);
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
    }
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
    /// Requested table name is absent from the current catalog.
    TableNotFound(String),
    /// Requested column is absent from its table.
    ColumnNotFound(String),
    /// Requested index name is absent from the current catalog.
    IndexNotFound(String),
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
            Self::TableNotFound(name) => write!(formatter, "table '{name}' does not exist"),
            Self::ColumnNotFound(name) => write!(formatter, "column '{name}' does not exist"),
            Self::IndexNotFound(name) => write!(formatter, "index '{name}' does not exist"),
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
            Self::Sql(source) => Some(source),
            Self::Planning(source) => Some(source),
            Self::Statistics(source) => Some(source),
            Self::Execution(source) => Some(source),
            Self::TableNotFound(_)
            | Self::ColumnNotFound(_)
            | Self::IndexNotFound(_)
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
        physicalize, physicalize_with_statistics, CardinalityEstimate, JoinMethod, LogicalOperator,
        PhysicalOperator, StatisticsProvider, TableStatistics,
    };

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
        let direct = runtime
            .execute(
                &plan,
                reader.snapshot,
                &Parameters::default(),
                &cancellation,
            )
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
