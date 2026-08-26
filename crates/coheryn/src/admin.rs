use coheryn_maintenance::MaintenanceReport;
use coheryn_page::PageId;
use coheryn_sql::TableStatistics;
use coheryn_table::VacuumReport;

/// Bounds and durability policy for one governed logical/physical vacuum pass.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct VacuumOptions {
    /// Maximum heap pages scanned in each table.
    pub pages_per_table: usize,
    /// Maximum allocated pages considered for global reclamation afterward.
    pub reclamation_page_budget: usize,
    /// Whether the concluding clean checkpoint recycles the WAL prefix.
    pub recycle_wal: bool,
}

impl Default for VacuumOptions {
    fn default() -> Self {
        Self {
            pages_per_table: 128,
            reclamation_page_budget: 128,
            recycle_wal: true,
        }
    }
}

/// Per-table counts from one governed vacuum pass.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TableVacuumReport {
    /// Stable table name.
    pub table_name: String,
    /// Heap and row-directory reclamation counts.
    pub heap: VacuumReport,
    /// Obsolete versions removed from this table's secondary indexes.
    pub index_entries_reclaimed: usize,
}

/// Result of vacuuming all catalog tables and publishing refreshed ownership.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RuntimeVacuumReport {
    /// Stable per-table reports in catalog object order.
    pub tables: Vec<TableVacuumReport>,
    /// Clean checkpoint, optional WAL recycling, and global reclamation result.
    pub maintenance: MaintenanceReport,
}

/// Statistics collected from one transactionally consistent database snapshot.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AnalyzeReport {
    /// Exact table/schema statistics installed in the runtime planner cache.
    pub tables: Vec<TableStatistics>,
}

/// Result of rebuilding one secondary index and atomically switching its root.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ReindexReport {
    /// Stable index name.
    pub index_name: String,
    /// Previously published stable root.
    pub previous_root: PageId,
    /// Newly published stable root.
    pub new_root: PageId,
    /// Visible table rows inserted into the replacement tree.
    pub rows_indexed: u64,
}

/// Non-mutating validation summary for the currently open runtime.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DeepIntegrityReport {
    /// Allocated physical pages whose checksums and identities were validated.
    pub pages_checked: u64,
    /// Catalog tables whose heap/directory graphs were validated.
    pub tables_checked: usize,
    /// Secondary indexes whose complete B+Tree graphs were validated.
    pub indexes_checked: usize,
    /// Visible index entries cross-checked against their heap rows.
    pub index_entries_checked: u64,
    /// Published database checkpoint found in the UUID-bound WAL.
    pub checkpoint_lsn: u64,
    /// Allocated pages not named by the current catalog or free-space snapshot.
    ///
    /// Copy-on-write and failed builds may leave these safe candidates until
    /// the next governed maintenance pass.
    pub reclaimable_orphan_pages: usize,
}
