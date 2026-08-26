use super::{validate_objects, CatalogError, ObjectId, ObjectKind, OwnedObject};
use coheryn_page::PageId;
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
#[repr(u16)]
pub enum LogicalType {
    /// Boolean value.
    Boolean = 1,
    /// Signed 64-bit integer.
    Int64 = 2,
    /// Unsigned 64-bit integer.
    UInt64 = 3,
    /// IEEE-754 binary64 value.
    Float64 = 4,
    /// UTF-8 text value.
    Text = 5,
    /// Arbitrary bytes.
    Blob = 6,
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
        let max_object_id = self
            .objects
            .iter()
            .map(|object| object.object_id.get())
            .max()
            .unwrap_or(0);
        if self.next_object_id <= max_object_id || self.next_column_id <= max_column_id {
            return Err(CatalogError::InvalidDescriptor(
                "catalog watermark was reused",
            ));
        }
        let relational_owners = self
            .objects
            .iter()
            .filter(|owner| matches!(owner.kind, ObjectKind::Table | ObjectKind::Index))
            .count();
        if relational_owners != self.tables.len() + self.indexes.len() {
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
}
