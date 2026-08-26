use coheryn_catalog::{ColumnId, ObjectId};
use std::collections::HashSet;
use std::error::Error;
use std::fmt;

/// Cardinality known from statistics or conservatively unknown.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CardinalityEstimate {
    /// No trustworthy estimate is available.
    Unknown,
    /// Estimated row count, including zero.
    Known(u64),
}

impl CardinalityEstimate {
    /// Returns the known estimate, when available.
    pub const fn known(self) -> Option<u64> {
        match self {
            Self::Unknown => None,
            Self::Known(value) => Some(value),
        }
    }
}

/// Conservative statistics for one schema-versioned column.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ColumnStatistics {
    /// Stable catalog column identity.
    pub column_id: ColumnId,
    /// Estimated SQL NULL count.
    pub null_count: CardinalityEstimate,
    /// Estimated distinct non-NULL value count.
    pub distinct_count: CardinalityEstimate,
}

/// Conservative statistics for one exact table schema version.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TableStatistics {
    /// Stable table identity.
    pub table_id: ObjectId,
    /// Schema version used when statistics were collected.
    pub schema_version: u32,
    /// Estimated visible row count.
    pub row_count: CardinalityEstimate,
    /// Estimated average encoded row width in bytes.
    pub average_row_bytes: Option<u64>,
    /// Optional per-column estimates.
    pub columns: Vec<ColumnStatistics>,
}

/// Runtime-validated evidence for one executable secondary-index access path.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct IndexEvidence {
    /// Stable index object identity.
    pub index_id: ObjectId,
    /// Exact owning table identity.
    pub table_id: ObjectId,
    /// Schema version against which the key column was resolved.
    pub schema_version: u32,
    /// Stable single key-column identity.
    pub column_id: ColumnId,
    /// Whether at most one non-NULL row can match a key.
    pub unique: bool,
}

impl TableStatistics {
    /// Validates internal bounds before the optimizer consumes estimates.
    ///
    /// # Errors
    ///
    /// Returns [`StatisticsError`] for a zero schema version/row width,
    /// duplicate columns, or column counts exceeding known table bounds.
    pub fn validate(&self) -> Result<(), StatisticsError> {
        if self.schema_version == 0 {
            return Err(StatisticsError::InvalidSchemaVersion);
        }
        if self.average_row_bytes == Some(0) {
            return Err(StatisticsError::ZeroAverageRowWidth);
        }
        let mut columns = HashSet::new();
        for column in &self.columns {
            if !columns.insert(column.column_id) {
                return Err(StatisticsError::DuplicateColumn(column.column_id));
            }
            if let Some(rows) = self.row_count.known() {
                if column.null_count.known().is_some_and(|count| count > rows) {
                    return Err(StatisticsError::ColumnCountExceedsRows(column.column_id));
                }
                let non_null = rows.saturating_sub(column.null_count.known().unwrap_or(0));
                if column
                    .distinct_count
                    .known()
                    .is_some_and(|count| count > non_null)
                {
                    return Err(StatisticsError::ColumnCountExceedsRows(column.column_id));
                }
            }
        }
        Ok(())
    }
}

/// Read-only statistics authority used during physical planning.
pub trait StatisticsProvider {
    /// Returns statistics only for the requested exact schema version.
    fn table_statistics(&self, table_id: ObjectId, schema_version: u32) -> Option<TableStatistics>;

    /// Returns a live executable index for the exact table schema and column.
    fn index_for_column(
        &self,
        _table_id: ObjectId,
        _schema_version: u32,
        _column_id: ColumnId,
    ) -> Option<IndexEvidence> {
        None
    }
}

/// Provider used when no collected statistics exist.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoStatistics;

impl StatisticsProvider for NoStatistics {
    fn table_statistics(
        &self,
        _table_id: ObjectId,
        _schema_version: u32,
    ) -> Option<TableStatistics> {
        None
    }
}

/// Invalid optimizer statistics.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum StatisticsError {
    /// Schema version zero is reserved and cannot scope statistics.
    InvalidSchemaVersion,
    /// A known average encoded row width must be nonzero.
    ZeroAverageRowWidth,
    /// One column appears more than once.
    DuplicateColumn(ColumnId),
    /// A NULL/distinct estimate exceeds the known table bound.
    ColumnCountExceedsRows(ColumnId),
    /// Provider returned statistics for a different table/schema key.
    WrongStatisticsIdentity,
}

impl fmt::Display for StatisticsError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSchemaVersion => write!(formatter, "statistics schema version is zero"),
            Self::ZeroAverageRowWidth => write!(formatter, "average row width is zero"),
            Self::DuplicateColumn(column) => {
                write!(
                    formatter,
                    "duplicate statistics for column {}",
                    column.get()
                )
            }
            Self::ColumnCountExceedsRows(column) => write!(
                formatter,
                "statistics for column {} exceed the table row bound",
                column.get()
            ),
            Self::WrongStatisticsIdentity => {
                write!(
                    formatter,
                    "statistics provider returned the wrong table schema"
                )
            }
        }
    }
}

impl Error for StatisticsError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_impossible_column_counts_and_duplicate_columns() {
        let column_id = ColumnId::new(1).unwrap();
        let mut statistics = TableStatistics {
            table_id: ObjectId::new(1).unwrap(),
            schema_version: 1,
            row_count: CardinalityEstimate::Known(4),
            average_row_bytes: Some(16),
            columns: vec![ColumnStatistics {
                column_id,
                null_count: CardinalityEstimate::Known(1),
                distinct_count: CardinalityEstimate::Known(4),
            }],
        };
        assert_eq!(
            statistics.validate(),
            Err(StatisticsError::ColumnCountExceedsRows(column_id))
        );
        statistics.columns[0].distinct_count = CardinalityEstimate::Known(3);
        statistics.columns.push(statistics.columns[0].clone());
        assert_eq!(
            statistics.validate(),
            Err(StatisticsError::DuplicateColumn(column_id))
        );
    }
}
