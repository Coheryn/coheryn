use coheryn_page::{page_payload, replace_page_payload, set_page_lsn, validate_page, PageId};
use coheryn_storage::{PageStore, StorageError};
use coheryn_wal::{
    Lsn, PageDelta, RecordError, RecordType, RecoveryAnalysis, RecoveryError, Wal, WalError,
    WalRecord,
};
use std::error::Error;
use std::fmt;

/// Counts produced by one completed recovery execution.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct RecoveryReport {
    /// Page changes applied during repeat-history redo.
    pub redo_applied: u64,
    /// Redo records skipped because the page LSN was already current.
    pub redo_skipped: u64,
    /// Loser changes undone with compensation records.
    pub undo_applied: u64,
    /// Loser transactions completed with durable abort records.
    pub losers_aborted: u64,
}

/// Executes repeat-history redo followed by compensation-logged loser undo.
///
/// Each compensation record is flushed before its page is written, preserving
/// write-ahead ordering during recovery.
///
/// # Errors
///
/// Returns [`RecoveryExecutionError`] for malformed analysis/deltas, page
/// bounds or integrity failures, WAL failures, or page-store I/O.
pub fn execute_recovery<S: PageStore>(
    store: &mut S,
    wal: &mut Wal,
) -> Result<RecoveryReport, RecoveryExecutionError> {
    let records = wal.records().to_vec();
    let analysis = RecoveryAnalysis::analyze(&records)?;
    let mut report = RecoveryReport::default();

    for record in analysis.redo_records() {
        let delta = record_delta(record)?;
        let page_id = required_page(record)?;
        if apply_bytes(store, page_id, delta.offset, &delta.redo, record.lsn)? {
            report.redo_applied += 1;
        } else {
            report.redo_skipped += 1;
        }
    }

    let losers = analysis.loser_transactions();
    let mut undo = Vec::new();
    for transaction_id in &losers {
        undo.extend(analysis.undo_records(*transaction_id)?.into_iter().cloned());
    }
    undo.sort_unstable_by_key(|record| std::cmp::Reverse(record.lsn));

    for record in undo {
        let delta = PageDelta::decode(&record.payload)?;
        let page_id = required_page(&record)?;
        let compensation_delta = PageDelta {
            offset: delta.offset,
            redo: delta.undo.clone(),
            undo: Vec::new(),
        };
        let compensation_lsn = wal.append_compensation(
            record.transaction_id,
            page_id.0,
            record.previous_lsn,
            &compensation_delta,
        )?;
        wal.flush()?;
        apply_bytes(store, page_id, delta.offset, &delta.undo, compensation_lsn)?;
        report.undo_applied += 1;
    }

    for transaction_id in losers {
        wal.abort_transaction(transaction_id)?;
        report.losers_aborted += 1;
    }
    if report.losers_aborted > 0 {
        wal.flush()?;
    }
    store.sync_pages()?;
    Ok(report)
}

fn record_delta(record: &WalRecord) -> Result<PageDelta, RecoveryExecutionError> {
    match record.record_type {
        RecordType::Insert | RecordType::Update | RecordType::Delete => {
            Ok(PageDelta::decode(&record.payload)?)
        }
        RecordType::Compensation => {
            let payload = record
                .payload
                .get(8..)
                .ok_or(RecoveryExecutionError::InvalidCompensation(record.lsn))?;
            Ok(PageDelta::decode(payload)?)
        }
        _ => Err(RecoveryExecutionError::NotPageRecord(record.lsn)),
    }
}

fn required_page(record: &WalRecord) -> Result<PageId, RecoveryExecutionError> {
    record
        .page_id
        .map(PageId)
        .ok_or(RecoveryExecutionError::MissingPage(record.lsn))
}

fn apply_bytes<S: PageStore>(
    store: &mut S,
    page_id: PageId,
    offset: u32,
    bytes: &[u8],
    applied_lsn: Lsn,
) -> Result<bool, RecoveryExecutionError> {
    let mut page = store.read_page(page_id)?;
    let header = validate_page(&page, Some(page_id))?;
    if header.page_lsn >= applied_lsn.0 {
        return Ok(false);
    }
    let mut payload = page_payload(&page)?.to_vec();
    let start = usize::try_from(offset)
        .map_err(|_| RecoveryExecutionError::DeltaOutOfBounds(applied_lsn))?;
    let end = start
        .checked_add(bytes.len())
        .ok_or(RecoveryExecutionError::DeltaOutOfBounds(applied_lsn))?;
    payload
        .get_mut(start..end)
        .ok_or(RecoveryExecutionError::DeltaOutOfBounds(applied_lsn))?
        .copy_from_slice(bytes);
    replace_page_payload(&mut page, &payload)?;
    set_page_lsn(&mut page, applied_lsn.0)?;
    store.write_page(page_id, &page)?;
    Ok(true)
}

/// Recovery page-application failure.
#[derive(Debug)]
pub enum RecoveryExecutionError {
    /// Recovery analysis failed.
    Analysis(RecoveryError),
    /// WAL operation failed.
    Wal(WalError),
    /// WAL record/delta decoding failed.
    Record(RecordError),
    /// Page-store operation failed.
    Storage(StorageError),
    /// Physical page validation or mutation failed.
    Page(coheryn_page::PageError),
    /// Page-changing record lacks a physical page ID.
    MissingPage(Lsn),
    /// Compensation payload lacks its undo successor.
    InvalidCompensation(Lsn),
    /// Recovery attempted to apply a non-page record.
    NotPageRecord(Lsn),
    /// Delta range is outside the physical page payload.
    DeltaOutOfBounds(Lsn),
}

impl fmt::Display for RecoveryExecutionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Analysis(source) => source.fmt(formatter),
            Self::Wal(source) => source.fmt(formatter),
            Self::Record(source) => source.fmt(formatter),
            Self::Storage(source) => source.fmt(formatter),
            Self::Page(source) => source.fmt(formatter),
            Self::MissingPage(lsn) => write!(formatter, "WAL record at {} has no page", lsn.0),
            Self::InvalidCompensation(lsn) => {
                write!(formatter, "invalid compensation at LSN {}", lsn.0)
            }
            Self::NotPageRecord(lsn) => {
                write!(formatter, "WAL record at {} is not a page change", lsn.0)
            }
            Self::DeltaOutOfBounds(lsn) => {
                write!(formatter, "WAL delta at {} is outside its page", lsn.0)
            }
        }
    }
}

impl Error for RecoveryExecutionError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Analysis(source) => Some(source),
            Self::Wal(source) => Some(source),
            Self::Record(source) => Some(source),
            Self::Storage(source) => Some(source),
            Self::Page(source) => Some(source),
            _ => None,
        }
    }
}

impl From<RecoveryError> for RecoveryExecutionError {
    fn from(value: RecoveryError) -> Self {
        Self::Analysis(value)
    }
}
impl From<WalError> for RecoveryExecutionError {
    fn from(value: WalError) -> Self {
        Self::Wal(value)
    }
}
impl From<RecordError> for RecoveryExecutionError {
    fn from(value: RecordError) -> Self {
        Self::Record(value)
    }
}
impl From<StorageError> for RecoveryExecutionError {
    fn from(value: StorageError) -> Self {
        Self::Storage(value)
    }
}
impl From<coheryn_page::PageError> for RecoveryExecutionError {
    fn from(value: coheryn_page::PageError) -> Self {
        Self::Page(value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use coheryn_page::{encode_page, page_payload, PageHeader, PageType};
    use coheryn_storage::{CreateOptions, DatabaseFile};
    use coheryn_wal::{TransactionId, WalOptions};
    use tempfile::tempdir;

    fn setup_page(store: &mut DatabaseFile, payload: &[u8]) -> PageId {
        let page_id = store.allocate_page(PageType::Catalog).unwrap();
        let page = encode_page(
            store.page_size(),
            PageHeader::new(PageType::Catalog, page_id, 0, 0, 0, 0),
            payload,
        )
        .unwrap();
        store.write_page(page_id, &page).unwrap();
        store.sync_pages().unwrap();
        page_id
    }

    #[test]
    fn recovery_replays_committed_change() {
        let directory = tempdir().unwrap();
        let mut store =
            DatabaseFile::create(directory.path().join("redo.coh"), CreateOptions::default())
                .unwrap();
        let page_id = setup_page(&mut store, b"old");
        let mut wal = Wal::create(
            directory.path().join("redo.coh-wal"),
            store.metadata().database_uuid,
            WalOptions::default(),
        )
        .unwrap();
        wal.begin_transaction(TransactionId(1)).unwrap();
        wal.append_page_delta(
            TransactionId(1),
            page_id.0,
            RecordType::Update,
            &PageDelta {
                offset: 0,
                redo: b"new".to_vec(),
                undo: b"old".to_vec(),
            },
        )
        .unwrap();
        wal.commit_transaction_with_sequence(TransactionId(1), 1)
            .unwrap();
        wal.flush().unwrap();

        let report = execute_recovery(&mut store, &mut wal).unwrap();
        assert_eq!(report.redo_applied, 1);
        assert_eq!(
            page_payload(&store.read_page(page_id).unwrap()).unwrap(),
            b"new"
        );
    }

    #[test]
    fn recovery_undoes_loser_with_durable_compensation() {
        let directory = tempdir().unwrap();
        let mut store =
            DatabaseFile::create(directory.path().join("undo.coh"), CreateOptions::default())
                .unwrap();
        let page_id = setup_page(&mut store, b"old");
        let mut wal = Wal::create(
            directory.path().join("undo.coh-wal"),
            store.metadata().database_uuid,
            WalOptions::default(),
        )
        .unwrap();
        wal.begin_transaction(TransactionId(7)).unwrap();
        wal.append_page_delta(
            TransactionId(7),
            page_id.0,
            RecordType::Update,
            &PageDelta {
                offset: 0,
                redo: b"new".to_vec(),
                undo: b"old".to_vec(),
            },
        )
        .unwrap();
        wal.flush().unwrap();

        let report = execute_recovery(&mut store, &mut wal).unwrap();
        assert_eq!(report.redo_applied, 1);
        assert_eq!(report.undo_applied, 1);
        assert_eq!(report.losers_aborted, 1);
        assert_eq!(
            page_payload(&store.read_page(page_id).unwrap()).unwrap(),
            b"old"
        );
        assert!(wal
            .records()
            .iter()
            .any(|record| record.record_type == RecordType::Compensation));

        let repeated = execute_recovery(&mut store, &mut wal).unwrap();
        assert_eq!(repeated.redo_applied, 0);
        assert_eq!(repeated.redo_skipped, 2);
        assert_eq!(repeated.undo_applied, 0);
        assert_eq!(repeated.losers_aborted, 0);
        assert_eq!(
            page_payload(&store.read_page(page_id).unwrap()).unwrap(),
            b"old"
        );
    }
}
