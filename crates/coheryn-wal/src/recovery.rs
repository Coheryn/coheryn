use crate::record::{
    get_u64, CheckpointSnapshot, Lsn, RecordError, RecordType, TransactionId, WalRecord,
};
use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::fmt;

/// Transaction status discovered during the recovery analysis pass.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TransactionRecoveryState {
    /// Transaction has no terminal record and must be undone.
    Active {
        /// Latest record in its transaction chain.
        last_lsn: Lsn,
    },
    /// Transaction reached a commit record.
    Committed {
        /// Commit record position.
        commit_lsn: Lsn,
    },
    /// Transaction reached abort completion.
    Aborted {
        /// Abort record position.
        abort_lsn: Lsn,
    },
}

/// Recovery analysis derived from a validated WAL scan.
pub struct RecoveryAnalysis<'a> {
    records: &'a [WalRecord],
    by_lsn: HashMap<Lsn, &'a WalRecord>,
    transactions: HashMap<TransactionId, TransactionRecoveryState>,
    redo_start: Option<Lsn>,
}

impl<'a> RecoveryAnalysis<'a> {
    /// Performs the ARIES-style analysis pass over a complete validated prefix.
    ///
    /// # Errors
    ///
    /// Returns [`RecoveryError`] for duplicate/out-of-order LSNs, invalid
    /// transaction transitions, broken previous-LSN chains, or bad checkpoints.
    pub fn analyze(records: &'a [WalRecord]) -> Result<Self, RecoveryError> {
        let mut by_lsn = HashMap::with_capacity(records.len());
        let mut transactions = HashMap::new();
        let mut last_seen = None;
        let mut redo_start: Option<Lsn> = None;
        for record in records {
            if last_seen.is_some_and(|last| last >= record.lsn) {
                return Err(RecoveryError::OutOfOrderLsn(record.lsn));
            }
            last_seen = Some(record.lsn);
            if by_lsn.insert(record.lsn, record).is_some() {
                return Err(RecoveryError::DuplicateLsn(record.lsn));
            }
            match record.record_type {
                RecordType::Begin => {
                    if record.previous_lsn.is_some()
                        || transactions
                            .insert(
                                record.transaction_id,
                                TransactionRecoveryState::Active {
                                    last_lsn: record.lsn,
                                },
                            )
                            .is_some()
                    {
                        return Err(RecoveryError::InvalidTransaction(record.transaction_id));
                    }
                }
                RecordType::Insert
                | RecordType::Update
                | RecordType::Delete
                | RecordType::Compensation => {
                    require_previous(&transactions, record)?;
                    transactions.insert(
                        record.transaction_id,
                        TransactionRecoveryState::Active {
                            last_lsn: record.lsn,
                        },
                    );
                    redo_start = Some(redo_start.map_or(record.lsn, |start| start.min(record.lsn)));
                }
                RecordType::Commit => {
                    require_previous(&transactions, record)?;
                    transactions.insert(
                        record.transaction_id,
                        TransactionRecoveryState::Committed {
                            commit_lsn: record.lsn,
                        },
                    );
                }
                RecordType::Abort => {
                    require_previous(&transactions, record)?;
                    transactions.insert(
                        record.transaction_id,
                        TransactionRecoveryState::Aborted {
                            abort_lsn: record.lsn,
                        },
                    );
                }
                RecordType::Checkpoint => {
                    if record.transaction_id != TransactionId(0)
                        || record.previous_lsn.is_some()
                        || record.page_id.is_some()
                    {
                        return Err(RecoveryError::InvalidTransaction(record.transaction_id));
                    }
                    let checkpoint = CheckpointSnapshot::decode(&record.payload)?;
                    if let Some(checkpoint_start) = checkpoint
                        .dirty_pages
                        .iter()
                        .map(|page| page.recovery_lsn)
                        .min()
                    {
                        redo_start = Some(
                            redo_start
                                .map_or(checkpoint_start, |start| start.min(checkpoint_start)),
                        );
                    }
                }
            }
        }
        Ok(Self {
            records,
            by_lsn,
            transactions,
            redo_start,
        })
    }

    /// Earliest LSN required by the redo pass.
    pub fn redo_start(&self) -> Option<Lsn> {
        self.redo_start
    }

    /// Returns redoable page records in log order from the recovery boundary.
    pub fn redo_records(&self) -> Vec<&'a WalRecord> {
        let Some(start) = self.redo_start else {
            return Vec::new();
        };
        self.records
            .iter()
            .filter(|record| {
                record.lsn >= start
                    && matches!(
                        record.record_type,
                        RecordType::Insert
                            | RecordType::Update
                            | RecordType::Delete
                            | RecordType::Compensation
                    )
            })
            .collect()
    }

    /// Returns active loser transactions in deterministic transaction-ID order.
    pub fn loser_transactions(&self) -> Vec<TransactionId> {
        let mut losers: Vec<_> = self
            .transactions
            .iter()
            .filter_map(|(transaction_id, state)| {
                matches!(state, TransactionRecoveryState::Active { .. }).then_some(*transaction_id)
            })
            .collect();
        losers.sort_unstable();
        losers
    }

    /// Returns undoable records for one loser in reverse transaction-chain order.
    ///
    /// Compensation records are not undone; their encoded `undo_next_lsn`
    /// determines where traversal resumes.
    ///
    /// # Errors
    ///
    /// Returns [`RecoveryError`] when the transaction is not a loser or its
    /// chain is missing, cyclic, cross-transaction, or malformed.
    pub fn undo_records(
        &self,
        transaction_id: TransactionId,
    ) -> Result<Vec<&'a WalRecord>, RecoveryError> {
        let mut cursor = match self.transactions.get(&transaction_id) {
            Some(TransactionRecoveryState::Active { last_lsn }) => Some(*last_lsn),
            _ => return Err(RecoveryError::NotLoser(transaction_id)),
        };
        let mut visited = HashSet::new();
        let mut undo = Vec::new();
        while let Some(lsn) = cursor {
            if !visited.insert(lsn) {
                return Err(RecoveryError::CyclicChain(transaction_id));
            }
            let record = self
                .by_lsn
                .get(&lsn)
                .copied()
                .ok_or(RecoveryError::MissingLsn(lsn))?;
            if record.transaction_id != transaction_id {
                return Err(RecoveryError::CrossTransactionChain(transaction_id));
            }
            cursor = match record.record_type {
                RecordType::Insert | RecordType::Update | RecordType::Delete => {
                    undo.push(record);
                    record.previous_lsn
                }
                RecordType::Compensation => {
                    if record.payload.len() < 8 {
                        return Err(RecoveryError::InvalidCompensation(record.lsn));
                    }
                    match get_u64(&record.payload, 0) {
                        u64::MAX => None,
                        value => Some(Lsn(value)),
                    }
                }
                RecordType::Begin => None,
                _ => return Err(RecoveryError::InvalidTransaction(transaction_id)),
            };
        }
        Ok(undo)
    }

    /// Returns the analyzed state for one transaction.
    pub fn transaction_state(
        &self,
        transaction_id: TransactionId,
    ) -> Option<TransactionRecoveryState> {
        self.transactions.get(&transaction_id).copied()
    }
}

fn require_previous(
    transactions: &HashMap<TransactionId, TransactionRecoveryState>,
    record: &WalRecord,
) -> Result<(), RecoveryError> {
    match transactions.get(&record.transaction_id) {
        Some(TransactionRecoveryState::Active { last_lsn })
            if record.previous_lsn == Some(*last_lsn) =>
        {
            Ok(())
        }
        _ => Err(RecoveryError::InvalidTransaction(record.transaction_id)),
    }
}

/// WAL recovery-analysis failure.
#[derive(Debug)]
pub enum RecoveryError {
    /// LSN appears more than once.
    DuplicateLsn(Lsn),
    /// LSN order is not strictly increasing.
    OutOfOrderLsn(Lsn),
    /// Transaction state or previous-LSN transition is invalid.
    InvalidTransaction(TransactionId),
    /// Undo was requested for a committed, aborted, or unknown transaction.
    NotLoser(TransactionId),
    /// Previous-LSN target is absent.
    MissingLsn(Lsn),
    /// Transaction chain contains a cycle.
    CyclicChain(TransactionId),
    /// Previous-LSN target belongs to another transaction.
    CrossTransactionChain(TransactionId),
    /// Compensation record lacks its undo successor.
    InvalidCompensation(Lsn),
    /// Checkpoint payload is malformed.
    Record(RecordError),
}

impl fmt::Display for RecoveryError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DuplicateLsn(lsn) => write!(formatter, "duplicate recovery LSN {}", lsn.0),
            Self::OutOfOrderLsn(lsn) => write!(formatter, "out-of-order recovery LSN {}", lsn.0),
            Self::InvalidTransaction(tx) => {
                write!(formatter, "invalid recovery state for transaction {}", tx.0)
            }
            Self::NotLoser(tx) => write!(formatter, "transaction {} is not an active loser", tx.0),
            Self::MissingLsn(lsn) => write!(
                formatter,
                "transaction chain references missing LSN {}",
                lsn.0
            ),
            Self::CyclicChain(tx) => {
                write!(formatter, "transaction {} has a cyclic WAL chain", tx.0)
            }
            Self::CrossTransactionChain(tx) => write!(
                formatter,
                "transaction {} WAL chain crosses transactions",
                tx.0
            ),
            Self::InvalidCompensation(lsn) => {
                write!(formatter, "invalid compensation record at LSN {}", lsn.0)
            }
            Self::Record(source) => source.fmt(formatter),
        }
    }
}

impl Error for RecoveryError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Record(source) => Some(source),
            _ => None,
        }
    }
}

impl From<RecordError> for RecoveryError {
    fn from(value: RecordError) -> Self {
        Self::Record(value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(lsn: u64, tx: u64, previous: Option<u64>, kind: RecordType) -> WalRecord {
        WalRecord {
            lsn: Lsn(lsn),
            transaction_id: TransactionId(tx),
            previous_lsn: previous.map(Lsn),
            page_id: matches!(kind, RecordType::Update).then_some(7),
            record_type: kind,
            flags: 0,
            payload: Vec::new(),
        }
    }

    #[test]
    fn analysis_separates_winners_and_losers_and_orders_undo() {
        let records = vec![
            record(0, 1, None, RecordType::Begin),
            record(64, 2, None, RecordType::Begin),
            record(128, 1, Some(0), RecordType::Update),
            record(192, 2, Some(64), RecordType::Update),
            record(256, 1, Some(128), RecordType::Commit),
            record(320, 2, Some(192), RecordType::Update),
        ];
        let analysis = RecoveryAnalysis::analyze(&records).unwrap();
        assert_eq!(analysis.loser_transactions(), vec![TransactionId(2)]);
        assert!(matches!(
            analysis.transaction_state(TransactionId(1)),
            Some(TransactionRecoveryState::Committed { .. })
        ));
        let undo: Vec<_> = analysis
            .undo_records(TransactionId(2))
            .unwrap()
            .into_iter()
            .map(|record| record.lsn)
            .collect();
        assert_eq!(undo, vec![Lsn(320), Lsn(192)]);
        assert_eq!(analysis.redo_records().len(), 3);
    }
}
