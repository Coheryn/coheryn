use coheryn_page::PageId;
use coheryn_types::RowId;
use coheryn_wal::{
    CheckpointSnapshot, Lsn, PageDelta, RecordType, TransactionId, TransactionOutcome, Wal,
    WalError,
};
use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::fmt;
use std::sync::{Arc, Mutex, MutexGuard};

/// Total order assigned only to committed transactions.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct CommitSequence(pub u64);

/// Transaction isolation contract.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum IsolationLevel {
    /// First-updater-wins snapshot isolation.
    Snapshot,
    /// Snapshot isolation plus conservative read/write validation at commit.
    Serializable,
}

/// Immutable transaction visibility boundary.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Snapshot {
    /// Owning transaction, whose own versions are visible.
    pub transaction_id: TransactionId,
    /// Greatest commit sequence visible to the snapshot.
    pub visible_through: CommitSequence,
}

/// Lightweight transaction capability passed to engine operations.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Transaction {
    /// Stable transaction identity.
    pub id: TransactionId,
    /// Visibility snapshot captured at begin.
    pub snapshot: Snapshot,
    /// Isolation validation policy.
    pub isolation: IsolationLevel,
}

/// Externally reportable transaction state.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TransactionStatus {
    /// Accepting reads and writes.
    Active,
    /// A statement failed and the transaction must be aborted.
    Failed,
    /// Commit WAL exists but its flush or publication is incomplete.
    Committing,
    /// Commit is durable and visible at this sequence.
    Committed(CommitSequence),
    /// Abort completion is durable.
    Aborted,
}

/// Coordinates snapshots, conflicts, visibility, and WAL-backed commit state.
pub struct TransactionManager {
    wal: Arc<Mutex<Wal>>,
    state: Mutex<ManagerState>,
}

/// Exclusive clean-maintenance boundary that prevents new transaction starts.
pub struct CleanMaintenanceGuard<'a> {
    manager: &'a TransactionManager,
    state: MutexGuard<'a, ManagerState>,
}

impl CleanMaintenanceGuard<'_> {
    /// Writes and flushes the terminal outcome snapshot for this clean boundary.
    ///
    /// # Errors
    ///
    /// Returns [`TransactionError`] for WAL encoding, append, or synchronization failure.
    pub fn checkpoint_outcomes(&self) -> Result<Lsn, TransactionError> {
        let mut outcomes = Vec::with_capacity(self.state.transactions.len());
        for (transaction_id, entry) in &self.state.transactions {
            let commit_sequence = match entry.phase {
                Phase::Committed(sequence) => sequence.0,
                Phase::Aborted => 0,
                Phase::Active | Phase::Failed | Phase::Committing { .. } => {
                    unreachable!("guard is clean")
                }
            };
            outcomes.push(TransactionOutcome {
                transaction_id: *transaction_id,
                commit_sequence,
            });
        }
        outcomes.sort_unstable_by_key(|outcome| outcome.transaction_id);
        let snapshot = CheckpointSnapshot {
            transactions: Vec::new(),
            dirty_pages: Vec::new(),
            next_transaction_id: self.state.next_transaction_id,
            published_commit_sequence: self.state.published_through.0,
            outcomes,
        };
        let mut wal = self.manager.lock_wal()?;
        let lsn = wal.append_checkpoint(&snapshot)?;
        wal.flush()?;
        Ok(lsn)
    }
}

struct ManagerState {
    next_transaction_id: u64,
    next_commit_sequence: u64,
    published_through: CommitSequence,
    transactions: HashMap<TransactionId, TransactionEntry>,
    write_owners: HashMap<RowId, TransactionId>,
    page_write_owners: HashMap<PageId, TransactionId>,
    last_writer: HashMap<RowId, CommitSequence>,
    last_reader: HashMap<RowId, CommitSequence>,
}

struct TransactionEntry {
    transaction: Transaction,
    phase: Phase,
    reads: HashSet<RowId>,
    writes: HashSet<RowId>,
    page_writes: HashSet<PageId>,
}

#[derive(Clone, Copy)]
enum Phase {
    Active,
    Failed,
    Committing {
        sequence: CommitSequence,
        commit_lsn: Lsn,
    },
    Committed(CommitSequence),
    Aborted,
}

impl TransactionManager {
    /// Restores transaction identity and visibility state from a recovered WAL.
    ///
    /// Recovery must first complete every loser transaction. Commit sequences
    /// must be unique and contiguous so snapshots represent a published prefix.
    ///
    /// # Errors
    ///
    /// Returns [`TransactionError`] for incomplete recovery, malformed commit
    /// history, or a poisoned WAL lock.
    #[allow(clippy::too_many_lines)] // Recovery restoration is one ordered state-machine pass.
    pub fn new(wal: Arc<Mutex<Wal>>) -> Result<Self, TransactionError> {
        let records = wal
            .lock()
            .map_err(|_| TransactionError::Poisoned("write-ahead log"))?
            .records()
            .to_vec();
        let checkpoint = records
            .iter()
            .enumerate()
            .rev()
            .find_map(|(index, record)| {
                if record.record_type != RecordType::Checkpoint {
                    return None;
                }
                CheckpointSnapshot::decode(&record.payload)
                    .ok()
                    .filter(|snapshot| snapshot.transactions.is_empty())
                    .map(|snapshot| (index, snapshot))
            });
        let mut transactions = HashMap::new();
        let mut commit_sequences = HashSet::new();
        let mut greatest_transaction_id = 0_u64;
        let mut greatest_commit_sequence = 0_u64;
        let mut next_transaction_id = 1_u64;
        let mut published_through = CommitSequence(0);
        let start = if let Some((index, snapshot)) = checkpoint {
            next_transaction_id = snapshot.next_transaction_id;
            published_through = CommitSequence(snapshot.published_commit_sequence);
            greatest_commit_sequence = snapshot.published_commit_sequence;
            greatest_transaction_id = snapshot.next_transaction_id.saturating_sub(1);
            for outcome in snapshot.outcomes {
                if outcome.commit_sequence != 0
                    && !commit_sequences.insert(CommitSequence(outcome.commit_sequence))
                {
                    return Err(TransactionError::InvalidCheckpointOutcomes);
                }
                let phase = if outcome.commit_sequence == 0 {
                    Phase::Aborted
                } else {
                    Phase::Committed(CommitSequence(outcome.commit_sequence))
                };
                transactions.insert(
                    outcome.transaction_id,
                    TransactionEntry {
                        transaction: restored_transaction(outcome.transaction_id),
                        phase,
                        reads: HashSet::new(),
                        writes: HashSet::new(),
                        page_writes: HashSet::new(),
                    },
                );
            }
            index + 1
        } else {
            0
        };
        for record in records.into_iter().skip(start) {
            greatest_transaction_id = greatest_transaction_id.max(record.transaction_id.0);
            match record.record_type {
                RecordType::Begin => {
                    let transaction = Transaction {
                        id: record.transaction_id,
                        snapshot: Snapshot {
                            transaction_id: record.transaction_id,
                            visible_through: CommitSequence(0),
                        },
                        isolation: IsolationLevel::Snapshot,
                    };
                    transactions.insert(
                        record.transaction_id,
                        TransactionEntry {
                            transaction,
                            phase: Phase::Active,
                            reads: HashSet::new(),
                            writes: HashSet::new(),
                            page_writes: HashSet::new(),
                        },
                    );
                }
                RecordType::Commit => {
                    let bytes: [u8; 8] = record
                        .payload
                        .as_slice()
                        .try_into()
                        .map_err(|_| TransactionError::InvalidCommitSequence(record.lsn))?;
                    let sequence = CommitSequence(u64::from_le_bytes(bytes));
                    if sequence.0 == 0 || !commit_sequences.insert(sequence) {
                        return Err(TransactionError::InvalidCommitSequence(record.lsn));
                    }
                    greatest_commit_sequence = greatest_commit_sequence.max(sequence.0);
                    transactions
                        .get_mut(&record.transaction_id)
                        .ok_or(TransactionError::UnknownTransaction(record.transaction_id))?
                        .phase = Phase::Committed(sequence);
                }
                RecordType::Abort => {
                    transactions
                        .get_mut(&record.transaction_id)
                        .ok_or(TransactionError::UnknownTransaction(record.transaction_id))?
                        .phase = Phase::Aborted;
                }
                RecordType::Insert
                | RecordType::Update
                | RecordType::Delete
                | RecordType::Compensation
                | RecordType::Checkpoint => {}
            }
        }
        if let Some(transaction_id) = transactions.iter().find_map(|(transaction_id, entry)| {
            matches!(entry.phase, Phase::Active | Phase::Failed).then_some(*transaction_id)
        }) {
            return Err(TransactionError::RecoveryRequired(transaction_id));
        }
        let new_commit_count = transactions
            .values()
            .filter(|entry| {
                matches!(entry.phase, Phase::Committed(sequence) if sequence > published_through)
            })
            .count();
        if u64::try_from(new_commit_count).unwrap_or(u64::MAX)
            != greatest_commit_sequence.saturating_sub(published_through.0)
        {
            return Err(TransactionError::NonContiguousCommitSequences);
        }

        Ok(Self {
            wal,
            state: Mutex::new(ManagerState {
                next_transaction_id: next_transaction_id
                    .max(greatest_transaction_id.saturating_add(1))
                    .max(1),
                next_commit_sequence: greatest_commit_sequence.saturating_add(1).max(1),
                published_through: CommitSequence(greatest_commit_sequence),
                transactions,
                write_owners: HashMap::new(),
                page_write_owners: HashMap::new(),
                last_writer: HashMap::new(),
                last_reader: HashMap::new(),
            }),
        })
    }

    /// Writes a durable clean checkpoint containing every retained terminal outcome.
    ///
    /// The caller must flush all dirty data pages before publishing this LSN in
    /// the database superblock. Active or committing transactions make a clean
    /// recycling boundary unavailable.
    ///
    /// # Errors
    ///
    /// Returns [`TransactionError`] for active work, poisoned state, encoding,
    /// append, or WAL synchronization failure.
    pub fn checkpoint_outcomes(&self) -> Result<Lsn, TransactionError> {
        self.begin_clean_maintenance()?.checkpoint_outcomes()
    }

    /// Establishes a clean boundary and prevents new transaction starts.
    ///
    /// # Errors
    ///
    /// Returns [`TransactionError::ActiveTransactionsAtCheckpoint`] when any
    /// transaction is active or committing.
    pub fn begin_clean_maintenance(&self) -> Result<CleanMaintenanceGuard<'_>, TransactionError> {
        let state = self.lock_state()?;
        if state.transactions.values().any(|entry| {
            matches!(
                entry.phase,
                Phase::Active | Phase::Failed | Phase::Committing { .. }
            )
        }) {
            return Err(TransactionError::ActiveTransactionsAtCheckpoint);
        }
        Ok(CleanMaintenanceGuard {
            manager: self,
            state,
        })
    }

    /// Begins a WAL-backed transaction and captures its visibility boundary.
    ///
    /// # Errors
    ///
    /// Returns [`TransactionError`] when identity space is exhausted, state is
    /// poisoned, or the `BEGIN` record cannot be appended.
    pub fn begin(&self, isolation: IsolationLevel) -> Result<Transaction, TransactionError> {
        let mut state = self.lock_state()?;
        let id = TransactionId(state.next_transaction_id);
        state.next_transaction_id = state
            .next_transaction_id
            .checked_add(1)
            .ok_or(TransactionError::TransactionIdExhausted)?;
        let visible_through = state.published_through;
        self.lock_wal()?.begin_transaction(id)?;
        let transaction = Transaction {
            id,
            snapshot: Snapshot {
                transaction_id: id,
                visible_through,
            },
            isolation,
        };
        state.transactions.insert(
            id,
            TransactionEntry {
                transaction,
                phase: Phase::Active,
                reads: HashSet::new(),
                writes: HashSet::new(),
                page_writes: HashSet::new(),
            },
        );
        Ok(transaction)
    }

    /// Validates that a transaction capability is authentic and active.
    ///
    /// # Errors
    ///
    /// Returns [`TransactionError`] when the transaction is absent, forged,
    /// failed, committing, or terminal.
    pub fn validate_active(&self, transaction: Transaction) -> Result<(), TransactionError> {
        let state = self.lock_state()?;
        ensure_active(&state, transaction)
    }

    /// Records a logical row read for serializable validation.
    ///
    /// # Errors
    ///
    /// Returns [`TransactionError`] when the transaction is absent or inactive.
    pub fn record_read(
        &self,
        transaction: Transaction,
        row_id: RowId,
    ) -> Result<(), TransactionError> {
        let mut state = self.lock_state()?;
        let entry = active_entry_mut(&mut state, transaction)?;
        entry.reads.insert(row_id);
        Ok(())
    }

    /// Acquires first-updater-wins ownership for a logical row.
    ///
    /// # Errors
    ///
    /// Returns [`TransactionError::WriteConflict`] when another active writer
    /// owns the row or it was committed after this transaction's snapshot.
    pub fn acquire_write(
        &self,
        transaction: Transaction,
        row_id: RowId,
    ) -> Result<(), TransactionError> {
        let mut state = self.lock_state()?;
        ensure_active(&state, transaction)?;
        if let Some(owner) = state.write_owners.get(&row_id) {
            if *owner != transaction.id {
                return Err(TransactionError::WriteConflict(row_id));
            }
        }
        if state
            .last_writer
            .get(&row_id)
            .is_some_and(|sequence| *sequence > transaction.snapshot.visible_through)
        {
            return Err(TransactionError::WriteConflict(row_id));
        }
        state.write_owners.insert(row_id, transaction.id);
        state
            .transactions
            .get_mut(&transaction.id)
            .ok_or(TransactionError::UnknownTransaction(transaction.id))?
            .writes
            .insert(row_id);
        Ok(())
    }

    /// Acquires transaction-lifetime ownership of one physically updated page.
    ///
    /// This prevents loser undo from restoring an older page image over a
    /// later winner. Ownership is scoped per page, not globally.
    ///
    /// # Errors
    ///
    /// Returns [`TransactionError::PageWriteConflict`] when another active
    /// transaction owns the page.
    pub fn acquire_page_write(
        &self,
        transaction: Transaction,
        page_id: PageId,
    ) -> Result<(), TransactionError> {
        let mut state = self.lock_state()?;
        ensure_active(&state, transaction)?;
        if state
            .page_write_owners
            .get(&page_id)
            .is_some_and(|owner| *owner != transaction.id)
        {
            return Err(TransactionError::PageWriteConflict(page_id));
        }
        state.page_write_owners.insert(page_id, transaction.id);
        state
            .transactions
            .get_mut(&transaction.id)
            .ok_or(TransactionError::UnknownTransaction(transaction.id))?
            .page_writes
            .insert(page_id);
        Ok(())
    }

    /// Appends a page delta under an active transaction.
    ///
    /// # Errors
    ///
    /// Returns [`TransactionError`] when the transaction is inactive or WAL
    /// append/encoding fails.
    pub fn log_page_delta(
        &self,
        transaction: Transaction,
        page_id: u64,
        record_type: RecordType,
        delta: &PageDelta,
    ) -> Result<Lsn, TransactionError> {
        let state = self.lock_state()?;
        ensure_active(&state, transaction)?;
        drop(state);
        Ok(self
            .lock_wal()?
            .append_page_delta(transaction.id, page_id, record_type, delta)?)
    }

    /// Marks an active transaction as requiring abort after statement failure.
    ///
    /// Failed transactions retain all write ownership so no concurrent writer
    /// can observe or overwrite their partial physical work before rollback.
    ///
    /// # Errors
    ///
    /// Returns [`TransactionError`] when the transaction is absent or has
    /// already reached a terminal/committing state.
    pub fn mark_failed(&self, transaction: Transaction) -> Result<(), TransactionError> {
        let mut state = self.lock_state()?;
        let entry = state
            .transactions
            .get_mut(&transaction.id)
            .ok_or(TransactionError::UnknownTransaction(transaction.id))?;
        if entry.transaction != transaction {
            return Err(TransactionError::InvalidState(transaction.id));
        }
        match entry.phase {
            Phase::Active => entry.phase = Phase::Failed,
            Phase::Failed => {}
            _ => return Err(TransactionError::InvalidState(transaction.id)),
        }
        Ok(())
    }

    /// Commits and durably publishes a transaction.
    ///
    /// If WAL flush fails after the commit record is appended, the transaction
    /// remains `Committing`; retrying this method only retries the flush and
    /// publication, never appending a second commit record.
    ///
    /// # Errors
    ///
    /// Returns [`TransactionError`] for conflicts, invalid state, or WAL failure.
    pub fn commit(&self, transaction: Transaction) -> Result<CommitSequence, TransactionError> {
        let (sequence, _commit_lsn) = {
            let mut state = self.lock_state()?;
            let phase = state
                .transactions
                .get(&transaction.id)
                .ok_or(TransactionError::UnknownTransaction(transaction.id))?
                .phase;
            match phase {
                Phase::Active => {
                    validate_serializable(&state, transaction)?;
                    let sequence = CommitSequence(state.next_commit_sequence);
                    let following_sequence = state
                        .next_commit_sequence
                        .checked_add(1)
                        .ok_or(TransactionError::CommitSequenceExhausted)?;
                    let commit_lsn = self
                        .lock_wal()?
                        .commit_transaction_with_sequence(transaction.id, sequence.0)?;
                    state.next_commit_sequence = following_sequence;
                    state
                        .transactions
                        .get_mut(&transaction.id)
                        .ok_or(TransactionError::UnknownTransaction(transaction.id))?
                        .phase = Phase::Committing {
                        sequence,
                        commit_lsn,
                    };
                    (sequence, commit_lsn)
                }
                Phase::Failed => {
                    return Err(TransactionError::TransactionMustAbort(transaction.id));
                }
                Phase::Committing {
                    sequence,
                    commit_lsn,
                } => (sequence, commit_lsn),
                Phase::Committed(sequence) => return Ok(sequence),
                Phase::Aborted => return Err(TransactionError::AlreadyAborted(transaction.id)),
            }
        };

        self.lock_wal()?.flush()?;
        let mut state = self.lock_state()?;
        let (reads, writes, page_writes) = {
            let entry = state
                .transactions
                .get(&transaction.id)
                .ok_or(TransactionError::UnknownTransaction(transaction.id))?;
            match entry.phase {
                Phase::Committing {
                    sequence: expected, ..
                } if expected == sequence => {}
                Phase::Committed(existing) => return Ok(existing),
                _ => return Err(TransactionError::InvalidState(transaction.id)),
            }
            (
                entry.reads.clone(),
                entry.writes.clone(),
                entry.page_writes.clone(),
            )
        };
        for row_id in reads {
            state.last_reader.insert(row_id, sequence);
        }
        for row_id in writes {
            state.last_writer.insert(row_id, sequence);
            state.write_owners.remove(&row_id);
        }
        for page_id in page_writes {
            state.page_write_owners.remove(&page_id);
        }
        state
            .transactions
            .get_mut(&transaction.id)
            .ok_or(TransactionError::UnknownTransaction(transaction.id))?
            .phase = Phase::Committed(sequence);
        advance_published_through(&mut state);
        Ok(sequence)
    }

    /// Durably aborts an active transaction and releases write ownership.
    ///
    /// Physical undo is performed by recovery/transaction execution before
    /// this completion call once data-page mutation is enabled.
    ///
    /// # Errors
    ///
    /// Returns [`TransactionError`] for invalid state or WAL failure.
    pub fn abort(&self, transaction: Transaction) -> Result<(), TransactionError> {
        let mut state = self.lock_state()?;
        ensure_abortable(&state, transaction)?;
        self.lock_wal()?.abort_transaction(transaction.id)?;
        self.lock_wal()?.flush()?;
        let writes = state
            .transactions
            .get(&transaction.id)
            .ok_or(TransactionError::UnknownTransaction(transaction.id))?
            .writes
            .clone();
        let page_writes = state
            .transactions
            .get(&transaction.id)
            .ok_or(TransactionError::UnknownTransaction(transaction.id))?
            .page_writes
            .clone();
        for row_id in writes {
            state.write_owners.remove(&row_id);
        }
        for page_id in page_writes {
            state.page_write_owners.remove(&page_id);
        }
        state
            .transactions
            .get_mut(&transaction.id)
            .ok_or(TransactionError::UnknownTransaction(transaction.id))?
            .phase = Phase::Aborted;
        Ok(())
    }

    /// Evaluates tuple visibility using creator/deleter transaction states.
    ///
    /// `created_tx` and `deleted_tx` are taken from the row metadata encoding;
    /// their commit sequences are resolved from transaction state. Legacy
    /// transaction ID zero is treated as committed.
    ///
    /// # Errors
    ///
    /// Returns [`TransactionError`] if state synchronization is poisoned.
    pub fn is_visible(
        &self,
        snapshot: Snapshot,
        created_tx: u64,
        deleted_tx: u64,
    ) -> Result<bool, TransactionError> {
        let state = self.lock_state()?;
        let created_visible = version_visible(&state, snapshot, created_tx, true);
        if !created_visible {
            return Ok(false);
        }
        Ok(!version_visible(&state, snapshot, deleted_tx, false))
    }

    /// Returns the current transaction status.
    ///
    /// # Errors
    ///
    /// Returns [`TransactionError`] for unknown transactions or poisoned state.
    pub fn status(
        &self,
        transaction_id: TransactionId,
    ) -> Result<TransactionStatus, TransactionError> {
        let state = self.lock_state()?;
        let phase = state
            .transactions
            .get(&transaction_id)
            .ok_or(TransactionError::UnknownTransaction(transaction_id))?
            .phase;
        Ok(match phase {
            Phase::Active => TransactionStatus::Active,
            Phase::Failed => TransactionStatus::Failed,
            Phase::Committing { .. } => TransactionStatus::Committing,
            Phase::Committed(sequence) => TransactionStatus::Committed(sequence),
            Phase::Aborted => TransactionStatus::Aborted,
        })
    }

    /// Returns the oldest visibility boundary protected by a live snapshot.
    ///
    /// Vacuum must preserve versions that may be visible at or after this
    /// sequence. `None` means no active transaction retains historical rows.
    ///
    /// # Errors
    ///
    /// Returns [`TransactionError`] if transaction state is poisoned.
    pub fn oldest_active_snapshot(&self) -> Result<Option<CommitSequence>, TransactionError> {
        let state = self.lock_state()?;
        Ok(state
            .transactions
            .values()
            .filter(|entry| {
                matches!(
                    entry.phase,
                    Phase::Active | Phase::Failed | Phase::Committing { .. }
                )
            })
            .map(|entry| entry.transaction.snapshot.visible_through)
            .min())
    }

    /// Returns the greatest deletion sequence safe for version reclamation.
    ///
    /// With active transactions this is their oldest snapshot boundary;
    /// otherwise it is the complete published commit prefix.
    ///
    /// # Errors
    ///
    /// Returns [`TransactionError`] if transaction state is poisoned.
    pub fn reclamation_horizon(&self) -> Result<CommitSequence, TransactionError> {
        let state = self.lock_state()?;
        Ok(state
            .transactions
            .values()
            .filter(|entry| {
                matches!(
                    entry.phase,
                    Phase::Active | Phase::Failed | Phase::Committing { .. }
                )
            })
            .map(|entry| entry.transaction.snapshot.visible_through)
            .min()
            .unwrap_or(state.published_through))
    }

    /// Determines whether one physical MVCC version is safe to discard.
    ///
    /// Versions created by aborted transactions are always dead. A deleted
    /// version is dead once its deletion committed no later than `horizon`.
    ///
    /// # Errors
    ///
    /// Returns [`TransactionError`] if transaction state is poisoned.
    pub fn version_reclaimable(
        &self,
        created_tx: u64,
        deleted_tx: u64,
        horizon: CommitSequence,
    ) -> Result<bool, TransactionError> {
        let state = self.lock_state()?;
        if created_tx != 0
            && matches!(
                state
                    .transactions
                    .get(&TransactionId(created_tx))
                    .map(|entry| entry.phase),
                Some(Phase::Aborted)
            )
        {
            return Ok(true);
        }
        if deleted_tx == 0 {
            return Ok(false);
        }
        Ok(matches!(
            state
                .transactions
                .get(&TransactionId(deleted_tx))
                .map(|entry| entry.phase),
            Some(Phase::Committed(sequence)) if sequence <= horizon
        ))
    }

    fn lock_state(&self) -> Result<MutexGuard<'_, ManagerState>, TransactionError> {
        self.state
            .lock()
            .map_err(|_| TransactionError::Poisoned("transaction state"))
    }

    fn lock_wal(&self) -> Result<MutexGuard<'_, Wal>, TransactionError> {
        self.wal
            .lock()
            .map_err(|_| TransactionError::Poisoned("write-ahead log"))
    }
}

fn ensure_active(state: &ManagerState, transaction: Transaction) -> Result<(), TransactionError> {
    let entry = state
        .transactions
        .get(&transaction.id)
        .ok_or(TransactionError::UnknownTransaction(transaction.id))?;
    if entry.transaction != transaction || !matches!(entry.phase, Phase::Active) {
        return Err(TransactionError::InvalidState(transaction.id));
    }
    Ok(())
}

fn ensure_abortable(
    state: &ManagerState,
    transaction: Transaction,
) -> Result<(), TransactionError> {
    let entry = state
        .transactions
        .get(&transaction.id)
        .ok_or(TransactionError::UnknownTransaction(transaction.id))?;
    if entry.transaction != transaction || !matches!(entry.phase, Phase::Active | Phase::Failed) {
        return Err(TransactionError::InvalidState(transaction.id));
    }
    Ok(())
}

fn restored_transaction(transaction_id: TransactionId) -> Transaction {
    Transaction {
        id: transaction_id,
        snapshot: Snapshot {
            transaction_id,
            visible_through: CommitSequence(0),
        },
        isolation: IsolationLevel::Snapshot,
    }
}

fn active_entry_mut(
    state: &mut ManagerState,
    transaction: Transaction,
) -> Result<&mut TransactionEntry, TransactionError> {
    ensure_active(state, transaction)?;
    state
        .transactions
        .get_mut(&transaction.id)
        .ok_or(TransactionError::UnknownTransaction(transaction.id))
}

fn validate_serializable(
    state: &ManagerState,
    transaction: Transaction,
) -> Result<(), TransactionError> {
    if transaction.isolation != IsolationLevel::Serializable {
        return Ok(());
    }
    let entry = state
        .transactions
        .get(&transaction.id)
        .ok_or(TransactionError::UnknownTransaction(transaction.id))?;
    let snapshot = transaction.snapshot.visible_through;
    if entry.reads.iter().any(|row| {
        state
            .last_writer
            .get(row)
            .is_some_and(|sequence| *sequence > snapshot)
    }) || entry.writes.iter().any(|row| {
        state
            .last_reader
            .get(row)
            .is_some_and(|sequence| *sequence > snapshot)
    }) {
        return Err(TransactionError::SerializationFailure(transaction.id));
    }
    Ok(())
}

fn advance_published_through(state: &mut ManagerState) {
    loop {
        let Some(next) = state.published_through.0.checked_add(1).map(CommitSequence) else {
            return;
        };
        if state
            .transactions
            .values()
            .any(|entry| matches!(entry.phase, Phase::Committed(sequence) if sequence == next))
        {
            state.published_through = next;
        } else {
            return;
        }
    }
}

fn version_visible(
    state: &ManagerState,
    snapshot: Snapshot,
    raw_transaction_id: u64,
    zero_default: bool,
) -> bool {
    if raw_transaction_id == 0 {
        return zero_default;
    }
    let transaction_id = TransactionId(raw_transaction_id);
    if transaction_id == snapshot.transaction_id {
        return true;
    }
    matches!(
        state.transactions.get(&transaction_id).map(|entry| entry.phase),
        Some(Phase::Committed(sequence)) if sequence <= snapshot.visible_through
    )
}

/// Transaction lifecycle or concurrency failure.
#[derive(Debug)]
pub enum TransactionError {
    /// Transaction identity space is exhausted.
    TransactionIdExhausted,
    /// Commit visibility sequence is exhausted.
    CommitSequenceExhausted,
    /// Transaction is unknown.
    UnknownTransaction(TransactionId),
    /// Transaction is not in a state valid for the operation.
    InvalidState(TransactionId),
    /// Transaction was already aborted.
    AlreadyAborted(TransactionId),
    /// Another transaction won the row write race.
    WriteConflict(RowId),
    /// Another transaction owns the physical page's update chain.
    PageWriteConflict(PageId),
    /// Serializable validation found a conflicting dependency.
    SerializationFailure(TransactionId),
    /// A failed statement made the transaction non-committable.
    TransactionMustAbort(TransactionId),
    /// Synchronization primitive was poisoned.
    Poisoned(&'static str),
    /// WAL operation failed.
    Wal(WalError),
    /// A durable commit record has no valid unique sequence.
    InvalidCommitSequence(Lsn),
    /// Durable commit sequences do not form a visibility prefix.
    NonContiguousCommitSequences,
    /// WAL recovery must finish this loser before MVCC startup.
    RecoveryRequired(TransactionId),
    /// A clean outcome checkpoint cannot run while transactions are unfinished.
    ActiveTransactionsAtCheckpoint,
    /// Checkpoint outcome state is inconsistent with its watermarks.
    InvalidCheckpointOutcomes,
}

impl fmt::Display for TransactionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TransactionIdExhausted => write!(formatter, "transaction ID space exhausted"),
            Self::CommitSequenceExhausted => write!(formatter, "commit sequence space exhausted"),
            Self::UnknownTransaction(tx) => write!(formatter, "unknown transaction {}", tx.0),
            Self::InvalidState(tx) => {
                write!(formatter, "transaction {} is in an invalid state", tx.0)
            }
            Self::AlreadyAborted(tx) => {
                write!(formatter, "transaction {} is already aborted", tx.0)
            }
            Self::WriteConflict(row) => write!(formatter, "write conflict on row {row}"),
            Self::PageWriteConflict(page) => {
                write!(formatter, "write conflict on physical page {}", page.0)
            }
            Self::SerializationFailure(tx) => write!(
                formatter,
                "serializable validation failed for transaction {}",
                tx.0
            ),
            Self::TransactionMustAbort(tx) => {
                write!(formatter, "transaction {} must be aborted", tx.0)
            }
            Self::Poisoned(component) => write!(formatter, "{component} is poisoned"),
            Self::Wal(source) => source.fmt(formatter),
            Self::InvalidCommitSequence(lsn) => {
                write!(formatter, "invalid commit sequence at WAL LSN {}", lsn.0)
            }
            Self::NonContiguousCommitSequences => {
                write!(formatter, "WAL commit sequences are not contiguous")
            }
            Self::RecoveryRequired(tx) => write!(
                formatter,
                "transaction {} requires recovery before MVCC startup",
                tx.0
            ),
            Self::ActiveTransactionsAtCheckpoint => {
                write!(formatter, "clean checkpoint has active transactions")
            }
            Self::InvalidCheckpointOutcomes => {
                write!(formatter, "invalid checkpoint transaction outcomes")
            }
        }
    }
}

impl Error for TransactionError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Wal(source) => Some(source),
            _ => None,
        }
    }
}

impl From<WalError> for TransactionError {
    fn from(value: WalError) -> Self {
        Self::Wal(value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use coheryn_wal::WalOptions;
    use tempfile::tempdir;
    use uuid::Uuid;

    fn manager() -> (TransactionManager, tempfile::TempDir) {
        let directory = tempdir().unwrap();
        let path = directory.path().join("mvcc.coh-wal");
        let wal = Wal::create(path, Uuid::new_v4(), WalOptions::default()).unwrap();
        (
            TransactionManager::new(Arc::new(Mutex::new(wal))).unwrap(),
            directory,
        )
    }

    #[test]
    fn snapshot_visibility_and_first_updater_wins() {
        let (manager, _directory) = manager();
        let writer = manager.begin(IsolationLevel::Snapshot).unwrap();
        let observer = manager.begin(IsolationLevel::Snapshot).unwrap();
        let row = RowId::new(1).unwrap();
        manager.acquire_write(writer, row).unwrap();
        assert!(matches!(
            manager.acquire_write(observer, row),
            Err(TransactionError::WriteConflict(_))
        ));
        assert!(!manager
            .is_visible(observer.snapshot, writer.id.0, 0)
            .unwrap());
        let sequence = manager.commit(writer).unwrap();
        assert_eq!(sequence, CommitSequence(1));
        assert!(!manager
            .is_visible(observer.snapshot, writer.id.0, 0)
            .unwrap());
        let later = manager.begin(IsolationLevel::Snapshot).unwrap();
        assert!(manager.is_visible(later.snapshot, writer.id.0, 0).unwrap());
    }

    #[test]
    fn serializable_validation_rejects_stale_read_dependency() {
        let (manager, _directory) = manager();
        let row = RowId::new(4).unwrap();
        let reader = manager.begin(IsolationLevel::Serializable).unwrap();
        manager.record_read(reader, row).unwrap();
        let writer = manager.begin(IsolationLevel::Snapshot).unwrap();
        manager.acquire_write(writer, row).unwrap();
        manager.commit(writer).unwrap();
        assert!(matches!(
            manager.commit(reader),
            Err(TransactionError::SerializationFailure(_))
        ));
        manager.abort(reader).unwrap();
    }

    #[test]
    fn serializable_validation_breaks_two_row_write_skew() {
        let (manager, _directory) = manager();
        let row_a = RowId::new(10).unwrap();
        let row_b = RowId::new(11).unwrap();
        let first = manager.begin(IsolationLevel::Serializable).unwrap();
        let second = manager.begin(IsolationLevel::Serializable).unwrap();
        manager.record_read(first, row_a).unwrap();
        manager.record_read(second, row_b).unwrap();
        manager.acquire_write(first, row_b).unwrap();
        manager.acquire_write(second, row_a).unwrap();
        manager.commit(first).unwrap();
        assert!(matches!(
            manager.commit(second),
            Err(TransactionError::SerializationFailure(id)) if id == second.id
        ));
        manager.abort(second).unwrap();
    }

    #[test]
    fn oldest_snapshot_advances_only_when_transactions_finish() {
        let (manager, _directory) = manager();
        let first = manager.begin(IsolationLevel::Snapshot).unwrap();
        assert_eq!(
            manager.oldest_active_snapshot().unwrap(),
            Some(CommitSequence(0))
        );
        manager.commit(first).unwrap();
        assert_eq!(manager.oldest_active_snapshot().unwrap(), None);

        let second = manager.begin(IsolationLevel::Snapshot).unwrap();
        assert_eq!(second.snapshot.visible_through, CommitSequence(1));
        assert_eq!(
            manager.oldest_active_snapshot().unwrap(),
            Some(CommitSequence(1))
        );
        manager.abort(second).unwrap();
        assert_eq!(manager.oldest_active_snapshot().unwrap(), None);
    }

    #[test]
    fn restart_restores_transaction_and_commit_sequence_watermarks() {
        let directory = tempdir().unwrap();
        let path = directory.path().join("restart.coh-wal");
        let database_uuid = Uuid::new_v4();
        let wal = Arc::new(Mutex::new(
            Wal::create(&path, database_uuid, WalOptions::default()).unwrap(),
        ));
        let manager = TransactionManager::new(Arc::clone(&wal)).unwrap();
        let committed = manager.begin(IsolationLevel::Snapshot).unwrap();
        manager.commit(committed).unwrap();
        drop(manager);
        drop(wal);

        let (reopened_wal, _) = Wal::open(path, database_uuid).unwrap();
        let restarted = TransactionManager::new(Arc::new(Mutex::new(reopened_wal))).unwrap();
        let later = restarted.begin(IsolationLevel::Snapshot).unwrap();
        assert_eq!(later.id, TransactionId(2));
        assert_eq!(later.snapshot.visible_through, CommitSequence(1));
        assert!(restarted
            .is_visible(later.snapshot, committed.id.0, 0)
            .unwrap());
    }

    #[test]
    fn clean_checkpoint_restores_outcomes_and_identity_watermarks() {
        let directory = tempdir().unwrap();
        let path = directory.path().join("checkpoint.coh-wal");
        let database_uuid = Uuid::new_v4();
        let wal = Arc::new(Mutex::new(
            Wal::create(&path, database_uuid, WalOptions::default()).unwrap(),
        ));
        let manager = TransactionManager::new(Arc::clone(&wal)).unwrap();
        let committed = manager.begin(IsolationLevel::Snapshot).unwrap();
        assert_eq!(manager.commit(committed).unwrap(), CommitSequence(1));
        let aborted = manager.begin(IsolationLevel::Snapshot).unwrap();
        manager.abort(aborted).unwrap();
        let checkpoint_lsn = manager.checkpoint_outcomes().unwrap();
        assert!(wal.lock().unwrap().is_durable(checkpoint_lsn));
        assert_eq!(
            wal.lock().unwrap().recycle_to_clean_checkpoint().unwrap(),
            checkpoint_lsn
        );
        drop(manager);
        drop(wal);

        let (wal, _) = Wal::open(path, database_uuid).unwrap();
        let manager = TransactionManager::new(Arc::new(Mutex::new(wal))).unwrap();
        assert_eq!(
            manager.status(committed.id).unwrap(),
            TransactionStatus::Committed(CommitSequence(1))
        );
        assert_eq!(
            manager.status(aborted.id).unwrap(),
            TransactionStatus::Aborted
        );
        let following = manager.begin(IsolationLevel::Snapshot).unwrap();
        assert_eq!(following.id, TransactionId(3));
        assert_eq!(following.snapshot.visible_through, CommitSequence(1));
        manager.abort(following).unwrap();
    }

    #[test]
    fn clean_checkpoint_rejects_active_transactions() {
        let (manager, _directory) = manager();
        let active = manager.begin(IsolationLevel::Snapshot).unwrap();
        assert!(matches!(
            manager.checkpoint_outcomes(),
            Err(TransactionError::ActiveTransactionsAtCheckpoint)
        ));
        manager.abort(active).unwrap();
    }

    #[test]
    fn failed_transaction_is_non_committable_until_abort() {
        let (manager, _directory) = manager();
        let transaction = manager.begin(IsolationLevel::Snapshot).unwrap();
        manager.mark_failed(transaction).unwrap();
        assert_eq!(
            manager.status(transaction.id).unwrap(),
            TransactionStatus::Failed
        );
        assert!(matches!(
            manager.commit(transaction),
            Err(TransactionError::TransactionMustAbort(id)) if id == transaction.id
        ));
        manager.abort(transaction).unwrap();
        assert_eq!(
            manager.status(transaction.id).unwrap(),
            TransactionStatus::Aborted
        );
    }

    #[test]
    fn clean_maintenance_guard_blocks_new_transaction_starts() {
        use std::sync::mpsc;
        use std::thread;
        use std::time::Duration;

        let (manager, _directory) = manager();
        let manager = Arc::new(manager);
        let clean = manager.begin_clean_maintenance().unwrap();
        let (sender, receiver) = mpsc::channel();
        let worker_manager = Arc::clone(&manager);
        let worker = thread::spawn(move || {
            let transaction = worker_manager.begin(IsolationLevel::Snapshot).unwrap();
            sender.send(transaction).unwrap();
        });
        assert!(matches!(
            receiver.recv_timeout(Duration::from_millis(50)),
            Err(mpsc::RecvTimeoutError::Timeout)
        ));
        drop(clean);
        let transaction = receiver.recv_timeout(Duration::from_secs(1)).unwrap();
        manager.abort(transaction).unwrap();
        worker.join().unwrap();
    }
}
