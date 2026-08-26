//! ARIES-inspired physiological write-ahead logging for Coheryn.

mod record;
mod recovery;
mod wal;

pub use record::{
    CheckpointSnapshot, DirtyPage, Lsn, PageDelta, RecordError, RecordType, TransactionId,
    TransactionOutcome, TransactionSnapshot, WalRecord,
};
pub use recovery::{RecoveryAnalysis, RecoveryError, TransactionRecoveryState};
pub use wal::{ScanReport, Wal, WalError, WalOptions};
