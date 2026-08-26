use std::error::Error;
use std::fmt;

pub(crate) const RECORD_MAGIC: u32 = u32::from_le_bytes(*b"COWR");
pub(crate) const RECORD_VERSION: u16 = 1;
pub(crate) const RECORD_HEADER_SIZE: usize = 64;
const CHECKSUM_OFFSET: usize = 52;
const NO_LSN: u64 = u64::MAX;
const NO_PAGE: u64 = u64::MAX;
const CHECKPOINT_OUTCOME_HEADER_SIZE: usize = 32;

/// Byte position in the logical WAL data stream.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct Lsn(pub u64);

/// Stable transaction identity, separate from visibility commit sequence.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct TransactionId(pub u64);

/// Persistent WAL record class.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u16)]
pub enum RecordType {
    /// Transaction start.
    Begin = 1,
    /// Heap/index insertion delta.
    Insert = 2,
    /// Heap/index replacement delta.
    Update = 3,
    /// Heap/index deletion delta.
    Delete = 4,
    /// Durable transaction intent to commit.
    Commit = 5,
    /// Transaction abort completion.
    Abort = 6,
    /// Recovery checkpoint snapshot.
    Checkpoint = 7,
    /// Redo-only record emitted while undoing another record.
    Compensation = 8,
}

impl TryFrom<u16> for RecordType {
    type Error = RecordError;

    fn try_from(value: u16) -> Result<Self, Self::Error> {
        match value {
            1 => Ok(Self::Begin),
            2 => Ok(Self::Insert),
            3 => Ok(Self::Update),
            4 => Ok(Self::Delete),
            5 => Ok(Self::Commit),
            6 => Ok(Self::Abort),
            7 => Ok(Self::Checkpoint),
            8 => Ok(Self::Compensation),
            other => Err(RecordError::UnknownRecordType(other)),
        }
    }
}

/// Decoded WAL record.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct WalRecord {
    /// Record start in the logical WAL stream.
    pub lsn: Lsn,
    /// Owning transaction; zero is reserved for system records.
    pub transaction_id: TransactionId,
    /// Previous record for the same transaction.
    pub previous_lsn: Option<Lsn>,
    /// Modified physical page, if any.
    pub page_id: Option<u64>,
    /// Record operation.
    pub record_type: RecordType,
    /// Operation-specific flags.
    pub flags: u32,
    /// Type-specific payload.
    pub payload: Vec<u8>,
}

impl WalRecord {
    /// Encodes and checksums an aligned WAL record.
    ///
    /// # Errors
    ///
    /// Returns [`RecordError`] when record or payload length exceeds format
    /// limits.
    pub fn encode(&self) -> Result<Vec<u8>, RecordError> {
        let unaligned = RECORD_HEADER_SIZE
            .checked_add(self.payload.len())
            .ok_or(RecordError::RecordTooLarge)?;
        let total = unaligned
            .checked_add(7)
            .map(|value| value & !7)
            .ok_or(RecordError::RecordTooLarge)?;
        let total_u32 = u32::try_from(total).map_err(|_| RecordError::RecordTooLarge)?;
        let payload_u32 =
            u32::try_from(self.payload.len()).map_err(|_| RecordError::RecordTooLarge)?;
        let mut bytes = vec![0_u8; total];
        put_u32(&mut bytes, 0, RECORD_MAGIC);
        put_u16(&mut bytes, 4, RECORD_VERSION);
        put_u16(&mut bytes, 6, self.record_type as u16);
        put_u32(&mut bytes, 8, total_u32);
        put_u32(&mut bytes, 12, self.flags);
        put_u64(&mut bytes, 16, self.lsn.0);
        put_u64(&mut bytes, 24, self.transaction_id.0);
        put_u64(
            &mut bytes,
            32,
            self.previous_lsn.map_or(NO_LSN, |lsn| lsn.0),
        );
        put_u64(&mut bytes, 40, self.page_id.unwrap_or(NO_PAGE));
        put_u32(&mut bytes, 48, payload_u32);
        put_u32(&mut bytes, CHECKSUM_OFFSET, 0);
        put_u64(&mut bytes, 56, 0);
        bytes[RECORD_HEADER_SIZE..RECORD_HEADER_SIZE + self.payload.len()]
            .copy_from_slice(&self.payload);
        let checksum = crc32c::crc32c(&bytes);
        put_u32(&mut bytes, CHECKSUM_OFFSET, checksum);
        Ok(bytes)
    }

    /// Decodes and validates one complete aligned WAL record.
    ///
    /// # Errors
    ///
    /// Returns [`RecordError`] for invalid headers, sizes, padding, or checksum.
    pub fn decode(bytes: &[u8]) -> Result<Self, RecordError> {
        if bytes.len() < RECORD_HEADER_SIZE {
            return Err(RecordError::Truncated);
        }
        if get_u32(bytes, 0) != RECORD_MAGIC {
            return Err(RecordError::InvalidMagic);
        }
        let version = get_u16(bytes, 4);
        if version != RECORD_VERSION {
            return Err(RecordError::UnsupportedVersion(version));
        }
        let total = usize::try_from(get_u32(bytes, 8)).map_err(|_| RecordError::RecordTooLarge)?;
        let payload_length =
            usize::try_from(get_u32(bytes, 48)).map_err(|_| RecordError::RecordTooLarge)?;
        if total != bytes.len()
            || total % 8 != 0
            || payload_length > total.saturating_sub(RECORD_HEADER_SIZE)
        {
            return Err(RecordError::InvalidLength);
        }
        if bytes[RECORD_HEADER_SIZE + payload_length..]
            .iter()
            .any(|byte| *byte != 0)
        {
            return Err(RecordError::InvalidPadding);
        }
        let stored = get_u32(bytes, CHECKSUM_OFFSET);
        let mut check = bytes.to_vec();
        put_u32(&mut check, CHECKSUM_OFFSET, 0);
        let actual = crc32c::crc32c(&check);
        if stored != actual {
            return Err(RecordError::ChecksumMismatch { stored, actual });
        }
        Ok(Self {
            lsn: Lsn(get_u64(bytes, 16)),
            transaction_id: TransactionId(get_u64(bytes, 24)),
            previous_lsn: match get_u64(bytes, 32) {
                NO_LSN => None,
                value => Some(Lsn(value)),
            },
            page_id: match get_u64(bytes, 40) {
                NO_PAGE => None,
                value => Some(value),
            },
            record_type: RecordType::try_from(get_u16(bytes, 6))?,
            flags: get_u32(bytes, 12),
            payload: bytes[RECORD_HEADER_SIZE..RECORD_HEADER_SIZE + payload_length].to_vec(),
        })
    }
}

/// Physiological byte delta with redo and undo images.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PageDelta {
    /// Byte offset within the page payload.
    pub offset: u32,
    /// Bytes installed during redo.
    pub redo: Vec<u8>,
    /// Bytes restored during undo.
    pub undo: Vec<u8>,
}

impl PageDelta {
    /// Encodes a page delta.
    ///
    /// # Errors
    ///
    /// Returns [`RecordError`] when a byte image exceeds format bounds.
    pub fn encode(&self) -> Result<Vec<u8>, RecordError> {
        let redo = u32::try_from(self.redo.len()).map_err(|_| RecordError::RecordTooLarge)?;
        let undo = u32::try_from(self.undo.len()).map_err(|_| RecordError::RecordTooLarge)?;
        let mut output = vec![0_u8; 12];
        put_u32(&mut output, 0, self.offset);
        put_u32(&mut output, 4, redo);
        put_u32(&mut output, 8, undo);
        output.extend_from_slice(&self.redo);
        output.extend_from_slice(&self.undo);
        Ok(output)
    }

    /// Decodes a page delta.
    ///
    /// # Errors
    ///
    /// Returns [`RecordError`] for truncated or inconsistent byte images.
    pub fn decode(bytes: &[u8]) -> Result<Self, RecordError> {
        if bytes.len() < 12 {
            return Err(RecordError::Truncated);
        }
        let redo_len =
            usize::try_from(get_u32(bytes, 4)).map_err(|_| RecordError::RecordTooLarge)?;
        let undo_len =
            usize::try_from(get_u32(bytes, 8)).map_err(|_| RecordError::RecordTooLarge)?;
        let redo_end = 12_usize
            .checked_add(redo_len)
            .ok_or(RecordError::RecordTooLarge)?;
        let end = redo_end
            .checked_add(undo_len)
            .ok_or(RecordError::RecordTooLarge)?;
        if end != bytes.len() {
            return Err(RecordError::InvalidLength);
        }
        Ok(Self {
            offset: get_u32(bytes, 0),
            redo: bytes[12..redo_end].to_vec(),
            undo: bytes[redo_end..end].to_vec(),
        })
    }
}

/// Active transaction captured by a checkpoint.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TransactionSnapshot {
    /// Transaction identity.
    pub transaction_id: TransactionId,
    /// Latest transaction record.
    pub last_lsn: Lsn,
}

/// Dirty page captured by a checkpoint.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DirtyPage {
    /// Physical page identity.
    pub page_id: u64,
    /// Earliest WAL record requiring redo for this page.
    pub recovery_lsn: Lsn,
}

/// Terminal transaction state retained independently from recyclable WAL history.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TransactionOutcome {
    /// Stable transaction identity.
    pub transaction_id: TransactionId,
    /// Commit sequence, or zero when the transaction aborted.
    pub commit_sequence: u64,
}

/// Checkpoint transaction and dirty-page tables.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CheckpointSnapshot {
    /// Transactions active at checkpoint creation.
    pub transactions: Vec<TransactionSnapshot>,
    /// Dirty pages and their recovery starting points.
    pub dirty_pages: Vec<DirtyPage>,
    /// First transaction identity available after this checkpoint.
    pub next_transaction_id: u64,
    /// Greatest contiguous commit sequence visible at this checkpoint.
    pub published_commit_sequence: u64,
    /// Terminal outcomes still required by durable tuple/index versions.
    pub outcomes: Vec<TransactionOutcome>,
}

impl CheckpointSnapshot {
    /// Encodes checkpoint tables.
    ///
    /// # Errors
    ///
    /// Returns [`RecordError`] when table counts exceed format bounds.
    pub fn encode(&self) -> Result<Vec<u8>, RecordError> {
        let tx_count =
            u32::try_from(self.transactions.len()).map_err(|_| RecordError::RecordTooLarge)?;
        let page_count =
            u32::try_from(self.dirty_pages.len()).map_err(|_| RecordError::RecordTooLarge)?;
        let mut output = vec![0_u8; 8];
        put_u32(&mut output, 0, tx_count);
        put_u32(&mut output, 4, page_count);
        for tx in &self.transactions {
            output.extend_from_slice(&tx.transaction_id.0.to_le_bytes());
            output.extend_from_slice(&tx.last_lsn.0.to_le_bytes());
        }
        for page in &self.dirty_pages {
            output.extend_from_slice(&page.page_id.to_le_bytes());
            output.extend_from_slice(&page.recovery_lsn.0.to_le_bytes());
        }
        let outcome_count =
            u32::try_from(self.outcomes.len()).map_err(|_| RecordError::RecordTooLarge)?;
        output.extend_from_slice(b"COHO");
        output.extend_from_slice(&1_u16.to_le_bytes());
        output.extend_from_slice(&0_u16.to_le_bytes());
        output.extend_from_slice(&self.next_transaction_id.to_le_bytes());
        output.extend_from_slice(&self.published_commit_sequence.to_le_bytes());
        output.extend_from_slice(&outcome_count.to_le_bytes());
        output.extend_from_slice(&0_u32.to_le_bytes());
        for outcome in &self.outcomes {
            output.extend_from_slice(&outcome.transaction_id.0.to_le_bytes());
            output.extend_from_slice(&outcome.commit_sequence.to_le_bytes());
        }
        Ok(output)
    }

    /// Decodes checkpoint tables.
    ///
    /// # Errors
    ///
    /// Returns [`RecordError`] for truncated or inconsistent table lengths.
    pub fn decode(bytes: &[u8]) -> Result<Self, RecordError> {
        if bytes.len() < 8 {
            return Err(RecordError::Truncated);
        }
        let tx_count =
            usize::try_from(get_u32(bytes, 0)).map_err(|_| RecordError::RecordTooLarge)?;
        let page_count =
            usize::try_from(get_u32(bytes, 4)).map_err(|_| RecordError::RecordTooLarge)?;
        let entries = tx_count
            .checked_add(page_count)
            .ok_or(RecordError::RecordTooLarge)?;
        let legacy_end = 8_usize
            .checked_add(entries.checked_mul(16).ok_or(RecordError::RecordTooLarge)?)
            .ok_or(RecordError::RecordTooLarge)?;
        if bytes.len() < legacy_end {
            return Err(RecordError::InvalidLength);
        }
        let mut cursor = 8;
        let mut transactions = Vec::with_capacity(tx_count);
        for _ in 0..tx_count {
            transactions.push(TransactionSnapshot {
                transaction_id: TransactionId(get_u64(bytes, cursor)),
                last_lsn: Lsn(get_u64(bytes, cursor + 8)),
            });
            cursor += 16;
        }
        let mut dirty_pages = Vec::with_capacity(page_count);
        for _ in 0..page_count {
            dirty_pages.push(DirtyPage {
                page_id: get_u64(bytes, cursor),
                recovery_lsn: Lsn(get_u64(bytes, cursor + 8)),
            });
            cursor += 16;
        }
        if bytes.len() == legacy_end {
            return Ok(Self {
                transactions,
                dirty_pages,
                next_transaction_id: 1,
                published_commit_sequence: 0,
                outcomes: Vec::new(),
            });
        }
        let trailer = bytes
            .get(legacy_end..legacy_end + CHECKPOINT_OUTCOME_HEADER_SIZE)
            .ok_or(RecordError::Truncated)?;
        if &trailer[0..4] != b"COHO"
            || get_u16(trailer, 4) != 1
            || get_u16(trailer, 6) != 0
            || get_u32(trailer, 28) != 0
        {
            return Err(RecordError::InvalidCheckpointOutcomes);
        }
        let outcome_count =
            usize::try_from(get_u32(trailer, 24)).map_err(|_| RecordError::RecordTooLarge)?;
        let expected = legacy_end
            .checked_add(CHECKPOINT_OUTCOME_HEADER_SIZE)
            .and_then(|value| value.checked_add(outcome_count.checked_mul(16)?))
            .ok_or(RecordError::RecordTooLarge)?;
        if bytes.len() != expected {
            return Err(RecordError::InvalidLength);
        }
        let next_transaction_id = get_u64(trailer, 8);
        let published_commit_sequence = get_u64(trailer, 16);
        if next_transaction_id == 0 {
            return Err(RecordError::InvalidCheckpointOutcomes);
        }
        let mut outcomes = Vec::with_capacity(outcome_count);
        let mut previous_id = 0;
        let mut offset = legacy_end + CHECKPOINT_OUTCOME_HEADER_SIZE;
        for _ in 0..outcome_count {
            let transaction_id = get_u64(bytes, offset);
            let commit_sequence = get_u64(bytes, offset + 8);
            if transaction_id == 0
                || transaction_id <= previous_id
                || transaction_id >= next_transaction_id
                || commit_sequence > published_commit_sequence
            {
                return Err(RecordError::InvalidCheckpointOutcomes);
            }
            previous_id = transaction_id;
            outcomes.push(TransactionOutcome {
                transaction_id: TransactionId(transaction_id),
                commit_sequence,
            });
            offset += 16;
        }
        Ok(Self {
            transactions,
            dirty_pages,
            next_transaction_id,
            published_commit_sequence,
            outcomes,
        })
    }
}

pub(crate) fn put_u16(buffer: &mut [u8], offset: usize, value: u16) {
    buffer[offset..offset + 2].copy_from_slice(&value.to_le_bytes());
}
pub(crate) fn put_u32(buffer: &mut [u8], offset: usize, value: u32) {
    buffer[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}
pub(crate) fn put_u64(buffer: &mut [u8], offset: usize, value: u64) {
    buffer[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
}
pub(crate) fn get_u16(buffer: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes(
        buffer[offset..offset + 2]
            .try_into()
            .expect("checked WAL bounds"),
    )
}
pub(crate) fn get_u32(buffer: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(
        buffer[offset..offset + 4]
            .try_into()
            .expect("checked WAL bounds"),
    )
}
pub(crate) fn get_u64(buffer: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(
        buffer[offset..offset + 8]
            .try_into()
            .expect("checked WAL bounds"),
    )
}

/// WAL record encoding or validation failure.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum RecordError {
    /// Record bytes are incomplete.
    Truncated,
    /// Record magic is invalid.
    InvalidMagic,
    /// Record version is unsupported.
    UnsupportedVersion(u16),
    /// Record type is unknown.
    UnknownRecordType(u16),
    /// Record cannot fit 32-bit persistent lengths.
    RecordTooLarge,
    /// Declared lengths are inconsistent.
    InvalidLength,
    /// Alignment bytes are non-zero.
    InvalidPadding,
    /// Checkpoint outcome trailer is malformed or internally inconsistent.
    InvalidCheckpointOutcomes,
    /// Record checksum differs from its bytes.
    ChecksumMismatch {
        /// Stored checksum.
        stored: u32,
        /// Calculated checksum.
        actual: u32,
    },
}

impl fmt::Display for RecordError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Truncated => write!(formatter, "WAL record is truncated"),
            Self::InvalidMagic => write!(formatter, "invalid WAL record magic"),
            Self::UnsupportedVersion(version) => {
                write!(formatter, "unsupported WAL record version {version}")
            }
            Self::UnknownRecordType(kind) => write!(formatter, "unknown WAL record type {kind}"),
            Self::RecordTooLarge => write!(formatter, "WAL record is too large"),
            Self::InvalidLength => write!(formatter, "invalid WAL record length"),
            Self::InvalidPadding => write!(formatter, "non-zero WAL alignment padding"),
            Self::InvalidCheckpointOutcomes => {
                write!(formatter, "invalid checkpoint transaction outcomes")
            }
            Self::ChecksumMismatch { stored, actual } => write!(
                formatter,
                "WAL checksum mismatch: stored 0x{stored:08x}, calculated 0x{actual:08x}"
            ),
        }
    }
}

impl Error for RecordError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn record_and_delta_round_trip() {
        let delta = PageDelta {
            offset: 128,
            redo: b"new".to_vec(),
            undo: b"old".to_vec(),
        };
        let record = WalRecord {
            lsn: Lsn(512),
            transaction_id: TransactionId(9),
            previous_lsn: Some(Lsn(64)),
            page_id: Some(7),
            record_type: RecordType::Update,
            flags: 3,
            payload: delta.encode().unwrap(),
        };
        let encoded = record.encode().unwrap();
        let decoded = WalRecord::decode(&encoded).unwrap();
        assert_eq!(decoded, record);
        assert_eq!(PageDelta::decode(&decoded.payload).unwrap(), delta);
    }

    #[test]
    fn checksum_detects_record_corruption() {
        let record = WalRecord {
            lsn: Lsn(0),
            transaction_id: TransactionId(1),
            previous_lsn: None,
            page_id: None,
            record_type: RecordType::Begin,
            flags: 0,
            payload: Vec::new(),
        };
        let mut encoded = record.encode().unwrap();
        encoded[20] ^= 0x80;
        assert!(matches!(
            WalRecord::decode(&encoded),
            Err(RecordError::ChecksumMismatch { .. })
        ));
    }

    #[test]
    fn checkpoint_round_trip() {
        let checkpoint = CheckpointSnapshot {
            transactions: vec![TransactionSnapshot {
                transaction_id: TransactionId(4),
                last_lsn: Lsn(88),
            }],
            dirty_pages: vec![DirtyPage {
                page_id: 12,
                recovery_lsn: Lsn(40),
            }],
            next_transaction_id: 8,
            published_commit_sequence: 2,
            outcomes: vec![
                TransactionOutcome {
                    transaction_id: TransactionId(1),
                    commit_sequence: 1,
                },
                TransactionOutcome {
                    transaction_id: TransactionId(5),
                    commit_sequence: 0,
                },
            ],
        };
        assert_eq!(
            CheckpointSnapshot::decode(&checkpoint.encode().unwrap()).unwrap(),
            checkpoint
        );
    }

    #[test]
    fn decodes_legacy_checkpoint_without_outcomes() {
        let mut legacy = vec![0_u8; 8];
        put_u32(&mut legacy, 0, 0);
        put_u32(&mut legacy, 4, 0);
        let decoded = CheckpointSnapshot::decode(&legacy).unwrap();
        assert_eq!(decoded.next_transaction_id, 1);
        assert_eq!(decoded.published_commit_sequence, 0);
        assert!(decoded.outcomes.is_empty());
    }
}
