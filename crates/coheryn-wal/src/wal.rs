use crate::record::{
    get_u16, get_u32, get_u64, put_u16, put_u32, put_u64, CheckpointSnapshot, Lsn, PageDelta,
    RecordError, RecordType, TransactionId, WalRecord, RECORD_HEADER_SIZE, RECORD_MAGIC,
};
use fs2::FileExt;
use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::fmt;
use std::fs::{File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use uuid::Uuid;

const WAL_MAGIC: &[u8; 8] = b"COHWAL\0\0";
const WAL_MAJOR: u16 = 0;
const WAL_MINOR: u16 = 2;
const WAL_HEADER_SIZE: usize = 4096;
const WAL_HEADER_SIZE_U32: u32 = 4096;
const HEADER_CHECKSUM_OFFSET: usize = 40;
const MIN_SEGMENT_SIZE: u64 = 512;

/// WAL creation options.
#[derive(Clone, Copy, Debug)]
pub struct WalOptions {
    /// Logical segment size. Records never cross a segment boundary.
    pub segment_size: u64,
}

impl Default for WalOptions {
    fn default() -> Self {
        Self {
            segment_size: 16 * 1024 * 1024,
        }
    }
}

/// Result of scanning the valid WAL prefix.
#[derive(Clone, Debug)]
pub struct ScanReport {
    /// Complete, checksummed records in LSN order.
    pub records: Vec<WalRecord>,
    /// Physical file bytes known valid, including the fixed header.
    pub valid_file_length: u64,
    /// Logical LSN where the next record may start.
    pub next_lsn: Lsn,
    /// Whether an incomplete final header or record was discarded.
    pub truncated_tail: bool,
}

/// Exclusively opened write-ahead log.
pub struct Wal {
    path: PathBuf,
    file: Option<File>,
    database_uuid: Uuid,
    segment_size: u64,
    base_lsn: Lsn,
    next_lsn: Lsn,
    durable_lsn: Lsn,
    records: Vec<WalRecord>,
    active: HashMap<TransactionId, Lsn>,
    seen_transactions: HashSet<TransactionId>,
}

impl Wal {
    /// Creates and synchronizes a new WAL header for one database UUID.
    ///
    /// # Errors
    ///
    /// Returns [`WalError`] for invalid options, existing paths, locking, or
    /// durable I/O failures.
    pub fn create(
        path: impl AsRef<Path>,
        database_uuid: Uuid,
        options: WalOptions,
    ) -> Result<Self, WalError> {
        validate_segment_size(options.segment_size)?;
        let path = path.as_ref().to_path_buf();
        let mut file = OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&path)
            .map_err(|source| WalError::Io {
                operation: "create WAL",
                path: path.clone(),
                source,
            })?;
        file.try_lock_exclusive().map_err(|source| WalError::Io {
            operation: "lock WAL",
            path: path.clone(),
            source,
        })?;
        let header = encode_header(database_uuid, options.segment_size, Lsn(0));
        file.write_all(&header)?;
        file.sync_all().map_err(|source| WalError::Io {
            operation: "sync WAL header",
            path: path.clone(),
            source,
        })?;
        Ok(Self {
            path,
            file: Some(file),
            database_uuid,
            segment_size: options.segment_size,
            base_lsn: Lsn(0),
            next_lsn: Lsn(0),
            durable_lsn: Lsn(0),
            records: Vec::new(),
            active: HashMap::new(),
            seen_transactions: HashSet::new(),
        })
    }

    /// Opens, scans, and tail-repairs an existing WAL.
    ///
    /// An incomplete final record is truncated. Checksum failure in a complete
    /// record is treated as corruption and is never silently discarded.
    ///
    /// # Errors
    ///
    /// Returns [`WalError`] for incompatible headers, UUID mismatch, invalid
    /// records/chains, corruption, locking, or I/O failure.
    pub fn open(
        path: impl AsRef<Path>,
        database_uuid: Uuid,
    ) -> Result<(Self, ScanReport), WalError> {
        let path = path.as_ref().to_path_buf();
        recover_recycle_files(&path)?;
        let mut file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path)
            .map_err(|source| WalError::Io {
                operation: "open WAL",
                path: path.clone(),
                source,
            })?;
        file.try_lock_exclusive().map_err(|source| WalError::Io {
            operation: "lock WAL",
            path: path.clone(),
            source,
        })?;
        let (stored_uuid, segment_size, base_lsn) = read_header(&mut file)?;
        if stored_uuid != database_uuid {
            return Err(WalError::DatabaseMismatch {
                expected: database_uuid,
                actual: stored_uuid,
            });
        }
        let report = scan_records(&mut file, segment_size, base_lsn)?;
        if report.truncated_tail {
            file.set_len(report.valid_file_length)?;
            file.sync_all()?;
        }
        let (active, seen) = validate_transaction_chains(&report.records)?;
        let wal = Self {
            path,
            file: Some(file),
            database_uuid,
            segment_size,
            base_lsn,
            next_lsn: report.next_lsn,
            durable_lsn: report.next_lsn,
            records: report.records.clone(),
            active,
            seen_transactions: seen,
        };
        Ok((wal, report))
    }

    /// Returns the database identity bound to this WAL.
    pub fn database_uuid(&self) -> Uuid {
        self.database_uuid
    }

    /// Returns the next logical record position.
    pub fn next_lsn(&self) -> Lsn {
        self.next_lsn
    }

    /// Returns the earliest logical LSN retained physically in this WAL.
    pub fn base_lsn(&self) -> Lsn {
        self.base_lsn
    }

    /// Returns the exclusive durable WAL boundary.
    pub fn durable_lsn(&self) -> Lsn {
        self.durable_lsn
    }

    /// Begins a transaction. Transaction IDs cannot be reused within a WAL.
    ///
    /// # Errors
    ///
    /// Returns [`WalError`] for zero/reused IDs or append failure.
    pub fn begin_transaction(&mut self, transaction_id: TransactionId) -> Result<Lsn, WalError> {
        if transaction_id.0 == 0 {
            return Err(WalError::ReservedTransactionId);
        }
        if !self.seen_transactions.insert(transaction_id) {
            return Err(WalError::TransactionAlreadyExists(transaction_id));
        }
        let lsn =
            match self.append_record(transaction_id, None, None, RecordType::Begin, Vec::new()) {
                Ok(lsn) => lsn,
                Err(error) => {
                    self.seen_transactions.remove(&transaction_id);
                    return Err(error);
                }
            };
        self.active.insert(transaction_id, lsn);
        Ok(lsn)
    }

    /// Appends a physiological page change to an active transaction.
    ///
    /// # Errors
    ///
    /// Returns [`WalError`] when the transaction is inactive, delta encoding
    /// fails, or the record cannot be appended.
    pub fn append_page_delta(
        &mut self,
        transaction_id: TransactionId,
        page_id: u64,
        record_type: RecordType,
        delta: &PageDelta,
    ) -> Result<Lsn, WalError> {
        if !matches!(
            record_type,
            RecordType::Insert | RecordType::Update | RecordType::Delete
        ) {
            return Err(WalError::InvalidPageRecordType(record_type));
        }
        let previous = self.active_lsn(transaction_id)?;
        let lsn = self.append_record(
            transaction_id,
            Some(previous),
            Some(page_id),
            record_type,
            delta.encode()?,
        )?;
        self.active.insert(transaction_id, lsn);
        Ok(lsn)
    }

    /// Appends a redo-only compensation record with an explicit undo successor.
    ///
    /// # Errors
    ///
    /// Returns [`WalError`] when the transaction is inactive or append fails.
    pub fn append_compensation(
        &mut self,
        transaction_id: TransactionId,
        page_id: u64,
        undo_next_lsn: Option<Lsn>,
        redo: &PageDelta,
    ) -> Result<Lsn, WalError> {
        let previous = self.active_lsn(transaction_id)?;
        let mut payload = undo_next_lsn
            .map_or(u64::MAX, |lsn| lsn.0)
            .to_le_bytes()
            .to_vec();
        payload.extend_from_slice(&redo.encode()?);
        let lsn = self.append_record(
            transaction_id,
            Some(previous),
            Some(page_id),
            RecordType::Compensation,
            payload,
        )?;
        self.active.insert(transaction_id, lsn);
        Ok(lsn)
    }

    /// Appends a commit record. The commit is acknowledged only after
    /// [`Wal::flush`] advances beyond the returned LSN.
    ///
    /// # Errors
    ///
    /// Returns [`WalError`] when the transaction is inactive or append fails.
    pub fn commit_transaction(&mut self, transaction_id: TransactionId) -> Result<Lsn, WalError> {
        self.commit_transaction_with_sequence(transaction_id, 0)
    }

    /// Appends a commit record carrying the assigned visibility sequence.
    ///
    /// # Errors
    ///
    /// Returns [`WalError`] when the transaction is inactive or append fails.
    pub fn commit_transaction_with_sequence(
        &mut self,
        transaction_id: TransactionId,
        commit_sequence: u64,
    ) -> Result<Lsn, WalError> {
        let previous = self.active_lsn(transaction_id)?;
        let lsn = self.append_record(
            transaction_id,
            Some(previous),
            None,
            RecordType::Commit,
            commit_sequence.to_le_bytes().to_vec(),
        )?;
        self.active.remove(&transaction_id);
        Ok(lsn)
    }

    /// Appends an abort-completion record.
    ///
    /// # Errors
    ///
    /// Returns [`WalError`] when the transaction is inactive or append fails.
    pub fn abort_transaction(&mut self, transaction_id: TransactionId) -> Result<Lsn, WalError> {
        self.finish_transaction(transaction_id, RecordType::Abort)
    }

    /// Appends a system checkpoint snapshot.
    ///
    /// # Errors
    ///
    /// Returns [`WalError`] when checkpoint encoding or append fails.
    pub fn append_checkpoint(&mut self, snapshot: &CheckpointSnapshot) -> Result<Lsn, WalError> {
        self.append_record(
            TransactionId(0),
            None,
            None,
            RecordType::Checkpoint,
            snapshot.encode()?,
        )
    }

    /// Durably flushes all appended records, allowing group commit.
    ///
    /// # Errors
    ///
    /// Returns [`WalError`] when durable synchronization fails.
    pub fn flush(&mut self) -> Result<Lsn, WalError> {
        let path = self.path.clone();
        self.file_mut()?
            .sync_data()
            .map_err(|source| WalError::Io {
                operation: "flush WAL",
                path,
                source,
            })?;
        self.durable_lsn = self.next_lsn;
        Ok(self.durable_lsn)
    }

    /// Reports whether the record starting at `lsn` is below the durable boundary.
    pub fn is_durable(&self, lsn: Lsn) -> bool {
        lsn < self.durable_lsn
    }

    /// Returns the complete validated in-memory record sequence.
    pub fn records(&self) -> &[WalRecord] {
        &self.records
    }

    /// Physically replaces the WAL prefix with its final durable clean checkpoint.
    ///
    /// The replacement keeps the checkpoint's absolute LSN as `base_lsn` and
    /// uses `.next`/`.previous` sidecars so opening can finish or roll back an
    /// interrupted rename sequence.
    ///
    /// # Errors
    ///
    /// Returns [`WalError`] unless the final record is a durable checkpoint with
    /// no active transactions, or when replacement I/O fails.
    pub fn recycle_to_clean_checkpoint(&mut self) -> Result<Lsn, WalError> {
        if !self.active.is_empty() {
            return Err(WalError::ActiveTransactionsDuringRecycle);
        }
        let checkpoint = self
            .records
            .last()
            .filter(|record| record.record_type == RecordType::Checkpoint)
            .cloned()
            .ok_or(WalError::CleanCheckpointRequired)?;
        let snapshot = CheckpointSnapshot::decode(&checkpoint.payload)?;
        if !snapshot.transactions.is_empty() || !self.is_durable(checkpoint.lsn) {
            return Err(WalError::CleanCheckpointRequired);
        }
        let bytes = checkpoint.encode()?;
        let next_path = sidecar_path(&self.path, "next");
        let previous_path = sidecar_path(&self.path, "previous");
        remove_if_exists(&next_path)?;
        remove_if_exists(&previous_path)?;
        let mut next = OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&next_path)
            .map_err(|source| WalError::Io {
                operation: "create recycled WAL",
                path: next_path.clone(),
                source,
            })?;
        next.write_all(&encode_header(
            self.database_uuid,
            self.segment_size,
            checkpoint.lsn,
        ))?;
        next.write_all(&bytes)?;
        next.sync_all()?;
        drop(next);
        sync_parent(&self.path)?;

        if let Some(file) = self.file.take() {
            let _ = FileExt::unlock(&file);
            drop(file);
        }
        if let Err(source) = std::fs::rename(&self.path, &previous_path) {
            let _ = remove_if_exists(&next_path);
            self.reopen_file()?;
            return Err(WalError::Io {
                operation: "retire prior WAL",
                path: self.path.clone(),
                source,
            });
        }
        if let Err(source) = std::fs::rename(&next_path, &self.path) {
            let _ = std::fs::rename(&previous_path, &self.path);
            self.reopen_file()?;
            return Err(WalError::Io {
                operation: "publish recycled WAL",
                path: self.path.clone(),
                source,
            });
        }
        if let Err(error) = sync_parent(&self.path) {
            self.reopen_file()?;
            return Err(error);
        }
        self.reopen_file()?;
        remove_if_exists(&previous_path)?;
        sync_parent(&self.path)?;
        self.base_lsn = checkpoint.lsn;
        self.next_lsn = Lsn(checkpoint
            .lsn
            .0
            .checked_add(u64::try_from(bytes.len()).map_err(|_| WalError::RecordTooLarge)?)
            .ok_or(WalError::LsnExhausted)?);
        self.durable_lsn = self.next_lsn;
        self.records = vec![checkpoint];
        self.seen_transactions.clear();
        Ok(self.base_lsn)
    }

    fn file_mut(&mut self) -> Result<&mut File, WalError> {
        self.file.as_mut().ok_or(WalError::WalFileUnavailable)
    }

    fn reopen_file(&mut self) -> Result<(), WalError> {
        let file = OpenOptions::new().read(true).write(true).open(&self.path)?;
        file.try_lock_exclusive()?;
        self.file = Some(file);
        Ok(())
    }

    fn finish_transaction(
        &mut self,
        transaction_id: TransactionId,
        record_type: RecordType,
    ) -> Result<Lsn, WalError> {
        let previous = self.active_lsn(transaction_id)?;
        let lsn = self.append_record(
            transaction_id,
            Some(previous),
            None,
            record_type,
            Vec::new(),
        )?;
        self.active.remove(&transaction_id);
        Ok(lsn)
    }

    fn active_lsn(&self, transaction_id: TransactionId) -> Result<Lsn, WalError> {
        self.active
            .get(&transaction_id)
            .copied()
            .ok_or(WalError::TransactionNotActive(transaction_id))
    }

    fn append_record(
        &mut self,
        transaction_id: TransactionId,
        previous_lsn: Option<Lsn>,
        page_id: Option<u64>,
        record_type: RecordType,
        payload: Vec<u8>,
    ) -> Result<Lsn, WalError> {
        let append_offset = (WAL_HEADER_SIZE as u64)
            .checked_add(self.next_lsn.0)
            .ok_or(WalError::LsnExhausted)?;
        // Remove bytes from a prior failed partial append before retrying at
        // the authoritative in-memory boundary.
        self.file_mut()?.set_len(append_offset)?;
        let provisional = WalRecord {
            lsn: self.next_lsn,
            transaction_id,
            previous_lsn,
            page_id,
            record_type,
            flags: 0,
            payload,
        };
        let provisional_bytes = provisional.encode()?;
        let record_length =
            u64::try_from(provisional_bytes.len()).map_err(|_| WalError::RecordTooLarge)?;
        if record_length > self.segment_size {
            return Err(WalError::RecordTooLarge);
        }
        let segment_offset = self.next_lsn.0 % self.segment_size;
        if segment_offset + record_length > self.segment_size {
            let padding = self.segment_size - segment_offset;
            let physical = WAL_HEADER_SIZE as u64 + self.next_lsn.0 - self.base_lsn.0;
            self.file_mut()?.seek(SeekFrom::Start(physical))?;
            write_zeroes(self.file_mut()?, padding)?;
            self.next_lsn.0 += padding;
        }
        let lsn = self.next_lsn;
        let record = WalRecord { lsn, ..provisional };
        let bytes = record.encode()?;
        let physical = WAL_HEADER_SIZE as u64 + lsn.0 - self.base_lsn.0;
        self.file_mut()?.seek(SeekFrom::Start(physical))?;
        self.file_mut()?.write_all(&bytes)?;
        self.next_lsn.0 = self
            .next_lsn
            .0
            .checked_add(u64::try_from(bytes.len()).map_err(|_| WalError::RecordTooLarge)?)
            .ok_or(WalError::LsnExhausted)?;
        self.records.push(record);
        Ok(lsn)
    }
}

impl Drop for Wal {
    fn drop(&mut self) {
        if let Some(file) = &self.file {
            let _ = FileExt::unlock(file);
        }
    }
}

fn encode_header(database_uuid: Uuid, segment_size: u64, base_lsn: Lsn) -> [u8; WAL_HEADER_SIZE] {
    let mut header = [0_u8; WAL_HEADER_SIZE];
    header[0..8].copy_from_slice(WAL_MAGIC);
    put_u16(&mut header, 8, WAL_MAJOR);
    put_u16(&mut header, 10, WAL_MINOR);
    put_u32(&mut header, 12, WAL_HEADER_SIZE_U32);
    header[16..32].copy_from_slice(database_uuid.as_bytes());
    put_u64(&mut header, 32, segment_size);
    put_u64(&mut header, 48, base_lsn.0);
    put_u32(&mut header, HEADER_CHECKSUM_OFFSET, 0);
    let checksum = crc32c::crc32c(&header);
    put_u32(&mut header, HEADER_CHECKSUM_OFFSET, checksum);
    header
}

fn read_header(file: &mut File) -> Result<(Uuid, u64, Lsn), WalError> {
    let mut header = [0_u8; WAL_HEADER_SIZE];
    file.seek(SeekFrom::Start(0))?;
    file.read_exact(&mut header)?;
    if &header[0..8] != WAL_MAGIC {
        return Err(WalError::InvalidHeader("magic mismatch"));
    }
    let major = get_u16(&header, 8);
    let minor = get_u16(&header, 10);
    if major != WAL_MAJOR || minor > WAL_MINOR {
        return Err(WalError::UnsupportedFormat { major, minor });
    }
    if usize::try_from(get_u32(&header, 12)).ok() != Some(WAL_HEADER_SIZE) {
        return Err(WalError::InvalidHeader("header size mismatch"));
    }
    let stored = get_u32(&header, HEADER_CHECKSUM_OFFSET);
    put_u32(&mut header, HEADER_CHECKSUM_OFFSET, 0);
    if crc32c::crc32c(&header) != stored {
        return Err(WalError::InvalidHeader("checksum mismatch"));
    }
    let uuid_bytes: [u8; 16] = header[16..32]
        .try_into()
        .map_err(|_| WalError::InvalidHeader("UUID truncated"))?;
    let segment_size = get_u64(&header, 32);
    validate_segment_size(segment_size)?;
    let base_lsn = if minor >= 2 {
        Lsn(get_u64(&header, 48))
    } else {
        Lsn(0)
    };
    Ok((Uuid::from_bytes(uuid_bytes), segment_size, base_lsn))
}

fn scan_records(file: &mut File, segment_size: u64, base_lsn: Lsn) -> Result<ScanReport, WalError> {
    let file_length = file.metadata()?.len();
    if file_length < WAL_HEADER_SIZE as u64 {
        return Err(WalError::InvalidHeader("file truncated"));
    }
    let data_length = file_length - WAL_HEADER_SIZE as u64;
    let mut physical_offset = 0_u64;
    let mut logical = base_lsn.0;
    let mut records = Vec::new();
    while physical_offset < data_length {
        let physical = WAL_HEADER_SIZE as u64 + physical_offset;
        let available = data_length - physical_offset;
        if available < 4 {
            return Ok(ScanReport {
                records,
                valid_file_length: physical,
                next_lsn: Lsn(logical),
                truncated_tail: true,
            });
        }
        file.seek(SeekFrom::Start(physical))?;
        let mut magic = [0_u8; 4];
        file.read_exact(&mut magic)?;
        if u32::from_le_bytes(magic) == 0 {
            let remaining_segment = segment_size - logical % segment_size;
            let check_length = available.min(remaining_segment);
            file.seek(SeekFrom::Start(physical))?;
            let mut padding =
                vec![0_u8; usize::try_from(check_length).map_err(|_| WalError::LsnExhausted)?];
            file.read_exact(&mut padding)?;
            if padding.iter().any(|byte| *byte != 0) {
                return Err(WalError::InvalidSegmentPadding(Lsn(logical)));
            }
            logical = logical
                .checked_add(remaining_segment)
                .ok_or(WalError::LsnExhausted)?;
            physical_offset = physical_offset
                .checked_add(check_length)
                .ok_or(WalError::LsnExhausted)?;
            continue;
        }
        if u32::from_le_bytes(magic) != RECORD_MAGIC {
            return Err(WalError::Record {
                lsn: Lsn(logical),
                source: RecordError::InvalidMagic,
            });
        }
        if available < RECORD_HEADER_SIZE as u64 {
            return Ok(ScanReport {
                records,
                valid_file_length: physical,
                next_lsn: Lsn(logical),
                truncated_tail: true,
            });
        }
        file.seek(SeekFrom::Start(physical))?;
        let mut header = [0_u8; RECORD_HEADER_SIZE];
        file.read_exact(&mut header)?;
        let total = u64::from(get_u32(&header, 8));
        if total < RECORD_HEADER_SIZE as u64
            || total % 8 != 0
            || total > segment_size - logical % segment_size
        {
            return Err(WalError::Record {
                lsn: Lsn(logical),
                source: RecordError::InvalidLength,
            });
        }
        if available < total {
            return Ok(ScanReport {
                records,
                valid_file_length: physical,
                next_lsn: Lsn(logical),
                truncated_tail: true,
            });
        }
        let mut bytes = vec![0_u8; usize::try_from(total).map_err(|_| WalError::RecordTooLarge)?];
        file.seek(SeekFrom::Start(physical))?;
        file.read_exact(&mut bytes)?;
        let record = WalRecord::decode(&bytes).map_err(|source| WalError::Record {
            lsn: Lsn(logical),
            source,
        })?;
        if record.lsn != Lsn(logical) {
            return Err(WalError::RecordLsnMismatch {
                expected: Lsn(logical),
                actual: record.lsn,
            });
        }
        records.push(record);
        logical = logical.checked_add(total).ok_or(WalError::LsnExhausted)?;
        physical_offset = physical_offset
            .checked_add(total)
            .ok_or(WalError::LsnExhausted)?;
    }
    Ok(ScanReport {
        records,
        valid_file_length: file_length,
        next_lsn: Lsn(logical),
        truncated_tail: false,
    })
}

fn validate_transaction_chains(
    records: &[WalRecord],
) -> Result<(HashMap<TransactionId, Lsn>, HashSet<TransactionId>), WalError> {
    let mut active = HashMap::new();
    let mut seen = HashSet::new();
    for record in records {
        match record.record_type {
            RecordType::Checkpoint if record.transaction_id == TransactionId(0) => continue,
            RecordType::Begin => {
                if record.transaction_id.0 == 0
                    || record.previous_lsn.is_some()
                    || !seen.insert(record.transaction_id)
                {
                    return Err(WalError::InvalidTransactionChain(record.transaction_id));
                }
                active.insert(record.transaction_id, record.lsn);
            }
            RecordType::Insert
            | RecordType::Update
            | RecordType::Delete
            | RecordType::Compensation => {
                let expected = active.get(&record.transaction_id).copied();
                if expected != record.previous_lsn {
                    return Err(WalError::InvalidTransactionChain(record.transaction_id));
                }
                active.insert(record.transaction_id, record.lsn);
            }
            RecordType::Commit | RecordType::Abort => {
                let expected = active.get(&record.transaction_id).copied();
                if expected != record.previous_lsn {
                    return Err(WalError::InvalidTransactionChain(record.transaction_id));
                }
                active.remove(&record.transaction_id);
            }
            RecordType::Checkpoint => {
                return Err(WalError::InvalidTransactionChain(record.transaction_id));
            }
        }
    }
    Ok((active, seen))
}

fn validate_segment_size(segment_size: u64) -> Result<(), WalError> {
    if segment_size < MIN_SEGMENT_SIZE || !segment_size.is_power_of_two() {
        return Err(WalError::InvalidSegmentSize(segment_size));
    }
    Ok(())
}

fn sidecar_path(path: &Path, suffix: &str) -> PathBuf {
    let mut value = path.as_os_str().to_os_string();
    value.push(format!(".{suffix}"));
    PathBuf::from(value)
}

fn remove_if_exists(path: &Path) -> Result<(), WalError> {
    match std::fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(source) if source.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(source) => Err(WalError::Io {
            operation: "remove WAL sidecar",
            path: path.to_path_buf(),
            source,
        }),
    }
}

fn sync_parent(path: &Path) -> Result<(), WalError> {
    let parent = path
        .parent()
        .ok_or(WalError::InvalidHeader("WAL path has no parent"))?;
    File::open(parent)?.sync_all()?;
    Ok(())
}

fn recover_recycle_files(path: &Path) -> Result<(), WalError> {
    let next = sidecar_path(path, "next");
    let previous = sidecar_path(path, "previous");
    if path.exists() {
        remove_if_exists(&next)?;
        remove_if_exists(&previous)?;
        return Ok(());
    }
    if next.exists() {
        std::fs::rename(&next, path)?;
        remove_if_exists(&previous)?;
        sync_parent(path)?;
        return Ok(());
    }
    if previous.exists() {
        std::fs::rename(&previous, path)?;
        sync_parent(path)?;
    }
    Ok(())
}

fn write_zeroes(file: &mut File, mut length: u64) -> Result<(), WalError> {
    const ZEROES: [u8; 4096] = [0; 4096];
    while length > 0 {
        let chunk =
            usize::try_from(length.min(ZEROES.len() as u64)).map_err(|_| WalError::LsnExhausted)?;
        file.write_all(&ZEROES[..chunk])?;
        length -= chunk as u64;
    }
    Ok(())
}

/// WAL lifecycle, durability, or validation failure.
#[derive(Debug)]
pub enum WalError {
    /// Contextual filesystem error.
    Io {
        /// Operation attempted.
        operation: &'static str,
        /// WAL path.
        path: PathBuf,
        /// Operating-system error.
        source: io::Error,
    },
    /// I/O after the file is already open.
    FileIo(io::Error),
    /// Header semantic failure.
    InvalidHeader(&'static str),
    /// Incompatible WAL format.
    UnsupportedFormat {
        /// Major version.
        major: u16,
        /// Minor version.
        minor: u16,
    },
    /// WAL belongs to another database.
    DatabaseMismatch {
        /// Requested UUID.
        expected: Uuid,
        /// Stored UUID.
        actual: Uuid,
    },
    /// Segment size is unsupported.
    InvalidSegmentSize(u64),
    /// Record validation failed at an LSN.
    Record {
        /// Record position.
        lsn: Lsn,
        /// Validation failure.
        source: RecordError,
    },
    /// Encoded LSN differs from physical position.
    RecordLsnMismatch {
        /// Physical position.
        expected: Lsn,
        /// Encoded position.
        actual: Lsn,
    },
    /// Segment padding contains non-zero bytes.
    InvalidSegmentPadding(Lsn),
    /// Record is larger than a segment or format bound.
    RecordTooLarge,
    /// Logical WAL address space is exhausted.
    LsnExhausted,
    /// Transaction ID zero is reserved for system records.
    ReservedTransactionId,
    /// Transaction ID has already appeared in this WAL.
    TransactionAlreadyExists(TransactionId),
    /// Transaction is not active.
    TransactionNotActive(TransactionId),
    /// Page-delta API received a non-page record type.
    InvalidPageRecordType(RecordType),
    /// Transaction previous-LSN linkage is inconsistent.
    InvalidTransactionChain(TransactionId),
    /// Clean recycling was attempted with unfinished transactions.
    ActiveTransactionsDuringRecycle,
    /// Physical recycling requires a final durable clean checkpoint.
    CleanCheckpointRequired,
    /// WAL file handle is temporarily unavailable during replacement.
    WalFileUnavailable,
    /// Record payload encoding failed.
    Encoding(RecordError),
}

impl fmt::Display for WalError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io {
                operation,
                path,
                source,
            } => write!(formatter, "{operation} '{}': {source}", path.display()),
            Self::FileIo(source) => source.fmt(formatter),
            Self::InvalidHeader(reason) => write!(formatter, "invalid WAL header: {reason}"),
            Self::UnsupportedFormat { major, minor } => {
                write!(formatter, "unsupported WAL format {major}.{minor}")
            }
            Self::DatabaseMismatch { expected, actual } => write!(
                formatter,
                "WAL database UUID {actual} does not match {expected}"
            ),
            Self::InvalidSegmentSize(size) => write!(formatter, "invalid WAL segment size {size}"),
            Self::Record { lsn, source } => {
                write!(formatter, "invalid WAL record at LSN {}: {source}", lsn.0)
            }
            Self::RecordLsnMismatch { expected, actual } => write!(
                formatter,
                "WAL record at {} encodes LSN {}",
                expected.0, actual.0
            ),
            Self::InvalidSegmentPadding(lsn) => {
                write!(formatter, "invalid WAL segment padding at LSN {}", lsn.0)
            }
            Self::RecordTooLarge => write!(formatter, "WAL record exceeds its segment"),
            Self::LsnExhausted => write!(formatter, "WAL LSN space exhausted"),
            Self::ReservedTransactionId => write!(formatter, "transaction ID zero is reserved"),
            Self::TransactionAlreadyExists(tx) => {
                write!(formatter, "transaction {} already exists", tx.0)
            }
            Self::TransactionNotActive(tx) => {
                write!(formatter, "transaction {} is not active", tx.0)
            }
            Self::InvalidPageRecordType(kind) => {
                write!(formatter, "record type {kind:?} is not a page delta")
            }
            Self::InvalidTransactionChain(tx) => {
                write!(formatter, "invalid WAL chain for transaction {}", tx.0)
            }
            Self::ActiveTransactionsDuringRecycle => {
                write!(formatter, "cannot recycle WAL with active transactions")
            }
            Self::CleanCheckpointRequired => {
                write!(
                    formatter,
                    "WAL recycling requires a final durable clean checkpoint"
                )
            }
            Self::WalFileUnavailable => write!(formatter, "WAL file is temporarily unavailable"),
            Self::Encoding(source) => source.fmt(formatter),
        }
    }
}

impl Error for WalError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Io { source, .. } | Self::FileIo(source) => Some(source),
            Self::Record { source, .. } | Self::Encoding(source) => Some(source),
            _ => None,
        }
    }
}

impl From<io::Error> for WalError {
    fn from(value: io::Error) -> Self {
        Self::FileIo(value)
    }
}
impl From<RecordError> for WalError {
    fn from(value: RecordError) -> Self {
        Self::Encoding(value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::RecoveryAnalysis;

    fn delta(size: usize) -> PageDelta {
        PageDelta {
            offset: 20,
            redo: vec![7; size],
            undo: vec![3; size],
        }
    }

    #[test]
    fn transaction_chains_reopen_and_group_flush() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("database.coh-wal");
        let database_uuid = Uuid::new_v4();
        let commit_one;
        let commit_two;
        {
            let mut wal = Wal::create(&path, database_uuid, WalOptions::default()).unwrap();
            wal.begin_transaction(TransactionId(1)).unwrap();
            wal.append_page_delta(TransactionId(1), 9, RecordType::Update, &delta(8))
                .unwrap();
            commit_one = wal.commit_transaction(TransactionId(1)).unwrap();
            wal.begin_transaction(TransactionId(2)).unwrap();
            commit_two = wal.commit_transaction(TransactionId(2)).unwrap();
            assert!(!wal.is_durable(commit_one));
            assert!(!wal.is_durable(commit_two));
            let boundary = wal.flush().unwrap();
            assert!(boundary > commit_two);
            assert!(wal.is_durable(commit_one));
            assert!(wal.is_durable(commit_two));
        }
        let (wal, report) = Wal::open(path, database_uuid).unwrap();
        assert!(!report.truncated_tail);
        assert_eq!(wal.records().len(), 5);
        assert!(RecoveryAnalysis::analyze(wal.records())
            .unwrap()
            .loser_transactions()
            .is_empty());
    }

    #[test]
    fn records_roll_to_next_logical_segment() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("segments.coh-wal");
        let database_uuid = Uuid::new_v4();
        let mut wal = Wal::create(&path, database_uuid, WalOptions { segment_size: 512 }).unwrap();
        wal.begin_transaction(TransactionId(1)).unwrap();
        let update = wal
            .append_page_delta(TransactionId(1), 3, RecordType::Update, &delta(200))
            .unwrap();
        assert_eq!(update, Lsn(512));
        wal.flush().unwrap();
        drop(wal);
        let (reopened, _) = Wal::open(path, database_uuid).unwrap();
        assert_eq!(reopened.records().len(), 2);
        assert_eq!(reopened.records()[1].lsn, Lsn(512));
    }

    #[test]
    fn incomplete_final_record_is_truncated_on_open() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("torn.coh-wal");
        let database_uuid = Uuid::new_v4();
        {
            let mut wal = Wal::create(&path, database_uuid, WalOptions::default()).unwrap();
            wal.begin_transaction(TransactionId(1)).unwrap();
            wal.flush().unwrap();
        }
        let torn = WalRecord {
            lsn: Lsn(64),
            transaction_id: TransactionId(1),
            previous_lsn: Some(Lsn(0)),
            page_id: Some(2),
            record_type: RecordType::Update,
            flags: 0,
            payload: delta(8).encode().unwrap(),
        }
        .encode()
        .unwrap();
        let mut file = OpenOptions::new().append(true).open(&path).unwrap();
        file.write_all(&torn[..20]).unwrap();
        file.sync_all().unwrap();
        drop(file);

        let (wal, report) = Wal::open(&path, database_uuid).unwrap();
        assert!(report.truncated_tail);
        assert_eq!(wal.records().len(), 1);
        assert_eq!(
            std::fs::metadata(path).unwrap().len(),
            WAL_HEADER_SIZE as u64 + 64
        );
    }

    #[test]
    fn complete_checksum_failure_is_not_tail_repaired() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("corrupt.coh-wal");
        let database_uuid = Uuid::new_v4();
        {
            let mut wal = Wal::create(&path, database_uuid, WalOptions::default()).unwrap();
            wal.begin_transaction(TransactionId(1)).unwrap();
            wal.flush().unwrap();
        }
        let mut file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path)
            .unwrap();
        file.seek(SeekFrom::Start(WAL_HEADER_SIZE as u64 + 20))
            .unwrap();
        file.write_all(&[0xff]).unwrap();
        file.sync_all().unwrap();
        drop(file);
        assert!(matches!(
            Wal::open(path, database_uuid),
            Err(WalError::Record { .. })
        ));
    }

    #[test]
    fn nonzero_base_preserves_absolute_lsns_across_reopen_and_append() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("recycled.coh-wal");
        let database_uuid = Uuid::new_v4();
        let checkpoint;
        {
            let mut wal = Wal::create(&path, database_uuid, WalOptions::default()).unwrap();
            wal.begin_transaction(TransactionId(1)).unwrap();
            wal.commit_transaction_with_sequence(TransactionId(1), 1)
                .unwrap();
            wal.append_checkpoint(&CheckpointSnapshot {
                transactions: Vec::new(),
                dirty_pages: Vec::new(),
                next_transaction_id: 2,
                published_commit_sequence: 1,
                outcomes: vec![crate::TransactionOutcome {
                    transaction_id: TransactionId(1),
                    commit_sequence: 1,
                }],
            })
            .unwrap();
            wal.flush().unwrap();
            checkpoint = wal.records().last().unwrap().clone();
        }
        let checkpoint_bytes = checkpoint.encode().unwrap();
        let mut file = OpenOptions::new()
            .read(true)
            .write(true)
            .truncate(true)
            .open(&path)
            .unwrap();
        file.write_all(&encode_header(
            database_uuid,
            WalOptions::default().segment_size,
            checkpoint.lsn,
        ))
        .unwrap();
        file.write_all(&checkpoint_bytes).unwrap();
        file.sync_all().unwrap();
        drop(file);

        let (mut wal, _) = Wal::open(&path, database_uuid).unwrap();
        assert_eq!(wal.base_lsn(), checkpoint.lsn);
        assert_eq!(wal.records(), &[checkpoint.clone()]);
        let begin = wal.begin_transaction(TransactionId(2)).unwrap();
        assert_eq!(
            begin,
            Lsn(checkpoint.lsn.0 + u64::try_from(checkpoint_bytes.len()).unwrap())
        );
        wal.abort_transaction(TransactionId(2)).unwrap();
        wal.flush().unwrap();
        drop(wal);
        let (reopened, _) = Wal::open(path, database_uuid).unwrap();
        assert_eq!(reopened.base_lsn(), checkpoint.lsn);
        assert_eq!(reopened.records().len(), 3);
    }

    #[test]
    fn clean_checkpoint_recycling_physically_removes_the_prefix() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("compact.coh-wal");
        let database_uuid = Uuid::new_v4();
        let mut wal = Wal::create(&path, database_uuid, WalOptions::default()).unwrap();
        wal.begin_transaction(TransactionId(1)).unwrap();
        wal.append_page_delta(TransactionId(1), 3, RecordType::Update, &delta(256))
            .unwrap();
        wal.commit_transaction_with_sequence(TransactionId(1), 1)
            .unwrap();
        let checkpoint = wal
            .append_checkpoint(&CheckpointSnapshot {
                transactions: Vec::new(),
                dirty_pages: Vec::new(),
                next_transaction_id: 2,
                published_commit_sequence: 1,
                outcomes: vec![crate::TransactionOutcome {
                    transaction_id: TransactionId(1),
                    commit_sequence: 1,
                }],
            })
            .unwrap();
        wal.flush().unwrap();
        let before = std::fs::metadata(&path).unwrap().len();
        assert_eq!(wal.recycle_to_clean_checkpoint().unwrap(), checkpoint);
        let after = std::fs::metadata(&path).unwrap().len();
        assert!(after < before);
        assert_eq!(wal.base_lsn(), checkpoint);
        assert_eq!(wal.records().len(), 1);
        wal.begin_transaction(TransactionId(2)).unwrap();
        wal.abort_transaction(TransactionId(2)).unwrap();
        wal.flush().unwrap();
        drop(wal);

        let (reopened, _) = Wal::open(path, database_uuid).unwrap();
        assert_eq!(reopened.base_lsn(), checkpoint);
        assert_eq!(reopened.records().len(), 3);
    }

    #[test]
    fn open_finishes_an_interrupted_sidecar_replacement() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("interrupted.coh-wal");
        let next_path = sidecar_path(&path, "next");
        let previous_path = sidecar_path(&path, "previous");
        let database_uuid = Uuid::new_v4();
        {
            let mut old = Wal::create(&path, database_uuid, WalOptions::default()).unwrap();
            old.begin_transaction(TransactionId(1)).unwrap();
            old.abort_transaction(TransactionId(1)).unwrap();
            old.flush().unwrap();
        }
        {
            let mut next = Wal::create(&next_path, database_uuid, WalOptions::default()).unwrap();
            next.begin_transaction(TransactionId(2)).unwrap();
            next.abort_transaction(TransactionId(2)).unwrap();
            next.flush().unwrap();
        }
        std::fs::rename(&path, &previous_path).unwrap();
        let (wal, _) = Wal::open(&path, database_uuid).unwrap();
        assert!(path.exists());
        assert!(!next_path.exists());
        assert!(!previous_path.exists());
        assert_eq!(wal.records()[0].transaction_id, TransactionId(2));
    }
}
