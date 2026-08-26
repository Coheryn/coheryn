use coheryn_storage::DatabaseFile;
use coheryn_wal::{RecordType, Wal};
use std::error::Error;
use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

const MANIFEST_MAGIC: [u8; 8] = *b"COHBAK01";
const MANIFEST_SIZE: usize = 64;
const DATABASE_NAME: &str = "database.coh";
const WAL_NAME: &str = "database.coh-wal";
const MANIFEST_NAME: &str = "manifest.coh";
static STAGING_ID: AtomicU64 = AtomicU64::new(1);

/// Summary of an atomically published backup bundle.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BackupReport {
    /// Published bundle directory.
    pub bundle_path: PathBuf,
    /// Clean checkpoint captured by both files.
    pub checkpoint_lsn: u64,
    /// Database bytes copied into the bundle.
    pub database_bytes: u64,
    /// WAL bytes copied into the bundle.
    pub wal_bytes: u64,
}

/// Summary of a validated restore publication.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RestoreReport {
    /// Newly published database path.
    pub database_path: PathBuf,
    /// Clean checkpoint restored from the bundle.
    pub checkpoint_lsn: u64,
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct Manifest {
    database_uuid: [u8; 16],
    checkpoint_lsn: u64,
    database_bytes: u64,
    wal_bytes: u64,
    database_checksum: u32,
    wal_checksum: u32,
}

/// Backup bundle creation or restore validation failure.
#[derive(Debug)]
pub enum BackupError {
    /// A source, staging, or destination I/O operation failed.
    Io {
        /// Operation being attempted.
        operation: &'static str,
        /// Path involved in the failure.
        path: PathBuf,
        /// Operating-system error.
        source: io::Error,
    },
    /// The requested publication target already exists.
    DestinationExists(PathBuf),
    /// The manifest or its files violate the backup format contract.
    InvalidBundle(&'static str),
    /// The database file failed physical validation.
    Storage(coheryn_storage::StorageError),
    /// The WAL failed structural or database-identity validation.
    Wal(coheryn_wal::WalError),
}

impl fmt::Display for BackupError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io {
                operation,
                path,
                source,
            } => write!(
                formatter,
                "cannot {operation} '{}': {source}",
                path.display()
            ),
            Self::DestinationExists(path) => {
                write!(
                    formatter,
                    "backup/restore destination '{}' already exists",
                    path.display()
                )
            }
            Self::InvalidBundle(reason) => write!(formatter, "invalid backup bundle: {reason}"),
            Self::Storage(source) => source.fmt(formatter),
            Self::Wal(source) => source.fmt(formatter),
        }
    }
}

impl Error for BackupError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Io { source, .. } => Some(source),
            Self::Storage(source) => Some(source),
            Self::Wal(source) => Some(source),
            Self::DestinationExists(_) | Self::InvalidBundle(_) => None,
        }
    }
}

impl From<coheryn_storage::StorageError> for BackupError {
    fn from(value: coheryn_storage::StorageError) -> Self {
        Self::Storage(value)
    }
}

impl From<coheryn_wal::WalError> for BackupError {
    fn from(value: coheryn_wal::WalError) -> Self {
        Self::Wal(value)
    }
}

pub(crate) fn create_bundle(
    database_path: &Path,
    bundle_path: &Path,
    database_uuid: [u8; 16],
    checkpoint_lsn: u64,
) -> Result<BackupReport, BackupError> {
    ensure_absent(bundle_path)?;
    let parent = parent_directory(bundle_path);
    let staging = create_staging_directory(parent, "backup")?;
    let result = (|| {
        let database_copy = staging.join(DATABASE_NAME);
        let wal_copy = staging.join(WAL_NAME);
        copy_and_sync(database_path, &database_copy)?;
        copy_and_sync(&wal_path(database_path), &wal_copy)?;
        let (database_bytes, database_checksum) = checksum(&database_copy)?;
        let (wal_bytes, wal_checksum) = checksum(&wal_copy)?;
        let manifest = Manifest {
            database_uuid,
            checkpoint_lsn,
            database_bytes,
            wal_bytes,
            database_checksum,
            wal_checksum,
        };
        write_manifest(&staging.join(MANIFEST_NAME), &manifest)?;
        sync_directory(&staging)?;
        fs::rename(&staging, bundle_path)
            .map_err(|source| io_error("publish backup bundle", bundle_path, source))?;
        sync_directory(parent)?;
        Ok(BackupReport {
            bundle_path: bundle_path.to_path_buf(),
            checkpoint_lsn,
            database_bytes,
            wal_bytes,
        })
    })();
    if result.is_err() {
        let _ = fs::remove_dir_all(&staging);
    }
    result
}

pub(crate) fn ensure_bundle_destination(path: &Path) -> Result<(), BackupError> {
    ensure_absent(path)
}

pub(crate) fn restore_bundle(
    bundle_path: &Path,
    database_path: &Path,
) -> Result<RestoreReport, BackupError> {
    ensure_absent(database_path)?;
    let destination_wal = wal_path(database_path);
    ensure_absent(&destination_wal)?;
    let manifest = validate_bundle(bundle_path)?;
    let parent = parent_directory(database_path);
    let staging = unique_staging_path(parent, "restore");
    let staging_wal = wal_path(&staging);
    let result = (|| {
        copy_and_sync(&bundle_path.join(DATABASE_NAME), &staging)?;
        copy_and_sync(&bundle_path.join(WAL_NAME), &staging_wal)?;
        validate_pair(&staging, &manifest)?;
        fs::rename(&staging_wal, &destination_wal)
            .map_err(|source| io_error("publish restored WAL", &destination_wal, source))?;
        if let Err(source) = fs::rename(&staging, database_path) {
            let _ = fs::remove_file(&destination_wal);
            return Err(io_error("publish restored database", database_path, source));
        }
        sync_directory(parent)?;
        Ok(RestoreReport {
            database_path: database_path.to_path_buf(),
            checkpoint_lsn: manifest.checkpoint_lsn,
        })
    })();
    if result.is_err() {
        let _ = fs::remove_file(&staging);
        let _ = fs::remove_file(&staging_wal);
    }
    result
}

fn validate_bundle(bundle_path: &Path) -> Result<Manifest, BackupError> {
    let manifest = read_manifest(&bundle_path.join(MANIFEST_NAME))?;
    let database_path = bundle_path.join(DATABASE_NAME);
    let wal_path = bundle_path.join(WAL_NAME);
    let (database_bytes, database_checksum) = checksum(&database_path)?;
    let (wal_bytes, wal_checksum) = checksum(&wal_path)?;
    if database_bytes != manifest.database_bytes || wal_bytes != manifest.wal_bytes {
        return Err(BackupError::InvalidBundle(
            "file length does not match manifest",
        ));
    }
    if database_checksum != manifest.database_checksum || wal_checksum != manifest.wal_checksum {
        return Err(BackupError::InvalidBundle(
            "file checksum does not match manifest",
        ));
    }
    validate_pair(&database_path, &manifest)?;
    Ok(manifest)
}

fn validate_pair(database_path: &Path, manifest: &Manifest) -> Result<(), BackupError> {
    let mut database = DatabaseFile::open(database_path)?;
    if database.metadata().database_uuid.as_bytes() != &manifest.database_uuid {
        return Err(BackupError::InvalidBundle(
            "database UUID does not match manifest",
        ));
    }
    if database.metadata().checkpoint_lsn != manifest.checkpoint_lsn {
        return Err(BackupError::InvalidBundle(
            "database checkpoint does not match manifest",
        ));
    }
    database.integrity_check()?;
    let (wal, _) = Wal::open(wal_path(database_path), database.metadata().database_uuid)?;
    if !wal.records().iter().any(|record| {
        record.record_type == RecordType::Checkpoint && record.lsn.0 == manifest.checkpoint_lsn
    }) {
        return Err(BackupError::InvalidBundle(
            "WAL does not contain the manifest checkpoint",
        ));
    }
    Ok(())
}

fn write_manifest(path: &Path, manifest: &Manifest) -> Result<(), BackupError> {
    let mut bytes = [0_u8; MANIFEST_SIZE];
    bytes[..8].copy_from_slice(&MANIFEST_MAGIC);
    bytes[8..24].copy_from_slice(&manifest.database_uuid);
    bytes[24..32].copy_from_slice(&manifest.checkpoint_lsn.to_le_bytes());
    bytes[32..40].copy_from_slice(&manifest.database_bytes.to_le_bytes());
    bytes[40..48].copy_from_slice(&manifest.wal_bytes.to_le_bytes());
    bytes[48..52].copy_from_slice(&manifest.database_checksum.to_le_bytes());
    bytes[52..56].copy_from_slice(&manifest.wal_checksum.to_le_bytes());
    let manifest_checksum = crc32c::crc32c(&bytes[..60]);
    bytes[60..64].copy_from_slice(&manifest_checksum.to_le_bytes());
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|source| io_error("create backup manifest", path, source))?;
    file.write_all(&bytes)
        .map_err(|source| io_error("write backup manifest", path, source))?;
    file.sync_all()
        .map_err(|source| io_error("sync backup manifest", path, source))
}

fn read_manifest(path: &Path) -> Result<Manifest, BackupError> {
    let mut file =
        File::open(path).map_err(|source| io_error("open backup manifest", path, source))?;
    let mut bytes = [0_u8; MANIFEST_SIZE];
    file.read_exact(&mut bytes)
        .map_err(|source| io_error("read backup manifest", path, source))?;
    let mut trailing = [0_u8; 1];
    if file
        .read(&mut trailing)
        .map_err(|source| io_error("read backup manifest", path, source))?
        != 0
    {
        return Err(BackupError::InvalidBundle("manifest length is invalid"));
    }
    if bytes[..8] != MANIFEST_MAGIC {
        return Err(BackupError::InvalidBundle(
            "manifest magic/version is unsupported",
        ));
    }
    if crc32c::crc32c(&bytes[..60]) != u32::from_le_bytes(bytes[60..64].try_into().unwrap()) {
        return Err(BackupError::InvalidBundle("manifest checksum is invalid"));
    }
    Ok(Manifest {
        database_uuid: bytes[8..24].try_into().unwrap(),
        checkpoint_lsn: u64::from_le_bytes(bytes[24..32].try_into().unwrap()),
        database_bytes: u64::from_le_bytes(bytes[32..40].try_into().unwrap()),
        wal_bytes: u64::from_le_bytes(bytes[40..48].try_into().unwrap()),
        database_checksum: u32::from_le_bytes(bytes[48..52].try_into().unwrap()),
        wal_checksum: u32::from_le_bytes(bytes[52..56].try_into().unwrap()),
    })
}

fn checksum(path: &Path) -> Result<(u64, u32), BackupError> {
    let mut file = File::open(path).map_err(|source| io_error("open backup file", path, source))?;
    let mut buffer = [0_u8; 64 * 1024];
    let mut bytes = 0_u64;
    let mut checksum = 0_u32;
    loop {
        let read = file
            .read(&mut buffer)
            .map_err(|source| io_error("checksum backup file", path, source))?;
        if read == 0 {
            break;
        }
        bytes = bytes
            .checked_add(u64::try_from(read).unwrap())
            .ok_or(BackupError::InvalidBundle("backup file is too large"))?;
        checksum = crc32c::crc32c_append(checksum, &buffer[..read]);
    }
    Ok((bytes, checksum))
}

fn copy_and_sync(source: &Path, destination: &Path) -> Result<(), BackupError> {
    fs::copy(source, destination)
        .map_err(|source_error| io_error("copy backup file", source, source_error))?;
    OpenOptions::new()
        .read(true)
        .write(true)
        .open(destination)
        .and_then(|file| file.sync_all())
        .map_err(|source| io_error("sync copied file", destination, source))
}

fn ensure_absent(path: &Path) -> Result<(), BackupError> {
    match fs::symlink_metadata(path) {
        Ok(_) => Err(BackupError::DestinationExists(path.to_path_buf())),
        Err(source) if source.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(source) => Err(io_error("inspect destination", path, source)),
    }
}

fn create_staging_directory(parent: &Path, purpose: &str) -> Result<PathBuf, BackupError> {
    for _ in 0..32 {
        let path = unique_staging_path(parent, purpose);
        match fs::create_dir(&path) {
            Ok(()) => return Ok(path),
            Err(source) if source.kind() == io::ErrorKind::AlreadyExists => {}
            Err(source) => return Err(io_error("create staging directory", &path, source)),
        }
    }
    Err(BackupError::InvalidBundle(
        "cannot allocate a unique staging path",
    ))
}

fn unique_staging_path(parent: &Path, purpose: &str) -> PathBuf {
    let id = STAGING_ID.fetch_add(1, Ordering::Relaxed);
    parent.join(format!(".coheryn-{purpose}-{}-{id}", std::process::id()))
}

fn parent_directory(path: &Path) -> &Path {
    path.parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
}

fn wal_path(database_path: &Path) -> PathBuf {
    let mut value = database_path.as_os_str().to_os_string();
    value.push("-wal");
    PathBuf::from(value)
}

fn sync_directory(path: &Path) -> Result<(), BackupError> {
    File::open(path)
        .and_then(|directory| directory.sync_all())
        .map_err(|source| io_error("sync directory", path, source))
}

fn io_error(operation: &'static str, path: &Path, source: io::Error) -> BackupError {
    BackupError::Io {
        operation,
        path: path.to_path_buf(),
        source,
    }
}
