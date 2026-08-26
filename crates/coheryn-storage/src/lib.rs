//! Portable Coheryn database-file management.
//!
//! This crate owns persistent file-format decisions. Higher layers must not
//! write directly to the database file.

use coheryn_page::{
    encode_page, validate_page, PageError, PageHeader, PageId, PageType, PAGE_HEADER_SIZE,
};
use fs2::FileExt;
use std::error::Error;
use std::fmt;
use std::fs::{File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use uuid::Uuid;

const DATABASE_MAGIC: &[u8; 8] = b"COHERYN\0";
const FORMAT_MAJOR: u16 = 0;
const FORMAT_MINOR: u16 = 1;
const SUPERBLOCK_PAYLOAD_SIZE: usize = 96;
const SUPERBLOCK_COUNT: u64 = 2;
const CHECKSUM_CRC32C: u16 = 1;
const ENGINE_VERSION: (u16, u16, u16) = (0, 1, 0);
const FREE_SPACE_MAGIC: u32 = u32::from_le_bytes(*b"COHF");
const FREE_SPACE_VERSION: u16 = 1;
const FREE_SPACE_HEADER_SIZE: usize = 32;

/// Page sizes supported by format version 0.1.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum PageSize {
    /// 4 KiB pages.
    KiB4 = 4 * 1024,
    /// Recommended 8 KiB pages.
    KiB8 = 8 * 1024,
    /// 16 KiB pages.
    KiB16 = 16 * 1024,
    /// 32 KiB pages.
    KiB32 = 32 * 1024,
}

impl PageSize {
    /// Returns the encoded byte size.
    pub const fn bytes(self) -> usize {
        self as usize
    }

    fn from_u32(value: u32) -> Result<Self, StorageError> {
        match value {
            4096 => Ok(Self::KiB4),
            8192 => Ok(Self::KiB8),
            16384 => Ok(Self::KiB16),
            32768 => Ok(Self::KiB32),
            other => Err(StorageError::UnsupportedPageSize(other)),
        }
    }

    const fn candidates() -> [Self; 4] {
        [Self::KiB4, Self::KiB8, Self::KiB16, Self::KiB32]
    }
}

impl Default for PageSize {
    fn default() -> Self {
        Self::KiB8
    }
}

/// Options used only when a new database file is created.
#[derive(Clone, Copy, Debug, Default)]
pub struct CreateOptions {
    /// Physical database page size.
    pub page_size: PageSize,
    /// Persistent feature bitmap. Unknown required bits prevent opening.
    pub feature_bits: u64,
}

/// Stable metadata read from the newest valid superblock.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DatabaseMetadata {
    /// On-disk format version.
    pub format_version: FormatVersion,
    /// Unique database identity.
    pub database_uuid: Uuid,
    /// Physical page size.
    pub page_size: PageSize,
    /// Enabled persistent format features.
    pub feature_bits: u64,
    /// Root page of the system catalog, or zero before catalog bootstrap.
    pub catalog_root: PageId,
    /// Root page of free-space metadata, or zero before bootstrap.
    pub free_space_root: PageId,
    /// Durable checkpoint LSN.
    pub checkpoint_lsn: u64,
    /// Number of allocated physical pages.
    pub page_count: u64,
    /// Latest committed superblock generation.
    pub generation: u64,
}

/// On-disk major/minor format identifier.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FormatVersion {
    /// Compatibility-breaking version.
    pub major: u16,
    /// Backward-compatible format revision.
    pub minor: u16,
}

/// Result of a complete physical integrity scan.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct IntegrityReport {
    /// Number of allocated pages checked.
    pub pages_checked: u64,
    /// Superblock generation used as authoritative metadata.
    pub selected_generation: u64,
}

/// Consistent allocator state used by ownership-aware global reclamation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AllocationSnapshot {
    /// Published physical allocation boundary.
    pub page_count: u64,
    /// Current system-catalog root.
    pub catalog_root: PageId,
    /// Current free-space metadata root.
    pub free_space_root: PageId,
    /// Sorted physical pages already available for reuse.
    pub free_pages: Vec<PageId>,
}

/// An exclusively opened Coheryn database file.
pub struct DatabaseFile {
    path: PathBuf,
    file: File,
    metadata: DatabaseMetadata,
}

/// Page-level storage contract consumed by the buffer manager.
///
/// Implementations must preserve physical page identity and must not publish a
/// newly allocated page ID until its bytes are durable and root metadata can
/// recover the allocation boundary.
pub trait PageStore: Send {
    /// Returns the fixed physical page size.
    fn page_size(&self) -> usize;

    /// Returns the number of pages currently published by durable metadata.
    fn page_count(&self) -> u64;

    /// Reads and validates one allocated physical page.
    ///
    /// # Errors
    ///
    /// Returns [`StorageError`] for an out-of-range ID, I/O failure, or page
    /// integrity failure.
    fn read_page(&mut self, page_id: PageId) -> Result<Vec<u8>, StorageError>;

    /// Writes one complete, already-checksummed physical page.
    ///
    /// # Errors
    ///
    /// Returns [`StorageError`] for reserved/out-of-range pages, invalid size
    /// or identity, corruption, or I/O failure.
    fn write_page(&mut self, page_id: PageId, page: &[u8]) -> Result<(), StorageError>;

    /// Allocates and durably publishes a zero-payload page.
    ///
    /// # Errors
    ///
    /// Returns [`StorageError`] when page ID arithmetic, data persistence, or
    /// superblock publication fails.
    fn allocate_page(&mut self, page_type: PageType) -> Result<PageId, StorageError>;

    /// Retires an unreachable, clean, unpinned page into durable free space.
    ///
    /// Implementations that do not support physical reuse may retain the
    /// default fail-closed behavior.
    ///
    /// # Errors
    ///
    /// Returns [`StorageError`] when the page is reserved, invalid, already
    /// free, or free-space publication fails.
    fn release_page(&mut self, page_id: PageId) -> Result<(), StorageError> {
        Err(StorageError::PageReleaseUnsupported(page_id))
    }

    /// Copy-on-write publishes an opaque system-catalog snapshot.
    ///
    /// # Errors
    ///
    /// Returns [`StorageError`] when unsupported or durable root publication fails.
    fn publish_catalog(&mut self, _payload: &[u8]) -> Result<PageId, StorageError> {
        Err(StorageError::CatalogPublicationUnsupported)
    }

    /// Publishes an already durable catalog page as the authoritative root.
    ///
    /// Multi-page catalogs use this after writing and synchronizing an
    /// immutable page graph. Implementations must validate that `root` names
    /// an allocated catalog page before rotating durable metadata.
    ///
    /// # Errors
    ///
    /// Returns [`StorageError`] when unsupported, invalid, or when durable root
    /// publication fails.
    fn publish_catalog_root(&mut self, _root: PageId) -> Result<(), StorageError> {
        Err(StorageError::CatalogPublicationUnsupported)
    }

    /// Returns a consistent view of roots and pages already marked free.
    ///
    /// # Errors
    ///
    /// Returns [`StorageError`] when free-space metadata is corrupt.
    fn allocation_snapshot(&mut self) -> Result<AllocationSnapshot, StorageError> {
        Ok(AllocationSnapshot {
            page_count: self.page_count(),
            catalog_root: PageId(0),
            free_space_root: PageId(0),
            free_pages: Vec::new(),
        })
    }

    /// Publishes a durable transactional checkpoint boundary.
    ///
    /// This is a low-level primitive. Transactional callers must first flush
    /// pages and outcome state through the maintenance coordinator.
    ///
    /// # Errors
    ///
    /// Returns [`StorageError`] when this store cannot publish a checkpoint.
    fn publish_checkpoint(&mut self, _checkpoint_lsn: u64) -> Result<(), StorageError> {
        Err(StorageError::CheckpointPublicationUnsupported)
    }

    /// Makes earlier page writes durable.
    ///
    /// # Errors
    ///
    /// Returns [`StorageError`] when the operating system cannot synchronize
    /// database data.
    fn sync_pages(&mut self) -> Result<(), StorageError>;
}

impl DatabaseFile {
    /// Creates a new database and durably initializes both superblocks.
    ///
    /// # Errors
    ///
    /// Returns [`StorageError`] if the path already exists, locking or I/O
    /// fails, or the requested persistent options cannot be encoded.
    pub fn create(path: impl AsRef<Path>, options: CreateOptions) -> Result<Self, StorageError> {
        let path = path.as_ref().to_path_buf();
        let mut file = OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&path)
            .map_err(|source| StorageError::Io {
                operation: "create database",
                path: path.clone(),
                source,
            })?;
        file.try_lock_exclusive()
            .map_err(|source| StorageError::Io {
                operation: "lock new database",
                path: path.clone(),
                source,
            })?;

        let metadata = DatabaseMetadata {
            format_version: FormatVersion {
                major: FORMAT_MAJOR,
                minor: FORMAT_MINOR,
            },
            database_uuid: Uuid::new_v4(),
            page_size: options.page_size,
            feature_bits: options.feature_bits,
            catalog_root: PageId(0),
            free_space_root: PageId(0),
            checkpoint_lsn: 0,
            page_count: SUPERBLOCK_COUNT,
            generation: 1,
        };

        write_superblock(&mut file, PageId(0), &metadata)?;
        let mut backup = metadata.clone();
        backup.generation = 0;
        write_superblock(&mut file, PageId(1), &backup)?;
        file.sync_all().map_err(|source| StorageError::Io {
            operation: "sync new database",
            path: path.clone(),
            source,
        })?;

        Ok(Self {
            path,
            file,
            metadata,
        })
    }

    /// Opens an existing database and selects the newest valid superblock.
    ///
    /// # Errors
    ///
    /// Returns [`StorageError`] when the file cannot be opened or locked, no
    /// valid superblock survives, or metadata and physical length disagree.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, StorageError> {
        let path = path.as_ref().to_path_buf();
        let mut file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path)
            .map_err(|source| StorageError::Io {
                operation: "open database",
                path: path.clone(),
                source,
            })?;
        file.try_lock_exclusive()
            .map_err(|source| StorageError::Io {
                operation: "lock database",
                path: path.clone(),
                source,
            })?;

        let metadata = discover_superblock(&mut file)?;
        validate_file_length(&file, &metadata, &path)?;
        Ok(Self {
            path,
            file,
            metadata,
        })
    }

    /// Returns the selected durable metadata.
    pub fn metadata(&self) -> &DatabaseMetadata {
        &self.metadata
    }

    /// Advances and durably writes the next alternating superblock.
    ///
    /// # Errors
    ///
    /// Returns [`StorageError`] if generation arithmetic, writing, or durable
    /// synchronization fails.
    pub fn checkpoint(&mut self, checkpoint_lsn: u64) -> Result<(), StorageError> {
        let generation = self
            .metadata
            .generation
            .checked_add(1)
            .ok_or(StorageError::GenerationExhausted)?;
        let mut next = self.metadata.clone();
        next.generation = generation;
        next.checkpoint_lsn = checkpoint_lsn;
        self.publish_superblock(next, "sync checkpoint")
    }

    /// Validates every allocated physical page and both superblocks.
    ///
    /// # Errors
    ///
    /// Returns [`StorageError`] on an I/O failure or the first detected
    /// physical or metadata corruption.
    pub fn integrity_check(&mut self) -> Result<IntegrityReport, StorageError> {
        let page_size = self.metadata.page_size.bytes();
        let mut page = vec![0_u8; page_size];
        for page_number in 0..self.metadata.page_count {
            read_physical_page(&mut self.file, PageId(page_number), page_size, &mut page)?;
            validate_page(&page, Some(PageId(page_number)))?;
        }
        // Each redundant copy must be independently decodable for the database
        // to claim a clean integrity report.
        read_superblock(&mut self.file, self.metadata.page_size, PageId(0))?;
        read_superblock(&mut self.file, self.metadata.page_size, PageId(1))?;
        Ok(IntegrityReport {
            pages_checked: self.metadata.page_count,
            selected_generation: self.metadata.generation,
        })
    }

    fn publish_superblock(
        &mut self,
        next: DatabaseMetadata,
        sync_operation: &'static str,
    ) -> Result<(), StorageError> {
        let target = if next.generation % SUPERBLOCK_COUNT == 0 {
            PageId(1)
        } else {
            PageId(0)
        };
        write_superblock(&mut self.file, target, &next)?;
        self.file.sync_all().map_err(|source| StorageError::Io {
            operation: sync_operation,
            path: self.path.clone(),
            source,
        })?;
        self.metadata = next;
        Ok(())
    }
}

impl PageStore for DatabaseFile {
    fn page_size(&self) -> usize {
        self.metadata.page_size.bytes()
    }

    fn page_count(&self) -> u64 {
        self.metadata.page_count
    }

    fn read_page(&mut self, page_id: PageId) -> Result<Vec<u8>, StorageError> {
        if page_id.0 >= self.metadata.page_count {
            return Err(StorageError::PageOutOfBounds {
                page_id,
                page_count: self.metadata.page_count,
            });
        }
        let mut page = vec![0_u8; self.metadata.page_size.bytes()];
        read_physical_page(
            &mut self.file,
            page_id,
            self.metadata.page_size.bytes(),
            &mut page,
        )?;
        validate_page(&page, Some(page_id))?;
        Ok(page)
    }

    fn write_page(&mut self, page_id: PageId, page: &[u8]) -> Result<(), StorageError> {
        if page_id.0 < SUPERBLOCK_COUNT {
            return Err(StorageError::ReservedPageWrite(page_id));
        }
        if page_id.0 >= self.metadata.page_count {
            return Err(StorageError::PageOutOfBounds {
                page_id,
                page_count: self.metadata.page_count,
            });
        }
        if page.len() != self.metadata.page_size.bytes() {
            return Err(StorageError::InvalidPageLength {
                expected: self.metadata.page_size.bytes(),
                actual: page.len(),
            });
        }
        validate_page(page, Some(page_id))?;
        self.file.seek(SeekFrom::Start(page_offset(
            page_id,
            self.metadata.page_size,
        )?))?;
        self.file.write_all(page)?;
        Ok(())
    }

    fn allocate_page(&mut self, page_type: PageType) -> Result<PageId, StorageError> {
        if self.metadata.free_space_root.0 != 0 {
            let mut free = self.read_free_space()?;
            if let Some(page_id) = free.first().copied() {
                free.remove(0);
                let map_target = if let Some(target) = free.first().copied() {
                    free.remove(0);
                    target
                } else {
                    self.append_initialized_page(PageType::FreeSpace)?
                };
                free.push(self.metadata.free_space_root);
                free.sort_unstable();
                self.publish_free_space(map_target, &free)?;
                self.initialize_existing_page(page_id, page_type)?;
                return Ok(page_id);
            }
        }
        self.append_initialized_page(page_type)
    }

    fn release_page(&mut self, page_id: PageId) -> Result<(), StorageError> {
        if page_id.0 < SUPERBLOCK_COUNT || page_id.0 >= self.metadata.page_count {
            return Err(StorageError::InvalidPageRelease(page_id));
        }
        let mut free = self.read_free_space()?;
        if page_id == self.metadata.free_space_root || free.binary_search(&page_id).is_ok() {
            return Err(StorageError::InvalidPageRelease(page_id));
        }
        if self.metadata.free_space_root.0 == 0 {
            let root = self.append_initialized_page(PageType::FreeSpace)?;
            free.push(page_id);
            self.publish_free_space(root, &free)
        } else {
            free.push(self.metadata.free_space_root);
            free.sort_unstable();
            self.publish_free_space(page_id, &free)
        }
    }

    fn publish_catalog(&mut self, payload: &[u8]) -> Result<PageId, StorageError> {
        let root = self.append_initialized_page(PageType::Catalog)?;
        let snapshot_generation = self
            .metadata
            .generation
            .checked_add(1)
            .ok_or(StorageError::GenerationExhausted)?;
        let page = encode_page(
            self.metadata.page_size.bytes(),
            PageHeader::new(PageType::Catalog, root, 0, snapshot_generation, 0, 0),
            payload,
        )?;
        self.file
            .seek(SeekFrom::Start(page_offset(root, self.metadata.page_size)?))?;
        self.file.write_all(&page)?;
        self.file.sync_data().map_err(|source| StorageError::Io {
            operation: "sync catalog snapshot",
            path: self.path.clone(),
            source,
        })?;
        let mut next = self.metadata.clone();
        next.generation = next
            .generation
            .checked_add(1)
            .ok_or(StorageError::GenerationExhausted)?;
        next.catalog_root = root;
        self.publish_superblock(next, "publish catalog root")?;
        Ok(root)
    }

    fn publish_catalog_root(&mut self, root: PageId) -> Result<(), StorageError> {
        if root.0 < SUPERBLOCK_COUNT || root.0 >= self.metadata.page_count {
            return Err(StorageError::InvalidCatalogRoot(root));
        }
        let page = self.read_page(root)?;
        if validate_page(&page, Some(root))?.page_type != PageType::Catalog {
            return Err(StorageError::InvalidCatalogRoot(root));
        }
        self.file.sync_data().map_err(|source| StorageError::Io {
            operation: "sync catalog page graph",
            path: self.path.clone(),
            source,
        })?;
        let mut next = self.metadata.clone();
        next.generation = next
            .generation
            .checked_add(1)
            .ok_or(StorageError::GenerationExhausted)?;
        next.catalog_root = root;
        self.publish_superblock(next, "publish catalog root")
    }

    fn allocation_snapshot(&mut self) -> Result<AllocationSnapshot, StorageError> {
        Ok(AllocationSnapshot {
            page_count: self.metadata.page_count,
            catalog_root: self.metadata.catalog_root,
            free_space_root: self.metadata.free_space_root,
            free_pages: self.read_free_space()?,
        })
    }

    fn publish_checkpoint(&mut self, checkpoint_lsn: u64) -> Result<(), StorageError> {
        self.checkpoint(checkpoint_lsn)
    }

    fn sync_pages(&mut self) -> Result<(), StorageError> {
        self.file.sync_data().map_err(|source| StorageError::Io {
            operation: "sync database pages",
            path: self.path.clone(),
            source,
        })
    }
}

impl DatabaseFile {
    fn append_initialized_page(&mut self, page_type: PageType) -> Result<PageId, StorageError> {
        let page_id = PageId(self.metadata.page_count);
        let next_page_count = self
            .metadata
            .page_count
            .checked_add(1)
            .ok_or(StorageError::PageCountExhausted)?;
        let page = encode_page(
            self.metadata.page_size.bytes(),
            PageHeader::new(page_type, page_id, 0, 0, 0, 0),
            &[],
        )?;
        self.file.seek(SeekFrom::Start(page_offset(
            page_id,
            self.metadata.page_size,
        )?))?;
        self.file.write_all(&page)?;
        self.file.sync_data().map_err(|source| StorageError::Io {
            operation: "sync allocated page",
            path: self.path.clone(),
            source,
        })?;

        let mut next = self.metadata.clone();
        next.page_count = next_page_count;
        next.generation = next
            .generation
            .checked_add(1)
            .ok_or(StorageError::GenerationExhausted)?;
        self.publish_superblock(next, "publish page allocation")?;
        Ok(page_id)
    }

    fn initialize_existing_page(
        &mut self,
        page_id: PageId,
        page_type: PageType,
    ) -> Result<(), StorageError> {
        let page = encode_page(
            self.metadata.page_size.bytes(),
            PageHeader::new(page_type, page_id, 0, 0, 0, 0),
            &[],
        )?;
        self.file.seek(SeekFrom::Start(page_offset(
            page_id,
            self.metadata.page_size,
        )?))?;
        self.file.write_all(&page)?;
        self.file.sync_data().map_err(|source| StorageError::Io {
            operation: "sync reused page",
            path: self.path.clone(),
            source,
        })
    }

    fn read_free_space(&mut self) -> Result<Vec<PageId>, StorageError> {
        let root = self.metadata.free_space_root;
        if root.0 == 0 {
            return Ok(Vec::new());
        }
        let page = <Self as PageStore>::read_page(self, root)?;
        let header = validate_page(&page, Some(root))?;
        if header.page_type != PageType::FreeSpace {
            return Err(StorageError::InvalidFreeSpace("wrong root page type"));
        }
        decode_free_space(
            &page[PAGE_HEADER_SIZE
                ..PAGE_HEADER_SIZE
                    + usize::try_from(header.payload_length)
                        .map_err(|_| StorageError::InvalidFreeSpace("payload overflow"))?],
            self.metadata.page_count,
            root,
        )
    }

    fn publish_free_space(&mut self, root: PageId, free: &[PageId]) -> Result<(), StorageError> {
        let payload = encode_free_space(free, self.metadata.page_size.bytes(), root)?;
        let snapshot_generation = self
            .metadata
            .generation
            .checked_add(1)
            .ok_or(StorageError::GenerationExhausted)?;
        let page = encode_page(
            self.metadata.page_size.bytes(),
            PageHeader::new(PageType::FreeSpace, root, 0, snapshot_generation, 0, 0),
            &payload,
        )?;
        self.file
            .seek(SeekFrom::Start(page_offset(root, self.metadata.page_size)?))?;
        self.file.write_all(&page)?;
        self.file.sync_data().map_err(|source| StorageError::Io {
            operation: "sync free-space snapshot",
            path: self.path.clone(),
            source,
        })?;
        let mut next = self.metadata.clone();
        next.generation = next
            .generation
            .checked_add(1)
            .ok_or(StorageError::GenerationExhausted)?;
        next.free_space_root = root;
        self.publish_superblock(next, "publish free-space root")
    }
}

impl Drop for DatabaseFile {
    fn drop(&mut self) {
        let _ = FileExt::unlock(&self.file);
    }
}

fn discover_superblock(file: &mut File) -> Result<DatabaseMetadata, StorageError> {
    let mut valid = Vec::new();
    for page_size in PageSize::candidates() {
        for page_id in [PageId(0), PageId(1)] {
            if let Ok(metadata) = read_superblock(file, page_size, page_id) {
                if metadata.page_size == page_size {
                    valid.push(metadata);
                }
            }
        }
    }
    valid
        .into_iter()
        .max_by_key(|metadata| metadata.generation)
        .ok_or(StorageError::NoValidSuperblock)
}

fn write_superblock(
    file: &mut File,
    page_id: PageId,
    metadata: &DatabaseMetadata,
) -> Result<(), StorageError> {
    let payload = encode_superblock(metadata);
    let header = PageHeader::new(
        PageType::Superblock,
        page_id,
        metadata.checkpoint_lsn,
        metadata.generation,
        0,
        0,
    );
    let page = encode_page(metadata.page_size.bytes(), header, &payload)?;
    file.seek(SeekFrom::Start(page_offset(page_id, metadata.page_size)?))?;
    file.write_all(&page)?;
    Ok(())
}

fn read_superblock(
    file: &mut File,
    page_size: PageSize,
    page_id: PageId,
) -> Result<DatabaseMetadata, StorageError> {
    let mut page = vec![0_u8; page_size.bytes()];
    read_physical_page(file, page_id, page_size.bytes(), &mut page)?;
    let header = validate_page(&page, Some(page_id))?;
    if header.page_type != PageType::Superblock {
        return Err(StorageError::InvalidSuperblock("wrong physical page type"));
    }
    let payload_length = usize::try_from(header.payload_length)
        .map_err(|_| StorageError::InvalidSuperblock("payload length overflow"))?;
    let mut metadata =
        decode_superblock(&page[PAGE_HEADER_SIZE..PAGE_HEADER_SIZE + payload_length])?;
    metadata.generation = header.generation;
    if metadata.checkpoint_lsn != header.page_lsn {
        return Err(StorageError::InvalidSuperblock("checkpoint LSN mismatch"));
    }
    Ok(metadata)
}

fn read_physical_page(
    file: &mut File,
    page_id: PageId,
    page_size: usize,
    page: &mut [u8],
) -> Result<(), StorageError> {
    let offset = page_id
        .0
        .checked_mul(u64::try_from(page_size).map_err(|_| StorageError::OffsetOverflow)?)
        .ok_or(StorageError::OffsetOverflow)?;
    file.seek(SeekFrom::Start(offset))?;
    file.read_exact(page)?;
    Ok(())
}

fn page_offset(page_id: PageId, page_size: PageSize) -> Result<u64, StorageError> {
    page_id
        .0
        .checked_mul(page_size.bytes() as u64)
        .ok_or(StorageError::OffsetOverflow)
}

fn encode_free_space(
    free: &[PageId],
    page_size: usize,
    root: PageId,
) -> Result<Vec<u8>, StorageError> {
    let capacity = page_size
        .checked_sub(PAGE_HEADER_SIZE)
        .ok_or(StorageError::InvalidFreeSpace("page too small"))?;
    let required = FREE_SPACE_HEADER_SIZE
        .checked_add(
            free.len()
                .checked_mul(8)
                .ok_or(StorageError::FreeSpaceCapacityExceeded)?,
        )
        .ok_or(StorageError::FreeSpaceCapacityExceeded)?;
    if required > capacity {
        return Err(StorageError::FreeSpaceCapacityExceeded);
    }
    let mut output = vec![0_u8; required];
    put_u32(&mut output, 0, FREE_SPACE_MAGIC);
    put_u16(&mut output, 4, FREE_SPACE_VERSION);
    put_u32(
        &mut output,
        8,
        u32::try_from(free.len()).map_err(|_| StorageError::FreeSpaceCapacityExceeded)?,
    );
    put_u64(&mut output, 16, root.0);
    for (index, page_id) in free.iter().enumerate() {
        put_u64(&mut output, FREE_SPACE_HEADER_SIZE + index * 8, page_id.0);
    }
    Ok(output)
}

fn decode_free_space(
    payload: &[u8],
    page_count: u64,
    root: PageId,
) -> Result<Vec<PageId>, StorageError> {
    if payload.len() < FREE_SPACE_HEADER_SIZE
        || get_u32(payload, 0) != FREE_SPACE_MAGIC
        || get_u16(payload, 4) != FREE_SPACE_VERSION
        || get_u16(payload, 6) != 0
        || get_u32(payload, 12) != 0
        || get_u64(payload, 16) != root.0
        || get_u64(payload, 24) != 0
    {
        return Err(StorageError::InvalidFreeSpace("invalid header"));
    }
    let count = usize::try_from(get_u32(payload, 8))
        .map_err(|_| StorageError::InvalidFreeSpace("entry count overflow"))?;
    if FREE_SPACE_HEADER_SIZE.checked_add(
        count
            .checked_mul(8)
            .ok_or(StorageError::InvalidFreeSpace("entry length overflow"))?,
    ) != Some(payload.len())
    {
        return Err(StorageError::InvalidFreeSpace("entry length mismatch"));
    }
    let mut free = Vec::with_capacity(count);
    let mut previous = None;
    for index in 0..count {
        let page_id = PageId(get_u64(payload, FREE_SPACE_HEADER_SIZE + index * 8));
        if page_id.0 < SUPERBLOCK_COUNT
            || page_id.0 >= page_count
            || page_id == root
            || previous.is_some_and(|prior| prior >= page_id)
        {
            return Err(StorageError::InvalidFreeSpace(
                "invalid or unordered page ID",
            ));
        }
        previous = Some(page_id);
        free.push(page_id);
    }
    Ok(free)
}

fn encode_superblock(metadata: &DatabaseMetadata) -> [u8; SUPERBLOCK_PAYLOAD_SIZE] {
    let mut output = [0_u8; SUPERBLOCK_PAYLOAD_SIZE];
    output[0..8].copy_from_slice(DATABASE_MAGIC);
    put_u16(&mut output, 8, metadata.format_version.major);
    put_u16(&mut output, 10, metadata.format_version.minor);
    put_u32(&mut output, 12, metadata.page_size as u32);
    output[16..32].copy_from_slice(metadata.database_uuid.as_bytes());
    put_u64(&mut output, 32, metadata.feature_bits);
    put_u64(&mut output, 40, metadata.catalog_root.0);
    put_u64(&mut output, 48, metadata.free_space_root.0);
    put_u64(&mut output, 56, metadata.checkpoint_lsn);
    put_u64(&mut output, 64, metadata.page_count);
    put_u16(&mut output, 72, ENGINE_VERSION.0);
    put_u16(&mut output, 74, ENGINE_VERSION.1);
    put_u16(&mut output, 76, ENGINE_VERSION.2);
    put_u16(&mut output, 78, CHECKSUM_CRC32C);
    output
}

fn decode_superblock(payload: &[u8]) -> Result<DatabaseMetadata, StorageError> {
    if payload.len() < SUPERBLOCK_PAYLOAD_SIZE {
        return Err(StorageError::InvalidSuperblock("payload is truncated"));
    }
    if &payload[0..8] != DATABASE_MAGIC {
        return Err(StorageError::InvalidSuperblock("database magic mismatch"));
    }
    let major = get_u16(payload, 8);
    let minor = get_u16(payload, 10);
    if major != FORMAT_MAJOR || minor > FORMAT_MINOR {
        return Err(StorageError::UnsupportedFormat { major, minor });
    }
    if get_u16(payload, 78) != CHECKSUM_CRC32C {
        return Err(StorageError::InvalidSuperblock(
            "unknown checksum algorithm",
        ));
    }
    let uuid_bytes: [u8; 16] = payload[16..32]
        .try_into()
        .map_err(|_| StorageError::InvalidSuperblock("database UUID is truncated"))?;
    let page_count = get_u64(payload, 64);
    if page_count < SUPERBLOCK_COUNT {
        return Err(StorageError::InvalidSuperblock(
            "page count excludes superblocks",
        ));
    }
    Ok(DatabaseMetadata {
        format_version: FormatVersion { major, minor },
        database_uuid: Uuid::from_bytes(uuid_bytes),
        page_size: PageSize::from_u32(get_u32(payload, 12))?,
        feature_bits: get_u64(payload, 32),
        catalog_root: PageId(get_u64(payload, 40)),
        free_space_root: PageId(get_u64(payload, 48)),
        checkpoint_lsn: get_u64(payload, 56),
        page_count,
        generation: 0, // Replaced from the independently validated page header.
    })
}

fn validate_file_length(
    file: &File,
    metadata: &DatabaseMetadata,
    path: &Path,
) -> Result<(), StorageError> {
    let actual = file.metadata()?.len();
    let expected = metadata
        .page_count
        .checked_mul(metadata.page_size.bytes() as u64)
        .ok_or(StorageError::OffsetOverflow)?;
    if actual < expected || actual % metadata.page_size.bytes() as u64 != 0 {
        return Err(StorageError::InvalidFileLength {
            path: path.to_path_buf(),
            expected_at_least: expected,
            actual,
        });
    }
    Ok(())
}

fn put_u16(buffer: &mut [u8], offset: usize, value: u16) {
    buffer[offset..offset + 2].copy_from_slice(&value.to_le_bytes());
}
fn put_u32(buffer: &mut [u8], offset: usize, value: u32) {
    buffer[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}
fn put_u64(buffer: &mut [u8], offset: usize, value: u64) {
    buffer[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
}
fn get_u16(buffer: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes(
        buffer[offset..offset + 2]
            .try_into()
            .expect("fixed-width slice"),
    )
}
fn get_u32(buffer: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(
        buffer[offset..offset + 4]
            .try_into()
            .expect("fixed-width slice"),
    )
}
fn get_u64(buffer: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(
        buffer[offset..offset + 8]
            .try_into()
            .expect("fixed-width slice"),
    )
}

/// Database-file failure with corruption distinguished from ordinary I/O.
#[derive(Debug)]
pub enum StorageError {
    /// Contextual filesystem failure.
    Io {
        /// Filesystem operation being attempted.
        operation: &'static str,
        /// Database path involved in the failure.
        path: PathBuf,
        /// Underlying operating-system error.
        source: io::Error,
    },
    /// Uncontextualized seek/read/write failure inside an already-open file.
    FileIo(io::Error),
    /// Physical page is malformed or corrupt.
    Page(PageError),
    /// Neither redundant root-metadata copy is valid.
    NoValidSuperblock,
    /// Root metadata failed a semantic invariant.
    InvalidSuperblock(&'static str),
    /// Database format is newer or incompatible.
    UnsupportedFormat {
        /// Incompatible format family.
        major: u16,
        /// Unsupported revision within the format family.
        minor: u16,
    },
    /// File declares an unsupported page size.
    UnsupportedPageSize(u32),
    /// Physical file length cannot contain its declared pages.
    InvalidFileLength {
        /// Malformed database path.
        path: PathBuf,
        /// Smallest aligned size described by the selected superblock.
        expected_at_least: u64,
        /// Actual filesystem length.
        actual: u64,
    },
    /// Checked offset arithmetic overflowed.
    OffsetOverflow,
    /// No later superblock generation can be represented.
    GenerationExhausted,
    /// No additional physical page ID can be represented.
    PageCountExhausted,
    /// Requested page is not inside the published allocation boundary.
    PageOutOfBounds {
        /// Requested physical page.
        page_id: PageId,
        /// Current allocated page count.
        page_count: u64,
    },
    /// Ordinary page writes cannot overwrite redundant root metadata.
    ReservedPageWrite(PageId),
    /// Supplied page buffer does not match the database page size.
    InvalidPageLength {
        /// Required fixed page length.
        expected: usize,
        /// Supplied page length.
        actual: usize,
    },
    /// A data page references WAL that has not reached durable storage.
    WriteAheadViolation {
        /// LSN encoded in the page header.
        page_lsn: u64,
        /// Exclusive durable WAL boundary.
        durable_lsn: u64,
    },
    /// This page-store implementation does not support physical release.
    PageReleaseUnsupported(PageId),
    /// Page cannot be released because it is reserved, out of range, or already free.
    InvalidPageRelease(PageId),
    /// Free-space snapshot is corrupt.
    InvalidFreeSpace(&'static str),
    /// One-page pre-V1 free-space snapshot has reached its explicit bound.
    FreeSpaceCapacityExceeded,
    /// This page-store implementation cannot publish a catalog root.
    CatalogPublicationUnsupported,
    /// Proposed root is reserved, unallocated, or not a catalog page.
    InvalidCatalogRoot(PageId),
    /// This page-store implementation cannot publish checkpoint metadata.
    CheckpointPublicationUnsupported,
}

impl fmt::Display for StorageError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io {
                operation,
                path,
                source,
            } => write!(formatter, "{operation} '{}': {source}", path.display()),
            Self::FileIo(source) => source.fmt(formatter),
            Self::Page(source) => source.fmt(formatter),
            Self::NoValidSuperblock => write!(formatter, "database has no valid superblock"),
            Self::InvalidSuperblock(reason) => write!(formatter, "invalid superblock: {reason}"),
            Self::UnsupportedFormat { major, minor } => {
                write!(formatter, "unsupported Coheryn format {major}.{minor}")
            }
            Self::UnsupportedPageSize(size) => write!(formatter, "unsupported page size {size}"),
            Self::InvalidFileLength {
                path,
                expected_at_least,
                actual,
            } => write!(
                formatter,
                "database '{}' has length {actual}, expected at least {expected_at_least} aligned bytes",
                path.display()
            ),
            Self::OffsetOverflow => write!(formatter, "database file offset overflow"),
            Self::GenerationExhausted => write!(formatter, "superblock generation exhausted"),
            Self::PageCountExhausted => write!(formatter, "physical page count exhausted"),
            Self::PageOutOfBounds {
                page_id,
                page_count,
            } => write!(
                formatter,
                "page {} is outside allocated page count {page_count}",
                page_id.0
            ),
            Self::ReservedPageWrite(page_id) => {
                write!(formatter, "page {} is reserved root metadata", page_id.0)
            }
            Self::InvalidPageLength { expected, actual } => write!(
                formatter,
                "page buffer has length {actual}, expected {expected}"
            ),
            Self::WriteAheadViolation {
                page_lsn,
                durable_lsn,
            } => write!(
                formatter,
                "page LSN {page_lsn} is not below durable WAL boundary {durable_lsn}"
            ),
            Self::PageReleaseUnsupported(page_id) => {
                write!(formatter, "page store cannot release page {}", page_id.0)
            }
            Self::InvalidPageRelease(page_id) => {
                write!(formatter, "page {} cannot be released", page_id.0)
            }
            Self::InvalidFreeSpace(reason) => write!(formatter, "invalid free-space map: {reason}"),
            Self::FreeSpaceCapacityExceeded => write!(formatter, "free-space map capacity exceeded"),
            Self::CatalogPublicationUnsupported => {
                write!(formatter, "page store cannot publish a catalog snapshot")
            }
            Self::InvalidCatalogRoot(page_id) => {
                write!(formatter, "page {} is not a valid catalog root", page_id.0)
            }
            Self::CheckpointPublicationUnsupported => {
                write!(formatter, "page store cannot publish a checkpoint")
            }
        }
    }
}

impl Error for StorageError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Io { source, .. } | Self::FileIo(source) => Some(source),
            Self::Page(source) => Some(source),
            _ => None,
        }
    }
}

impl From<io::Error> for StorageError {
    fn from(value: io::Error) -> Self {
        Self::FileIo(value)
    }
}

impl From<PageError> for StorageError {
    fn from(value: PageError) -> Self {
        Self::Page(value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn creates_reopens_and_checkpoints() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("test.coh");
        let uuid = {
            let mut database = DatabaseFile::create(&path, CreateOptions::default()).unwrap();
            let uuid = database.metadata().database_uuid;
            assert_eq!(database.metadata().generation, 1);
            database.checkpoint(73).unwrap();
            assert_eq!(database.metadata().generation, 2);
            assert_eq!(database.integrity_check().unwrap().pages_checked, 2);
            uuid
        };
        let database = DatabaseFile::open(&path).unwrap();
        assert_eq!(database.metadata().database_uuid, uuid);
        assert_eq!(database.metadata().generation, 2);
        assert_eq!(database.metadata().checkpoint_lsn, 73);
    }

    #[test]
    fn falls_back_to_older_superblock() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("fallback.coh");
        {
            let mut database = DatabaseFile::create(&path, CreateOptions::default()).unwrap();
            database.checkpoint(10).unwrap();
        }
        let mut file = OpenOptions::new().write(true).open(&path).unwrap();
        // Generation 2 is written to physical superblock page 1.
        file.seek(SeekFrom::Start(PageSize::KiB8.bytes() as u64 + 64))
            .unwrap();
        file.write_all(b"corrupt").unwrap();
        file.sync_all().unwrap();

        let database = DatabaseFile::open(&path).unwrap();
        assert_eq!(database.metadata().generation, 1);
        assert_eq!(database.metadata().checkpoint_lsn, 0);
    }

    #[test]
    fn supports_every_declared_page_size() {
        for page_size in PageSize::candidates() {
            let directory = tempfile::tempdir().unwrap();
            let path = directory.path().join("sized.coh");
            let options = CreateOptions {
                page_size,
                feature_bits: 0,
            };
            drop(DatabaseFile::create(&path, options).unwrap());
            let database = DatabaseFile::open(&path).unwrap();
            assert_eq!(database.metadata().page_size, page_size);
        }
    }

    #[test]
    fn allocation_is_published_and_recoverable() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("allocation.coh");
        let page_id = {
            let mut database = DatabaseFile::create(&path, CreateOptions::default()).unwrap();
            let page_id = database.allocate_page(PageType::Heap).unwrap();
            assert_eq!(page_id, PageId(2));
            assert_eq!(database.metadata().page_count, 3);
            assert_eq!(database.metadata().generation, 2);
            page_id
        };

        let mut reopened = DatabaseFile::open(path).unwrap();
        assert_eq!(reopened.page_count(), 3);
        let page = reopened.read_page(page_id).unwrap();
        assert_eq!(
            validate_page(&page, Some(page_id)).unwrap().page_type,
            PageType::Heap
        );
    }

    #[test]
    fn ordinary_writes_cannot_target_superblocks_or_unallocated_pages() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("bounds.coh");
        let mut database = DatabaseFile::create(path, CreateOptions::default()).unwrap();
        let page = encode_page(
            PageSize::KiB8.bytes(),
            PageHeader::new(PageType::Heap, PageId(0), 0, 0, 0, 0),
            &[],
        )
        .unwrap();
        assert!(matches!(
            database.write_page(PageId(0), &page),
            Err(StorageError::ReservedPageWrite(PageId(0)))
        ));
        assert!(matches!(
            database.read_page(PageId(2)),
            Err(StorageError::PageOutOfBounds { .. })
        ));
    }

    #[test]
    fn released_pages_persist_and_are_reinitialized_before_reuse() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("reuse.coh");
        let (first, second, page_count, free_root);
        {
            let mut database = DatabaseFile::create(&path, CreateOptions::default()).unwrap();
            first = database.allocate_page(PageType::Heap).unwrap();
            second = database.allocate_page(PageType::Overflow).unwrap();
            database.release_page(first).unwrap();
            database.release_page(second).unwrap();
            page_count = database.metadata().page_count;
            free_root = database.metadata().free_space_root;
            assert_ne!(free_root, PageId(0));
        }

        let mut reopened = DatabaseFile::open(&path).unwrap();
        assert_eq!(reopened.metadata().free_space_root, free_root);
        let reused = reopened.allocate_page(PageType::Catalog).unwrap();
        assert_eq!(reused, first);
        assert_eq!(reopened.metadata().page_count, page_count);
        let page = reopened.read_page(reused).unwrap();
        let header = validate_page(&page, Some(reused)).unwrap();
        assert_eq!(header.page_type, PageType::Catalog);
        assert_eq!(header.page_lsn, 0);
        assert!(matches!(
            reopened.release_page(reopened.metadata().free_space_root),
            Err(StorageError::InvalidPageRelease(_))
        ));
    }

    #[test]
    fn aligned_orphan_page_is_ignored_and_reused() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("orphan.coh");
        drop(DatabaseFile::create(&path, CreateOptions::default()).unwrap());

        let mut file = OpenOptions::new().append(true).open(&path).unwrap();
        file.write_all(&vec![0_u8; PageSize::KiB8.bytes()]).unwrap();
        file.sync_all().unwrap();
        drop(file);

        let mut database = DatabaseFile::open(path).unwrap();
        assert_eq!(database.page_count(), 2);
        assert_eq!(database.allocate_page(PageType::Heap).unwrap(), PageId(2));
        assert!(database.read_page(PageId(2)).is_ok());
    }
}
