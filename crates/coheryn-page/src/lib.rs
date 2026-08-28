//! Portable page layout, validation, and checksum handling.

use std::error::Error;
use std::fmt;

/// Magic value at the start of every Coheryn page (`COHP`, little-endian).
pub const PAGE_MAGIC: u32 = u32::from_le_bytes(*b"COHP");
/// Current page-header encoding version.
pub const PAGE_VERSION: u16 = 1;
/// Encoded size of [`PageHeader`].
pub const PAGE_HEADER_SIZE: usize = 48;
const CHECKSUM_OFFSET: usize = 40;

/// A physical page identifier within a Coheryn database file.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct PageId(pub u64);

/// Durable page kinds recognized by format version 1.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u16)]
pub enum PageType {
    /// One of the two root-metadata superblocks.
    Superblock = 1,
    /// System-catalog data.
    Catalog = 2,
    /// Slotted heap data.
    Heap = 3,
    /// B+Tree internal node.
    BTreeInternal = 4,
    /// B+Tree leaf node.
    BTreeLeaf = 5,
    /// Large-value overflow data.
    Overflow = 6,
    /// Free-space metadata.
    FreeSpace = 7,
    /// Authoritative aligned vector-record segment data.
    VectorSegment = 8,
    /// Rebuildable HNSW graph-chain data.
    HnswGraph = 9,
    /// Rebuildable immutable full-text index-chain data.
    FullTextIndex = 10,
}

impl TryFrom<u16> for PageType {
    type Error = PageError;

    fn try_from(value: u16) -> Result<Self, Self::Error> {
        match value {
            1 => Ok(Self::Superblock),
            2 => Ok(Self::Catalog),
            3 => Ok(Self::Heap),
            4 => Ok(Self::BTreeInternal),
            5 => Ok(Self::BTreeLeaf),
            6 => Ok(Self::Overflow),
            7 => Ok(Self::FreeSpace),
            8 => Ok(Self::VectorSegment),
            9 => Ok(Self::HnswGraph),
            10 => Ok(Self::FullTextIndex),
            other => Err(PageError::UnknownPageType(other)),
        }
    }
}

/// Header common to every durable page.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PageHeader {
    /// Page kind.
    pub page_type: PageType,
    /// Physical page number.
    pub page_id: PageId,
    /// Latest WAL LSN incorporated into the page.
    pub page_lsn: u64,
    /// Structure generation used to reject stale copies.
    pub generation: u64,
    /// Page-type-specific feature flags.
    pub flags: u32,
    /// Number of meaningful payload bytes following the header.
    pub payload_length: u32,
    /// CRC32C of the complete encoded page with this field zeroed.
    pub checksum: u32,
}

impl PageHeader {
    /// Constructs an unchecksummed header.
    pub fn new(
        page_type: PageType,
        page_id: PageId,
        page_lsn: u64,
        generation: u64,
        flags: u32,
        payload_length: u32,
    ) -> Self {
        Self {
            page_type,
            page_id,
            page_lsn,
            generation,
            flags,
            payload_length,
            checksum: 0,
        }
    }

    /// Encodes the header into an existing full-size page buffer.
    ///
    /// # Errors
    ///
    /// Returns [`PageError`] when the buffer is too small or the declared
    /// payload length exceeds its capacity.
    pub fn encode_into(self, page: &mut [u8]) -> Result<(), PageError> {
        validate_page_size(page.len())?;
        if usize::try_from(self.payload_length).unwrap_or(usize::MAX)
            > page.len() - PAGE_HEADER_SIZE
        {
            return Err(PageError::PayloadTooLarge {
                payload: self.payload_length,
                capacity: page.len() - PAGE_HEADER_SIZE,
            });
        }
        put_u32(page, 0, PAGE_MAGIC);
        put_u16(page, 4, self.page_type as u16);
        put_u16(page, 6, PAGE_VERSION);
        put_u64(page, 8, self.page_id.0);
        put_u64(page, 16, self.page_lsn);
        put_u64(page, 24, self.generation);
        put_u32(page, 32, self.flags);
        put_u32(page, 36, self.payload_length);
        put_u32(page, CHECKSUM_OFFSET, self.checksum);
        put_u32(page, 44, 0);
        Ok(())
    }

    /// Decodes and structurally validates a page header.
    ///
    /// # Errors
    ///
    /// Returns [`PageError`] for truncated pages, unknown format fields, or
    /// a payload length that cannot fit in the supplied page.
    pub fn decode(page: &[u8]) -> Result<Self, PageError> {
        validate_page_size(page.len())?;
        let magic = get_u32(page, 0);
        if magic != PAGE_MAGIC {
            return Err(PageError::InvalidMagic(magic));
        }
        let version = get_u16(page, 6);
        if version != PAGE_VERSION {
            return Err(PageError::UnsupportedVersion(version));
        }
        let payload_length = get_u32(page, 36);
        if usize::try_from(payload_length).unwrap_or(usize::MAX) > page.len() - PAGE_HEADER_SIZE {
            return Err(PageError::PayloadTooLarge {
                payload: payload_length,
                capacity: page.len() - PAGE_HEADER_SIZE,
            });
        }
        Ok(Self {
            page_type: PageType::try_from(get_u16(page, 4))?,
            page_id: PageId(get_u64(page, 8)),
            page_lsn: get_u64(page, 16),
            generation: get_u64(page, 24),
            flags: get_u32(page, 32),
            payload_length,
            checksum: get_u32(page, CHECKSUM_OFFSET),
        })
    }
}

/// Builds a zero-padded, checksummed physical page.
///
/// # Errors
///
/// Returns [`PageError`] when the page size is invalid or the payload cannot
/// fit in the requested physical page.
pub fn encode_page(
    page_size: usize,
    header: PageHeader,
    payload: &[u8],
) -> Result<Vec<u8>, PageError> {
    validate_page_size(page_size)?;
    if payload.len() > page_size - PAGE_HEADER_SIZE {
        return Err(PageError::PayloadTooLarge {
            payload: u32::try_from(payload.len()).unwrap_or(u32::MAX),
            capacity: page_size - PAGE_HEADER_SIZE,
        });
    }
    let payload_length = u32::try_from(payload.len()).map_err(|_| PageError::PayloadTooLarge {
        payload: u32::MAX,
        capacity: page_size - PAGE_HEADER_SIZE,
    })?;
    let mut page = vec![0_u8; page_size];
    PageHeader {
        payload_length,
        checksum: 0,
        ..header
    }
    .encode_into(&mut page)?;
    page[PAGE_HEADER_SIZE..PAGE_HEADER_SIZE + payload.len()].copy_from_slice(payload);
    let checksum = crc32c::crc32c(&page);
    put_u32(&mut page, CHECKSUM_OFFSET, checksum);
    Ok(page)
}

/// Validates a complete page and returns its decoded header.
///
/// # Errors
///
/// Returns [`PageError`] for malformed headers, wrong physical identity, or
/// checksum mismatch.
pub fn validate_page(page: &[u8], expected_id: Option<PageId>) -> Result<PageHeader, PageError> {
    let header = PageHeader::decode(page)?;
    if let Some(expected) = expected_id {
        if header.page_id != expected {
            return Err(PageError::UnexpectedPageId {
                expected,
                actual: header.page_id,
            });
        }
    }
    let mut checksum_page = page.to_vec();
    checksum_page[CHECKSUM_OFFSET..CHECKSUM_OFFSET + 4].fill(0);
    let actual = crc32c::crc32c(&checksum_page);
    if actual != header.checksum {
        return Err(PageError::ChecksumMismatch {
            expected: header.checksum,
            actual,
        });
    }
    Ok(header)
}

/// Returns the meaningful payload bytes from a validated page.
///
/// # Errors
///
/// Returns [`PageError`] when the page header or checksum is invalid.
pub fn page_payload(page: &[u8]) -> Result<&[u8], PageError> {
    let header = validate_page(page, None)?;
    let length =
        usize::try_from(header.payload_length).map_err(|_| PageError::PayloadTooLarge {
            payload: header.payload_length,
            capacity: page.len() - PAGE_HEADER_SIZE,
        })?;
    Ok(&page[PAGE_HEADER_SIZE..PAGE_HEADER_SIZE + length])
}

/// Replaces a page's meaningful payload and recomputes its checksum.
///
/// The physical page size, identity, type, LSN, generation, and flags remain
/// unchanged. Unused payload capacity is zeroed to keep persistent bytes
/// deterministic.
///
/// # Errors
///
/// Returns [`PageError`] if the existing page is invalid or the replacement
/// payload does not fit.
pub fn replace_page_payload(page: &mut Vec<u8>, payload: &[u8]) -> Result<(), PageError> {
    let header = validate_page(page, None)?;
    let replacement = encode_page(page.len(), header, payload)?;
    *page = replacement;
    Ok(())
}

/// Replaces the page LSN and recomputes the page checksum.
///
/// # Errors
///
/// Returns [`PageError`] when the existing page is malformed or corrupt.
pub fn set_page_lsn(page: &mut Vec<u8>, page_lsn: u64) -> Result<(), PageError> {
    let header = validate_page(page, None)?;
    let payload_length =
        usize::try_from(header.payload_length).map_err(|_| PageError::PayloadTooLarge {
            payload: header.payload_length,
            capacity: page.len() - PAGE_HEADER_SIZE,
        })?;
    let payload = page[PAGE_HEADER_SIZE..PAGE_HEADER_SIZE + payload_length].to_vec();
    *page = encode_page(page.len(), PageHeader { page_lsn, ..header }, &payload)?;
    Ok(())
}

fn validate_page_size(page_size: usize) -> Result<(), PageError> {
    if page_size < PAGE_HEADER_SIZE || page_size > u32::MAX as usize {
        return Err(PageError::InvalidPageSize(page_size));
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

/// Page decoding or integrity failure.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PageError {
    /// Buffer cannot contain the fixed page header.
    InvalidPageSize(usize),
    /// Page magic does not identify Coheryn data.
    InvalidMagic(u32),
    /// Page header version is unknown.
    UnsupportedVersion(u16),
    /// Persistent page kind is unknown.
    UnknownPageType(u16),
    /// Declared or supplied payload cannot fit.
    PayloadTooLarge {
        /// Declared or supplied payload length.
        payload: u32,
        /// Available payload bytes in this page.
        capacity: usize,
    },
    /// Page was read from an unexpected physical offset.
    UnexpectedPageId {
        /// Page identity implied by its physical offset.
        expected: PageId,
        /// Page identity encoded in the header.
        actual: PageId,
    },
    /// Stored checksum does not match page contents.
    ChecksumMismatch {
        /// Checksum stored in the page header.
        expected: u32,
        /// Checksum calculated from the received bytes.
        actual: u32,
    },
}

impl fmt::Display for PageError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidPageSize(size) => write!(formatter, "invalid page size {size}"),
            Self::InvalidMagic(magic) => write!(formatter, "invalid page magic 0x{magic:08x}"),
            Self::UnsupportedVersion(version) => {
                write!(formatter, "unsupported page version {version}")
            }
            Self::UnknownPageType(kind) => write!(formatter, "unknown page type {kind}"),
            Self::PayloadTooLarge { payload, capacity } => {
                write!(
                    formatter,
                    "page payload {payload} exceeds capacity {capacity}"
                )
            }
            Self::UnexpectedPageId { expected, actual } => write!(
                formatter,
                "expected page {}, found page {}",
                expected.0, actual.0
            ),
            Self::ChecksumMismatch { expected, actual } => write!(
                formatter,
                "page checksum mismatch: stored 0x{expected:08x}, calculated 0x{actual:08x}"
            ),
        }
    }
}

impl Error for PageError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_and_validates_page() {
        let header = PageHeader::new(PageType::Heap, PageId(17), 91, 3, 5, 0);
        let page = encode_page(4096, header, b"coheryn").unwrap();
        let decoded = validate_page(&page, Some(PageId(17))).unwrap();
        assert_eq!(decoded.page_type, PageType::Heap);
        assert_eq!(decoded.page_lsn, 91);
        assert_eq!(decoded.payload_length, 7);
    }

    #[test]
    fn detects_corruption() {
        let header = PageHeader::new(PageType::Catalog, PageId(2), 0, 0, 0, 0);
        let mut page = encode_page(4096, header, b"catalog").unwrap();
        page[PAGE_HEADER_SIZE + 2] ^= 0xff;
        assert!(matches!(
            validate_page(&page, None),
            Err(PageError::ChecksumMismatch { .. })
        ));
    }

    #[test]
    fn rejects_wrong_page_offset() {
        let header = PageHeader::new(PageType::Heap, PageId(8), 0, 0, 0, 0);
        let page = encode_page(4096, header, &[]).unwrap();
        assert!(matches!(
            validate_page(&page, Some(PageId(9))),
            Err(PageError::UnexpectedPageId { .. })
        ));
    }

    #[test]
    fn replaces_payload_without_changing_identity() {
        let header = PageHeader::new(PageType::Heap, PageId(11), 7, 2, 9, 0);
        let mut page = encode_page(4096, header, b"old").unwrap();
        replace_page_payload(&mut page, b"replacement").unwrap();
        let decoded = validate_page(&page, Some(PageId(11))).unwrap();
        assert_eq!(decoded.page_lsn, 7);
        assert_eq!(decoded.generation, 2);
        assert_eq!(decoded.flags, 9);
        assert_eq!(page_payload(&page).unwrap(), b"replacement");
    }

    #[test]
    fn page_lsn_update_is_checksummed() {
        let header = PageHeader::new(PageType::Heap, PageId(12), 0, 0, 0, 0);
        let mut page = encode_page(4096, header, b"tuple").unwrap();
        set_page_lsn(&mut page, 88).unwrap();
        assert_eq!(validate_page(&page, Some(PageId(12))).unwrap().page_lsn, 88);
        assert_eq!(page_payload(&page).unwrap(), b"tuple");
    }
}
