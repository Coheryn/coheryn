use crate::{
    decode_record, encode_record, selected_exact_kernel, ExactKernel, ExactTopK, ScoredVector,
    TypedVector, VectorCandidate, VectorRecord, VectorReference, VectorSearchError,
    RECORD_HEADER_SIZE,
};
use coheryn_buffer::{BufferError, BufferPool};
use coheryn_page::{PageError, PageId, PageType, PAGE_HEADER_SIZE};
use coheryn_storage::PageStore;
use std::collections::HashSet;
use std::error::Error;
use std::fmt;

const CHAIN_MAGIC: u32 = u32::from_le_bytes(*b"COVS");
const CHAIN_VERSION: u16 = 1;
const CHAIN_HEADER_SIZE: usize = 80;
const CHAIN_FIRST: u16 = 1;
const CHAIN_LAST: u16 = 2;
const SEGMENT_MAGIC: u32 = u32::from_le_bytes(*b"COVM");
const SEGMENT_VERSION: u16 = 1;
const SEGMENT_HEADER_SIZE: usize = 64;
const SEGMENT_HEADER_SIZE_U16: u16 = 64;
const SEGMENT_CHECKSUM_OFFSET: usize = 16;
const SEGMENT_CHECKSUM_END: usize = 20;
/// Maximum encoded immutable multi-record segment size in format 0.1.
pub const MAX_VECTOR_SEGMENT_BYTES: usize = 256 * 1024 * 1024;
/// Maximum record generations retained in one immutable segment container.
pub const MAX_VECTOR_SEGMENT_RECORDS: usize = 65_536;

/// Durable result issued only after every vector-record page is synchronized.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PublishedVectorRecord {
    /// First page used to reopen the immutable record chain.
    pub root: PageId,
    /// Ordered complete page ownership set.
    pub pages: Vec<PageId>,
    /// Compact reference safe to publish in a heap tuple.
    pub reference: VectorReference,
}

/// Durable result for an immutable multi-record vector segment publication.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PublishedVectorSegment {
    /// First page used to reopen the immutable segment chain.
    pub root: PageId,
    /// Ordered complete page ownership set.
    pub pages: Vec<PageId>,
    /// Stable nonzero segment object identity.
    pub segment_id: u64,
    /// Canonically ordered references present in the published segment.
    pub references: Vec<VectorReference>,
}

/// Outcome of one authoritative exact scan over catalog-selected record roots.
#[derive(Clone, Debug, PartialEq)]
pub struct ExactScanReport {
    /// Kernel selected from the query type and current architecture.
    pub kernel: ExactKernel,
    /// Canonically ordered nearest records, with at most the requested `k`.
    pub matches: Vec<ScoredVector>,
    /// Number of complete record chains decoded and scored.
    pub records_scanned: usize,
    /// Number of physical vector pages validated while scanning.
    pub pages_scanned: usize,
}

/// Writes an immutable vector record across dedicated physical pages.
///
/// Allocation and record pages are durable before the function returns its
/// generation-qualified reference. A failure may leave unreachable allocated
/// pages, which ownership-aware maintenance can reclaim; it never returns a
/// reference to partial state.
///
/// # Errors
///
/// Returns [`VectorSegmentError`] for invalid page capacity, allocation,
/// encoding, page mutation, or synchronization failure.
pub fn publish_record<S: PageStore>(
    pool: &BufferPool<S>,
    record: &VectorRecord,
) -> Result<PublishedVectorRecord, VectorSegmentError> {
    let encoded = encode_record(record).map_err(VectorSegmentError::Record)?;
    let (root, pages) = publish_encoded(pool, record.reference().segment_id(), &encoded)?;
    Ok(PublishedVectorRecord {
        root,
        pages,
        reference: record.reference(),
    })
}

/// Publishes one canonical immutable container containing multiple records.
///
/// Records must share one segment identity and complete vector type and be
/// strictly ordered by generation-qualified reference. The complete new root
/// is synchronized before it is returned, enabling a later atomic catalog-root
/// replacement without mutating the prior segment.
///
/// # Errors
///
/// Returns [`VectorSegmentError`] for invalid record sets, capacity, page I/O,
/// allocation, or synchronization failure.
pub fn publish_segment<S: PageStore>(
    pool: &BufferPool<S>,
    segment_id: u64,
    records: &[VectorRecord],
) -> Result<PublishedVectorSegment, VectorSegmentError> {
    let encoded = encode_segment(segment_id, records)?;
    let (root, pages) = publish_encoded(pool, segment_id, &encoded)?;
    Ok(PublishedVectorSegment {
        root,
        pages,
        segment_id,
        references: records.iter().map(VectorRecord::reference).collect(),
    })
}

fn publish_encoded<S: PageStore>(
    pool: &BufferPool<S>,
    segment_id: u64,
    encoded: &[u8],
) -> Result<(PageId, Vec<PageId>), VectorSegmentError> {
    let page_size = pool.page_size()?;
    let chunk_capacity = page_size
        .checked_sub(PAGE_HEADER_SIZE)
        .and_then(|value| value.checked_sub(CHAIN_HEADER_SIZE))
        .filter(|value| *value > 0)
        .ok_or(VectorSegmentError::PageTooSmall(page_size))?;
    let page_count = encoded.len().div_ceil(chunk_capacity);
    let mut pages = Vec::with_capacity(page_count);
    for _ in 0..page_count {
        let page = pool.allocate(PageType::VectorSegment)?;
        pages.push(page.page_id());
    }
    for (index, page_id) in pages.iter().copied().enumerate() {
        let offset = index
            .checked_mul(chunk_capacity)
            .ok_or(VectorSegmentError::RecordTooLarge)?;
        let end = offset.saturating_add(chunk_capacity).min(encoded.len());
        let next = pages.get(index + 1).copied().unwrap_or(PageId(0));
        let mut flags = 0;
        if index == 0 {
            flags |= CHAIN_FIRST;
        }
        if next.0 == 0 {
            flags |= CHAIN_LAST;
        }
        let payload = encode_chain_page(
            segment_id,
            u64::try_from(offset).map_err(|_| VectorSegmentError::RecordTooLarge)?,
            next,
            flags,
            &encoded[offset..end],
        )?;
        let page = pool.pin(page_id)?;
        page.write()?.replace_payload(&payload)?;
    }
    pool.flush_pages(&pages)?;
    Ok((pages[0], pages))
}

fn encode_segment(
    segment_id: u64,
    records: &[VectorRecord],
) -> Result<Vec<u8>, VectorSegmentError> {
    validate_record_set(segment_id, records)?;
    let mut output = vec![0; SEGMENT_HEADER_SIZE];
    for record in records {
        let encoded = encode_record(record).map_err(VectorSegmentError::Record)?;
        output
            .len()
            .checked_add(encoded.len())
            .filter(|length| *length <= MAX_VECTOR_SEGMENT_BYTES)
            .ok_or(VectorSegmentError::SegmentTooLarge)?;
        output.extend_from_slice(&encoded);
    }
    let total_length =
        u32::try_from(output.len()).map_err(|_| VectorSegmentError::SegmentTooLarge)?;
    let record_count =
        u32::try_from(records.len()).map_err(|_| VectorSegmentError::TooManyRecords)?;
    put_u32(&mut output, 0, SEGMENT_MAGIC);
    put_u16(&mut output, 4, SEGMENT_VERSION);
    put_u16(&mut output, 6, SEGMENT_HEADER_SIZE_U16);
    put_u32(&mut output, 8, total_length);
    put_u32(&mut output, 12, record_count);
    put_u64(&mut output, 24, segment_id);
    let checksum = crc32c_with_zeroed_checksum(&output);
    put_u32(&mut output, SEGMENT_CHECKSUM_OFFSET, checksum);
    Ok(output)
}

fn decode_segment(bytes: &[u8]) -> Result<Vec<VectorRecord>, VectorSegmentError> {
    if bytes.len() >= 4 && get_u32(bytes, 0) != SEGMENT_MAGIC {
        return Ok(vec![
            decode_record(bytes).map_err(VectorSegmentError::Record)?
        ]);
    }
    if bytes.len() < SEGMENT_HEADER_SIZE
        || get_u32(bytes, 0) != SEGMENT_MAGIC
        || get_u16(bytes, 4) != SEGMENT_VERSION
        || usize::from(get_u16(bytes, 6)) != SEGMENT_HEADER_SIZE
        || usize::try_from(get_u32(bytes, 8)).ok() != Some(bytes.len())
        || bytes[20..24].iter().any(|byte| *byte != 0)
        || bytes[32..SEGMENT_HEADER_SIZE].iter().any(|byte| *byte != 0)
        || get_u64(bytes, 24) == 0
        || get_u32(bytes, SEGMENT_CHECKSUM_OFFSET) != crc32c_with_zeroed_checksum(bytes)
    {
        return Err(VectorSegmentError::InvalidSegment);
    }
    let record_count =
        usize::try_from(get_u32(bytes, 12)).map_err(|_| VectorSegmentError::TooManyRecords)?;
    if record_count == 0 || record_count > MAX_VECTOR_SEGMENT_RECORDS {
        return Err(VectorSegmentError::TooManyRecords);
    }
    let segment_id = get_u64(bytes, 24);
    let mut records = Vec::with_capacity(record_count);
    let mut offset = SEGMENT_HEADER_SIZE;
    for _ in 0..record_count {
        if offset
            .checked_add(RECORD_HEADER_SIZE)
            .map_or(true, |end| end > bytes.len())
        {
            return Err(VectorSegmentError::InvalidSegment);
        }
        let record_length = usize::try_from(get_u32(bytes, offset + 8))
            .map_err(|_| VectorSegmentError::InvalidSegment)?;
        let end = offset
            .checked_add(record_length)
            .filter(|end| *end <= bytes.len())
            .ok_or(VectorSegmentError::InvalidSegment)?;
        records.push(decode_record(&bytes[offset..end]).map_err(VectorSegmentError::Record)?);
        offset = end;
    }
    if offset != bytes.len() {
        return Err(VectorSegmentError::InvalidSegment);
    }
    validate_record_set(segment_id, &records)?;
    Ok(records)
}

fn validate_record_set(
    segment_id: u64,
    records: &[VectorRecord],
) -> Result<(), VectorSegmentError> {
    if segment_id == 0 || records.is_empty() {
        return Err(VectorSegmentError::InvalidSegment);
    }
    if records.len() > MAX_VECTOR_SEGMENT_RECORDS {
        return Err(VectorSegmentError::TooManyRecords);
    }
    let vector_type = records[0].vector_type();
    let mut prior = None;
    for record in records {
        let reference = record.reference();
        if reference.segment_id() != segment_id
            || record.vector_type() != vector_type
            || prior.is_some_and(|prior| prior >= reference)
        {
            return Err(VectorSegmentError::InvalidRecordSet);
        }
        prior = Some(reference);
    }
    Ok(())
}

fn crc32c_with_zeroed_checksum(bytes: &[u8]) -> u32 {
    if bytes.len() < SEGMENT_CHECKSUM_END {
        return crc32c::crc32c(bytes);
    }
    let checksum = crc32c::crc32c(&bytes[..SEGMENT_CHECKSUM_OFFSET]);
    let checksum = crc32c::crc32c_append(checksum, &[0; 4]);
    crc32c::crc32c_append(checksum, &bytes[SEGMENT_CHECKSUM_END..])
}

/// Reopens and validates one immutable vector-segment page chain.
///
/// # Errors
///
/// Rejects wrong page types, cycles, discontinuous offsets, inconsistent
/// segment identities, malformed topology, excessive records, and any segment
/// or record codec failure. Legacy single-record chains remain readable.
pub fn open_segment<S: PageStore>(
    pool: &BufferPool<S>,
    root: PageId,
) -> Result<(Vec<VectorRecord>, Vec<PageId>), VectorSegmentError> {
    if root.0 == 0 {
        return Err(VectorSegmentError::InvalidRoot);
    }
    let mut current = root;
    let mut expected_segment = None;
    let mut pages = Vec::new();
    let mut seen = HashSet::new();
    let mut encoded = Vec::new();
    loop {
        if !seen.insert(current) {
            return Err(VectorSegmentError::Cycle(current));
        }
        let page = pool.pin(current)?;
        let read = page.read()?;
        if read.header()?.page_type != PageType::VectorSegment {
            return Err(VectorSegmentError::WrongPageType(current));
        }
        let payload = read.payload()?;
        if payload.len() < CHAIN_HEADER_SIZE {
            return Err(VectorSegmentError::InvalidChain);
        }
        let header = decode_chain_header(payload)?;
        if header.offset != encoded.len() as u64
            || (pages.is_empty() != (header.flags & CHAIN_FIRST != 0))
            || header.flags & !(CHAIN_FIRST | CHAIN_LAST) != 0
            || ((header.next.0 == 0) != (header.flags & CHAIN_LAST != 0))
        {
            return Err(VectorSegmentError::InvalidChain);
        }
        if expected_segment.is_some_and(|segment| segment != header.segment_id) {
            return Err(VectorSegmentError::SegmentMismatch);
        }
        expected_segment = Some(header.segment_id);
        let chunk_end = CHAIN_HEADER_SIZE
            .checked_add(header.chunk_length)
            .ok_or(VectorSegmentError::RecordTooLarge)?;
        if chunk_end != payload.len()
            || encoded
                .len()
                .checked_add(header.chunk_length)
                .map_or(true, |length| length > MAX_VECTOR_SEGMENT_BYTES)
        {
            return Err(VectorSegmentError::RecordTooLarge);
        }
        encoded.extend_from_slice(&payload[CHAIN_HEADER_SIZE..chunk_end]);
        pages.push(current);
        if header.next.0 == 0 {
            break;
        }
        current = header.next;
    }
    let records = decode_segment(&encoded)?;
    if records
        .iter()
        .any(|record| Some(record.reference().segment_id()) != expected_segment)
    {
        return Err(VectorSegmentError::SegmentMismatch);
    }
    Ok((records, pages))
}

/// Reopens a chain that contains exactly one vector record.
///
/// This compatibility API accepts both a legacy `COVR` chain and a one-record
/// multi-record container. Use [`open_segment`] when multiple records are
/// expected.
///
/// # Errors
///
/// Returns [`VectorSegmentError::ExpectedSingleRecord`] when the segment has
/// any record count other than one, in addition to segment validation errors.
pub fn open_record<S: PageStore>(
    pool: &BufferPool<S>,
    root: PageId,
) -> Result<(VectorRecord, Vec<PageId>), VectorSegmentError> {
    let (mut records, pages) = open_segment(pool, root)?;
    if records.len() != 1 {
        return Err(VectorSegmentError::ExpectedSingleRecord(records.len()));
    }
    Ok((records.remove(0), pages))
}

/// Scans authoritative record chains and selects exact top-K results.
///
/// Roots are visited in caller order, but output ordering and tie selection do
/// not depend on that order. Each record is decoded, validated, scored, and
/// discarded before the next root is opened; only the query, one bounded
/// record, and `O(k)` scored references remain live.
///
/// # Errors
///
/// Returns [`VectorScanError`] when `k` is zero, a record chain is malformed,
/// the query and record types are incompatible, or cosine sees a zero norm.
pub fn exact_scan_records<S: PageStore>(
    pool: &BufferPool<S>,
    roots: &[PageId],
    query: TypedVector<'_>,
    k: usize,
) -> Result<ExactScanReport, VectorScanError> {
    let kernel = selected_exact_kernel(query.vector_type());
    let mut selected = ExactTopK::new(query, k)?;
    let mut pages_scanned = 0_usize;
    let mut records_scanned = 0_usize;
    for root in roots {
        let (records, pages) = open_segment(pool, *root)?;
        pages_scanned = pages_scanned
            .checked_add(pages.len())
            .ok_or(VectorScanError::CountOverflow)?;
        records_scanned = records_scanned
            .checked_add(records.len())
            .ok_or(VectorScanError::CountOverflow)?;
        for record in &records {
            let candidate = TypedVector::new(record.vector_type(), record.vector())?;
            selected.consider(VectorCandidate::new(record.reference(), candidate))?;
        }
    }
    Ok(ExactScanReport {
        kernel,
        matches: selected.finish(),
        records_scanned,
        pages_scanned,
    })
}

struct ChainHeader {
    flags: u16,
    segment_id: u64,
    offset: u64,
    next: PageId,
    chunk_length: usize,
}

fn encode_chain_page(
    segment_id: u64,
    offset: u64,
    next: PageId,
    flags: u16,
    chunk: &[u8],
) -> Result<Vec<u8>, VectorSegmentError> {
    let chunk_length =
        u32::try_from(chunk.len()).map_err(|_| VectorSegmentError::RecordTooLarge)?;
    let mut payload = vec![0; CHAIN_HEADER_SIZE];
    put_u32(&mut payload, 0, CHAIN_MAGIC);
    put_u16(&mut payload, 4, CHAIN_VERSION);
    put_u16(&mut payload, 6, flags);
    put_u64(&mut payload, 8, segment_id);
    put_u64(&mut payload, 16, offset);
    put_u64(&mut payload, 24, next.0);
    put_u32(&mut payload, 32, chunk_length);
    payload.extend_from_slice(chunk);
    Ok(payload)
}

fn decode_chain_header(payload: &[u8]) -> Result<ChainHeader, VectorSegmentError> {
    if get_u32(payload, 0) != CHAIN_MAGIC
        || get_u16(payload, 4) != CHAIN_VERSION
        || payload[36..CHAIN_HEADER_SIZE].iter().any(|byte| *byte != 0)
    {
        return Err(VectorSegmentError::InvalidChain);
    }
    Ok(ChainHeader {
        flags: get_u16(payload, 6),
        segment_id: get_u64(payload, 8),
        offset: get_u64(payload, 16),
        next: PageId(get_u64(payload, 24)),
        chunk_length: usize::try_from(get_u32(payload, 32))
            .map_err(|_| VectorSegmentError::RecordTooLarge)?,
    })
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
            .expect("checked bounds"),
    )
}

fn get_u32(buffer: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(
        buffer[offset..offset + 4]
            .try_into()
            .expect("checked bounds"),
    )
}

fn get_u64(buffer: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(
        buffer[offset..offset + 8]
            .try_into()
            .expect("checked bounds"),
    )
}

/// Dedicated vector-segment persistence failure.
#[derive(Debug)]
pub enum VectorSegmentError {
    /// Buffer, storage, or synchronization failure.
    Buffer(BufferError),
    /// Physical page decoding or mutation failure.
    Page(PageError),
    /// Canonical vector-record codec failure.
    Record(crate::VectorError),
    /// Physical page cannot hold the segment envelope and at least one byte.
    PageTooSmall(usize),
    /// Root page zero is reserved.
    InvalidRoot,
    /// A chain page has the wrong physical type.
    WrongPageType(PageId),
    /// A linked page appears more than once.
    Cycle(PageId),
    /// Envelope, flags, offsets, lengths, or links are malformed.
    InvalidChain,
    /// Chain and record segment identities disagree.
    SegmentMismatch,
    /// Record/page arithmetic exceeds format limits.
    RecordTooLarge,
    /// Multi-record segment arithmetic exceeds the format limit.
    SegmentTooLarge,
    /// Multi-record segment count exceeds the format limit.
    TooManyRecords,
    /// Segment header, checksum, lengths, or reserved bytes are malformed.
    InvalidSegment,
    /// Records are unordered or disagree on segment identity or vector type.
    InvalidRecordSet,
    /// A compatibility single-record open found a different record count.
    ExpectedSingleRecord(usize),
}

impl fmt::Display for VectorSegmentError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Buffer(source) => source.fmt(formatter),
            Self::Page(source) => source.fmt(formatter),
            Self::Record(source) => source.fmt(formatter),
            Self::PageTooSmall(size) => write!(formatter, "page size {size} cannot hold vectors"),
            Self::InvalidRoot => write!(formatter, "vector segment root zero is reserved"),
            Self::WrongPageType(page) => {
                write!(formatter, "page {} is not a vector segment", page.0)
            }
            Self::Cycle(page) => write!(formatter, "vector segment cycles at page {}", page.0),
            Self::InvalidChain => write!(formatter, "invalid vector segment page chain"),
            Self::SegmentMismatch => write!(formatter, "vector segment identity mismatch"),
            Self::RecordTooLarge => write!(formatter, "vector record exceeds segment bounds"),
            Self::SegmentTooLarge => write!(formatter, "vector segment exceeds format bounds"),
            Self::TooManyRecords => write!(formatter, "vector segment has too many records"),
            Self::InvalidSegment => write!(formatter, "invalid multi-record vector segment"),
            Self::InvalidRecordSet => write!(formatter, "invalid vector segment record set"),
            Self::ExpectedSingleRecord(count) => {
                write!(formatter, "expected one vector record, found {count}")
            }
        }
    }
}

impl Error for VectorSegmentError {}

impl From<BufferError> for VectorSegmentError {
    fn from(value: BufferError) -> Self {
        Self::Buffer(value)
    }
}

impl From<PageError> for VectorSegmentError {
    fn from(value: PageError) -> Self {
        Self::Page(value)
    }
}

/// Authoritative flat-scan failure.
#[derive(Debug)]
pub enum VectorScanError {
    /// Persistent record-chain validation or I/O failure.
    Segment(VectorSegmentError),
    /// Exact distance or typed-vector validation failure.
    Search(VectorSearchError),
    /// Diagnostic counters exceeded the host integer range.
    CountOverflow,
}

impl fmt::Display for VectorScanError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Segment(source) => source.fmt(formatter),
            Self::Search(source) => source.fmt(formatter),
            Self::CountOverflow => write!(formatter, "vector scan counter overflow"),
        }
    }
}

impl Error for VectorScanError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Segment(source) => Some(source),
            Self::Search(source) => Some(source),
            Self::CountOverflow => None,
        }
    }
}

impl From<VectorSegmentError> for VectorScanError {
    fn from(value: VectorSegmentError) -> Self {
        Self::Segment(value)
    }
}

impl From<VectorSearchError> for VectorScanError {
    fn from(value: VectorSearchError) -> Self {
        Self::Search(value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        DenseVector, DistanceMetric, NormalizationPolicy, VectorElementType, VectorId,
        VectorSpaceId, VectorType,
    };
    use coheryn_storage::{CreateOptions, DatabaseFile};
    use std::sync::Arc;

    #[test]
    fn multi_page_record_is_durable_and_reopens() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("vector-segment.coh");
        let database = DatabaseFile::create(&path, CreateOptions::default()).unwrap();
        let pool = Arc::new(BufferPool::new(database, 2).unwrap());
        let values = vec![0.25_f32; 4_096];
        let vector = DenseVector::from_f32(&values).unwrap();
        let vector_type = VectorType::new(
            VectorElementType::F32,
            4_096,
            DistanceMetric::Cosine,
            NormalizationPolicy::Unrestricted,
            VectorSpaceId::new([3; 32]).unwrap(),
        )
        .unwrap();
        let reference = VectorReference::new(9, VectorId::new(12).unwrap(), 1).unwrap();
        let record = VectorRecord::new(reference, vector_type, [4; 32], vector).unwrap();
        let published = publish_record(&pool, &record).unwrap();
        assert!(published.pages.len() > 1);
        let root = published.root;
        drop(pool);

        let reopened = DatabaseFile::open(&path).unwrap();
        let pool = BufferPool::new(reopened, 2).unwrap();
        let (decoded, pages) = open_record(&pool, root).unwrap();
        assert_eq!(decoded, record);
        assert_eq!(pages, published.pages);
    }

    #[test]
    fn exact_scan_streams_authoritative_records_with_stable_top_k() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("vector-flat-scan.coh");
        let database = DatabaseFile::create(path, CreateOptions::default()).unwrap();
        let pool = BufferPool::new(database, 2).unwrap();
        let vector_type = VectorType::new(
            VectorElementType::F32,
            2,
            DistanceMetric::SquaredEuclidean,
            NormalizationPolicy::Unrestricted,
            VectorSpaceId::new([7; 32]).unwrap(),
        )
        .unwrap();
        let values = [[4.0, 0.0], [-1.0, 0.0], [1.0, 0.0]];
        let mut records = Vec::new();
        for (index, values) in values.iter().enumerate() {
            let reference = VectorReference::new(
                1,
                VectorId::new(u64::try_from(index + 1).unwrap()).unwrap(),
                1,
            )
            .unwrap();
            let record = VectorRecord::new(
                reference,
                vector_type,
                [5; 32],
                DenseVector::from_f32(values).unwrap(),
            )
            .unwrap();
            records.push(record);
        }
        let published = publish_segment(&pool, 1, &records).unwrap();
        let (decoded, pages) = open_segment(&pool, published.root).unwrap();
        assert_eq!(decoded, records);
        assert_eq!(pages, published.pages);
        let query = DenseVector::from_f32(&[0.0, 0.0]).unwrap();
        let report = exact_scan_records(
            &pool,
            &[published.root],
            TypedVector::new(vector_type, &query).unwrap(),
            2,
        )
        .unwrap();
        assert_eq!(report.records_scanned, 3);
        assert_eq!(report.pages_scanned, published.pages.len());
        assert_eq!(
            report.matches,
            vec![
                ScoredVector {
                    reference: records[1].reference(),
                    distance: 1.0,
                },
                ScoredVector {
                    reference: records[2].reference(),
                    distance: 1.0,
                },
            ]
        );
    }

    #[test]
    fn multi_record_container_rejects_corruption_and_noncanonical_order() {
        let vector_type = VectorType::new(
            VectorElementType::I8,
            2,
            DistanceMetric::NegativeDotProduct,
            NormalizationPolicy::Unrestricted,
            VectorSpaceId::new([8; 32]).unwrap(),
        )
        .unwrap();
        let record = |vector_id| {
            VectorRecord::new(
                VectorReference::new(4, VectorId::new(vector_id).unwrap(), 1).unwrap(),
                vector_type,
                [6; 32],
                DenseVector::from_i8(&[1, -1]).unwrap(),
            )
            .unwrap()
        };
        let records = [record(1), record(2)];
        let encoded = encode_segment(4, &records).unwrap();
        assert_eq!(decode_segment(&encoded).unwrap(), records);

        let mut corrupted = encoded.clone();
        *corrupted.last_mut().unwrap() ^= 1;
        assert!(matches!(
            decode_segment(&corrupted),
            Err(VectorSegmentError::InvalidSegment)
        ));
        assert!(matches!(
            encode_segment(4, &[record(2), record(1)]),
            Err(VectorSegmentError::InvalidRecordSet)
        ));
        assert!(matches!(
            encode_segment(5, &records),
            Err(VectorSegmentError::InvalidRecordSet)
        ));
    }
}
