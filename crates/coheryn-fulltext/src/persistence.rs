use super::{
    FieldId, FullTextIndex, Posting, TermKey, TokenizerVersion, MAX_DOCUMENTS,
    MAX_FIELDS_PER_DOCUMENT, MAX_TERM_BYTES, MAX_TOTAL_POSITIONS, MAX_UNIQUE_TERMS,
};
use coheryn_buffer::{BufferError, BufferPool};
use coheryn_page::{PageError, PageId, PageType, PAGE_HEADER_SIZE};
use coheryn_storage::PageStore;
use coheryn_types::RowId;
use std::collections::{BTreeMap, HashSet};
use std::error::Error;
use std::fmt;

const SEGMENT_MAGIC: u32 = u32::from_le_bytes(*b"COFT");
const SEGMENT_VERSION: u16 = 1;
const SEGMENT_HEADER_SIZE: usize = 128;
const SEGMENT_HEADER_SIZE_U16: u16 = 128;
const CHECKSUM_OFFSET: usize = 12;
const CHECKSUM_END: usize = 16;
const DOCUMENT_HEADER_SIZE: usize = 16;
const FIELD_SIZE: usize = 16;
const TERM_HEADER_SIZE: usize = 24;
const POSTING_HEADER_SIZE: usize = 16;
const CHAIN_MAGIC: u32 = u32::from_le_bytes(*b"COFP");
const CHAIN_VERSION: u16 = 1;
const CHAIN_HEADER_SIZE: usize = 80;
const CHAIN_FIRST: u16 = 1;
const CHAIN_LAST: u16 = 2;

/// Maximum encoded full-text segment size in format 0.1.
pub const MAX_FULL_TEXT_SEGMENT_BYTES: usize = 256 * 1024 * 1024;

/// Immutable source/build metadata bound into one full-text generation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FullTextBuildMetadata {
    /// Stable catalog index object identity.
    pub index_id: u64,
    /// Authoritative source table identity.
    pub table_id: u64,
    /// Indexed stable column identity.
    pub column_id: u64,
    /// Exact table schema version observed by the builder.
    pub schema_version: u32,
    /// Nonzero immutable build generation.
    pub build_generation: u64,
    /// Serializable source snapshot publication boundary.
    pub applied_commit_sequence: u64,
}

/// One immutable full-text generation plus its source binding.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FullTextSegment {
    /// Stable source/build metadata.
    pub metadata: FullTextBuildMetadata,
    /// Fully validated canonical index.
    pub index: FullTextIndex,
}

impl FullTextSegment {
    /// Validates identities, source binding, tokenizer, and index bounds.
    ///
    /// # Errors
    ///
    /// Rejects zero identities/generations or an invalid tokenizer version.
    pub fn validate(&self) -> Result<(), FullTextPersistenceError> {
        let metadata = self.metadata;
        if metadata.index_id == 0
            || metadata.table_id == 0
            || metadata.column_id == 0
            || metadata.schema_version == 0
            || metadata.build_generation == 0
            || metadata.applied_commit_sequence == 0
            || TokenizerVersion::new(self.index.tokenizer_version.get()).is_none()
        {
            return Err(FullTextPersistenceError::InvalidIdentity);
        }
        Ok(())
    }
}

/// Durable immutable-chain publication result.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PublishedFullTextSegment {
    /// First immutable chain page.
    pub root: PageId,
    /// Ordered complete page ownership set.
    pub pages: Vec<PageId>,
    /// Stable catalog index identity.
    pub index_id: u64,
    /// Published build generation.
    pub build_generation: u64,
}

/// Encodes, writes, and synchronizes one immutable full-text page chain.
///
/// # Errors
///
/// Returns [`FullTextPersistenceError`] for validation, encoding, allocation,
/// page mutation, or synchronization failure.
pub fn publish_full_text_segment<S: PageStore>(
    pool: &BufferPool<S>,
    segment: &FullTextSegment,
) -> Result<PublishedFullTextSegment, FullTextPersistenceError> {
    let encoded = encode_segment(segment)?;
    let page_size = pool.page_size()?;
    let chunk_capacity = page_size
        .checked_sub(PAGE_HEADER_SIZE + CHAIN_HEADER_SIZE)
        .filter(|capacity| *capacity > 0)
        .ok_or(FullTextPersistenceError::PageTooSmall(page_size))?;
    let page_count = encoded.len().div_ceil(chunk_capacity);
    let mut pages = Vec::with_capacity(page_count);
    for _ in 0..page_count {
        pages.push(pool.allocate(PageType::FullTextIndex)?.page_id());
    }
    for (index, page_id) in pages.iter().copied().enumerate() {
        let offset = index
            .checked_mul(chunk_capacity)
            .ok_or(FullTextPersistenceError::SegmentTooLarge)?;
        let end = offset.saturating_add(chunk_capacity).min(encoded.len());
        let next = pages.get(index + 1).copied().unwrap_or(PageId(0));
        let flags =
            if index == 0 { CHAIN_FIRST } else { 0 } | if next.0 == 0 { CHAIN_LAST } else { 0 };
        let payload = encode_chain_page(
            segment.metadata.index_id,
            u64::try_from(offset).map_err(|_| FullTextPersistenceError::SegmentTooLarge)?,
            next,
            flags,
            &encoded[offset..end],
        )?;
        pool.pin(page_id)?.write()?.replace_payload(&payload)?;
    }
    pool.flush_pages(&pages)?;
    Ok(PublishedFullTextSegment {
        root: pages[0],
        pages,
        index_id: segment.metadata.index_id,
        build_generation: segment.metadata.build_generation,
    })
}

/// Reopens and fully validates one immutable full-text page chain.
///
/// # Errors
///
/// Rejects malformed checksums, page types, cycles, discontinuous chunks,
/// inconsistent identities, noncanonical indexes, and format bounds.
pub fn open_full_text_segment<S: PageStore>(
    pool: &BufferPool<S>,
    root: PageId,
) -> Result<(FullTextSegment, Vec<PageId>), FullTextPersistenceError> {
    if root.0 == 0 {
        return Err(FullTextPersistenceError::InvalidRoot);
    }
    let mut current = root;
    let mut expected_index = None;
    let mut pages = Vec::new();
    let mut seen = HashSet::new();
    let mut encoded = Vec::new();
    loop {
        if !seen.insert(current) {
            return Err(FullTextPersistenceError::Cycle(current));
        }
        let page = pool.pin(current)?;
        let read = page.read()?;
        if read.header()?.page_type != PageType::FullTextIndex {
            return Err(FullTextPersistenceError::WrongPageType(current));
        }
        let payload = read.payload()?;
        if payload.len() < CHAIN_HEADER_SIZE {
            return Err(FullTextPersistenceError::InvalidChain);
        }
        let flags = read_u16(payload, 6);
        let index_id = read_u64(payload, 8);
        let offset = read_u64(payload, 16);
        let next = PageId(read_u64(payload, 24));
        let chunk_length = usize::try_from(read_u32(payload, 32))
            .map_err(|_| FullTextPersistenceError::SegmentTooLarge)?;
        if read_u32(payload, 0) != CHAIN_MAGIC
            || read_u16(payload, 4) != CHAIN_VERSION
            || payload[36..CHAIN_HEADER_SIZE].iter().any(|byte| *byte != 0)
            || offset != encoded.len() as u64
            || (pages.is_empty() != (flags & CHAIN_FIRST != 0))
            || flags & !(CHAIN_FIRST | CHAIN_LAST) != 0
            || ((next.0 == 0) != (flags & CHAIN_LAST != 0))
            || expected_index.is_some_and(|expected| expected != index_id)
        {
            return Err(FullTextPersistenceError::InvalidChain);
        }
        expected_index = Some(index_id);
        let end = CHAIN_HEADER_SIZE
            .checked_add(chunk_length)
            .filter(|end| *end == payload.len())
            .ok_or(FullTextPersistenceError::InvalidChain)?;
        encoded
            .len()
            .checked_add(chunk_length)
            .filter(|length| *length <= MAX_FULL_TEXT_SEGMENT_BYTES)
            .ok_or(FullTextPersistenceError::SegmentTooLarge)?;
        encoded.extend_from_slice(&payload[CHAIN_HEADER_SIZE..end]);
        pages.push(current);
        if next.0 == 0 {
            break;
        }
        current = next;
    }
    let segment = decode_segment(&encoded)?;
    if Some(segment.metadata.index_id) != expected_index {
        return Err(FullTextPersistenceError::IdentityMismatch);
    }
    Ok((segment, pages))
}

fn encode_segment(segment: &FullTextSegment) -> Result<Vec<u8>, FullTextPersistenceError> {
    segment.validate()?;
    let mut output = vec![0; SEGMENT_HEADER_SIZE];
    for (row_id, fields) in &segment.index.documents {
        extend_checked(&mut output, DOCUMENT_HEADER_SIZE)?;
        let start = output.len() - DOCUMENT_HEADER_SIZE;
        put_u64(&mut output, start, row_id.get());
        put_u32(
            &mut output,
            start + 8,
            u32::try_from(fields.len()).map_err(|_| FullTextPersistenceError::SegmentTooLarge)?,
        );
        for (field_id, length) in fields {
            extend_checked(&mut output, FIELD_SIZE)?;
            let field_start = output.len() - FIELD_SIZE;
            put_u64(&mut output, field_start, field_id.get());
            put_u32(&mut output, field_start + 8, *length);
        }
    }
    for (key, postings) in &segment.index.dictionary {
        extend_checked(&mut output, TERM_HEADER_SIZE)?;
        let start = output.len() - TERM_HEADER_SIZE;
        put_u64(&mut output, start, key.field_id.get());
        put_u32(
            &mut output,
            start + 8,
            u32::try_from(key.term.len()).map_err(|_| FullTextPersistenceError::SegmentTooLarge)?,
        );
        put_u32(
            &mut output,
            start + 12,
            u32::try_from(postings.len()).map_err(|_| FullTextPersistenceError::SegmentTooLarge)?,
        );
        extend_bytes(&mut output, key.term.as_bytes())?;
        for posting in postings {
            extend_checked(&mut output, POSTING_HEADER_SIZE)?;
            let posting_start = output.len() - POSTING_HEADER_SIZE;
            put_u64(&mut output, posting_start, posting.row_id.get());
            put_u32(&mut output, posting_start + 8, posting.term_frequency);
            for position in &posting.positions {
                extend_checked(&mut output, 4)?;
                let position_start = output.len() - 4;
                put_u32(&mut output, position_start, *position);
            }
        }
    }
    put_u32(&mut output, 0, SEGMENT_MAGIC);
    put_u16(&mut output, 4, SEGMENT_VERSION);
    put_u16(&mut output, 6, SEGMENT_HEADER_SIZE_U16);
    let total_length =
        u32::try_from(output.len()).map_err(|_| FullTextPersistenceError::SegmentTooLarge)?;
    put_u32(&mut output, 8, total_length);
    put_u64(&mut output, 16, segment.metadata.index_id);
    put_u64(&mut output, 24, segment.metadata.table_id);
    put_u64(&mut output, 32, segment.metadata.column_id);
    put_u32(&mut output, 40, segment.metadata.schema_version);
    put_u16(&mut output, 44, segment.index.tokenizer_version.get());
    put_u64(&mut output, 48, segment.metadata.build_generation);
    put_u64(&mut output, 56, segment.metadata.applied_commit_sequence);
    put_u32(
        &mut output,
        64,
        u32::try_from(segment.index.documents.len())
            .map_err(|_| FullTextPersistenceError::SegmentTooLarge)?,
    );
    put_u32(
        &mut output,
        68,
        u32::try_from(segment.index.dictionary.len())
            .map_err(|_| FullTextPersistenceError::SegmentTooLarge)?,
    );
    put_u64(
        &mut output,
        72,
        u64::try_from(segment.index.total_positions)
            .map_err(|_| FullTextPersistenceError::SegmentTooLarge)?,
    );
    let checksum = segment_checksum(&output);
    put_u32(&mut output, CHECKSUM_OFFSET, checksum);
    Ok(output)
}

fn decode_segment(bytes: &[u8]) -> Result<FullTextSegment, FullTextPersistenceError> {
    if bytes.len() < SEGMENT_HEADER_SIZE
        || read_u32(bytes, 0) != SEGMENT_MAGIC
        || read_u16(bytes, 4) != SEGMENT_VERSION
        || read_u16(bytes, 6) != SEGMENT_HEADER_SIZE_U16
        || usize::try_from(read_u32(bytes, 8)).ok() != Some(bytes.len())
        || read_u32(bytes, CHECKSUM_OFFSET) != segment_checksum(bytes)
        || bytes[46..48].iter().any(|byte| *byte != 0)
        || bytes[80..SEGMENT_HEADER_SIZE].iter().any(|byte| *byte != 0)
    {
        return Err(FullTextPersistenceError::InvalidHeader);
    }
    let document_count =
        usize::try_from(read_u32(bytes, 64)).map_err(|_| FullTextPersistenceError::InvalidIndex)?;
    let term_count =
        usize::try_from(read_u32(bytes, 68)).map_err(|_| FullTextPersistenceError::InvalidIndex)?;
    let encoded_positions =
        usize::try_from(read_u64(bytes, 72)).map_err(|_| FullTextPersistenceError::InvalidIndex)?;
    if document_count > MAX_DOCUMENTS
        || term_count > MAX_UNIQUE_TERMS
        || encoded_positions > MAX_TOTAL_POSITIONS
    {
        return Err(FullTextPersistenceError::InvalidIndex);
    }
    let mut cursor = Cursor::new(bytes, SEGMENT_HEADER_SIZE);
    let documents = decode_documents(&mut cursor, document_count)?;
    let (dictionary, total_positions) = decode_dictionary(&mut cursor, term_count, &documents)?;
    if !cursor.is_finished() || total_positions != encoded_positions {
        return Err(FullTextPersistenceError::InvalidIndex);
    }
    let tokenizer_version =
        TokenizerVersion::new(read_u16(bytes, 44)).ok_or(FullTextPersistenceError::InvalidIndex)?;
    let index = FullTextIndex {
        tokenizer_version,
        documents,
        dictionary,
        total_positions,
    };
    let segment = FullTextSegment {
        metadata: FullTextBuildMetadata {
            index_id: read_u64(bytes, 16),
            table_id: read_u64(bytes, 24),
            column_id: read_u64(bytes, 32),
            schema_version: read_u32(bytes, 40),
            build_generation: read_u64(bytes, 48),
            applied_commit_sequence: read_u64(bytes, 56),
        },
        index,
    };
    segment.validate()?;
    Ok(segment)
}

fn decode_documents(
    cursor: &mut Cursor<'_>,
    document_count: usize,
) -> Result<BTreeMap<RowId, BTreeMap<FieldId, u32>>, FullTextPersistenceError> {
    let mut documents = BTreeMap::new();
    let mut prior_row = None;
    for _ in 0..document_count {
        let row_id = RowId::new(cursor.u64()?).ok_or(FullTextPersistenceError::InvalidIndex)?;
        let field_count =
            usize::try_from(cursor.u32()?).map_err(|_| FullTextPersistenceError::InvalidIndex)?;
        cursor.zeroes(4)?;
        if prior_row.is_some_and(|prior| prior >= row_id) || field_count > MAX_FIELDS_PER_DOCUMENT {
            return Err(FullTextPersistenceError::InvalidIndex);
        }
        prior_row = Some(row_id);
        let mut fields = BTreeMap::new();
        let mut prior_field = None;
        for _ in 0..field_count {
            let field_id =
                FieldId::new(cursor.u64()?).ok_or(FullTextPersistenceError::InvalidIndex)?;
            let length = cursor.u32()?;
            cursor.zeroes(4)?;
            if prior_field.is_some_and(|prior| prior >= field_id) {
                return Err(FullTextPersistenceError::InvalidIndex);
            }
            prior_field = Some(field_id);
            fields.insert(field_id, length);
        }
        documents.insert(row_id, fields);
    }
    Ok(documents)
}

fn decode_dictionary(
    cursor: &mut Cursor<'_>,
    term_count: usize,
    documents: &BTreeMap<RowId, BTreeMap<FieldId, u32>>,
) -> Result<(BTreeMap<TermKey, Vec<Posting>>, usize), FullTextPersistenceError> {
    let mut dictionary = BTreeMap::new();
    let mut prior_key = None;
    let mut total_positions = 0_usize;
    for _ in 0..term_count {
        let field_id = FieldId::new(cursor.u64()?).ok_or(FullTextPersistenceError::InvalidIndex)?;
        let term_length =
            usize::try_from(cursor.u32()?).map_err(|_| FullTextPersistenceError::InvalidIndex)?;
        let posting_count =
            usize::try_from(cursor.u32()?).map_err(|_| FullTextPersistenceError::InvalidIndex)?;
        cursor.zeroes(8)?;
        if term_length == 0 || term_length > MAX_TERM_BYTES || posting_count == 0 {
            return Err(FullTextPersistenceError::InvalidIndex);
        }
        let term = std::str::from_utf8(cursor.bytes(term_length)?)
            .map_err(|_| FullTextPersistenceError::InvalidIndex)?
            .to_owned();
        let key = TermKey { field_id, term };
        if prior_key.as_ref().is_some_and(|prior| prior >= &key) {
            return Err(FullTextPersistenceError::InvalidIndex);
        }
        prior_key = Some(key.clone());
        let postings = decode_postings(cursor, posting_count, field_id, documents)?;
        total_positions = postings
            .iter()
            .try_fold(total_positions, |total, posting| {
                total
                    .checked_add(posting.positions.len())
                    .filter(|count| *count <= MAX_TOTAL_POSITIONS)
                    .ok_or(FullTextPersistenceError::InvalidIndex)
            })?;
        dictionary.insert(key, postings);
    }
    Ok((dictionary, total_positions))
}

fn decode_postings(
    cursor: &mut Cursor<'_>,
    posting_count: usize,
    field_id: FieldId,
    documents: &BTreeMap<RowId, BTreeMap<FieldId, u32>>,
) -> Result<Vec<Posting>, FullTextPersistenceError> {
    let mut postings = Vec::with_capacity(posting_count);
    let mut prior_posting = None;
    for _ in 0..posting_count {
        let row_id = RowId::new(cursor.u64()?).ok_or(FullTextPersistenceError::InvalidIndex)?;
        let position_count =
            usize::try_from(cursor.u32()?).map_err(|_| FullTextPersistenceError::InvalidIndex)?;
        cursor.zeroes(4)?;
        if position_count == 0 || prior_posting.is_some_and(|prior| prior >= row_id) {
            return Err(FullTextPersistenceError::InvalidIndex);
        }
        prior_posting = Some(row_id);
        let length = documents
            .get(&row_id)
            .and_then(|fields| fields.get(&field_id))
            .copied()
            .ok_or(FullTextPersistenceError::InvalidIndex)?;
        let mut positions = Vec::with_capacity(position_count);
        let mut prior_position = None;
        for _ in 0..position_count {
            let position = cursor.u32()?;
            if position >= length || prior_position.is_some_and(|prior| prior >= position) {
                return Err(FullTextPersistenceError::InvalidIndex);
            }
            prior_position = Some(position);
            positions.push(position);
        }
        postings.push(Posting {
            row_id,
            term_frequency: u32::try_from(position_count)
                .map_err(|_| FullTextPersistenceError::InvalidIndex)?,
            positions,
        });
    }
    Ok(postings)
}

fn encode_chain_page(
    index_id: u64,
    offset: u64,
    next: PageId,
    flags: u16,
    chunk: &[u8],
) -> Result<Vec<u8>, FullTextPersistenceError> {
    let mut output = vec![0; CHAIN_HEADER_SIZE];
    put_u32(&mut output, 0, CHAIN_MAGIC);
    put_u16(&mut output, 4, CHAIN_VERSION);
    put_u16(&mut output, 6, flags);
    put_u64(&mut output, 8, index_id);
    put_u64(&mut output, 16, offset);
    put_u64(&mut output, 24, next.0);
    put_u32(
        &mut output,
        32,
        u32::try_from(chunk.len()).map_err(|_| FullTextPersistenceError::SegmentTooLarge)?,
    );
    output.extend_from_slice(chunk);
    Ok(output)
}

fn extend_checked(output: &mut Vec<u8>, length: usize) -> Result<(), FullTextPersistenceError> {
    let end = output
        .len()
        .checked_add(length)
        .filter(|end| *end <= MAX_FULL_TEXT_SEGMENT_BYTES)
        .ok_or(FullTextPersistenceError::SegmentTooLarge)?;
    output.resize(end, 0);
    Ok(())
}

fn extend_bytes(output: &mut Vec<u8>, bytes: &[u8]) -> Result<(), FullTextPersistenceError> {
    extend_checked(output, bytes.len())?;
    let start = output.len() - bytes.len();
    output[start..].copy_from_slice(bytes);
    Ok(())
}

fn segment_checksum(bytes: &[u8]) -> u32 {
    if bytes.len() < CHECKSUM_END {
        return crc32c::crc32c(bytes);
    }
    let checksum = crc32c::crc32c(&bytes[..CHECKSUM_OFFSET]);
    let checksum = crc32c::crc32c_append(checksum, &[0; 4]);
    crc32c::crc32c_append(checksum, &bytes[CHECKSUM_END..])
}

fn put_u16(bytes: &mut [u8], offset: usize, value: u16) {
    bytes[offset..offset + 2].copy_from_slice(&value.to_le_bytes());
}

fn put_u32(bytes: &mut [u8], offset: usize, value: u32) {
    bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}

fn put_u64(bytes: &mut [u8], offset: usize, value: u64) {
    bytes[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
}

fn read_u16(bytes: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes(
        bytes[offset..offset + 2]
            .try_into()
            .expect("checked bounds"),
    )
}

fn read_u32(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(
        bytes[offset..offset + 4]
            .try_into()
            .expect("checked bounds"),
    )
}

fn read_u64(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(
        bytes[offset..offset + 8]
            .try_into()
            .expect("checked bounds"),
    )
}

struct Cursor<'a> {
    bytes: &'a [u8],
    offset: usize,
}

impl<'a> Cursor<'a> {
    const fn new(bytes: &'a [u8], offset: usize) -> Self {
        Self { bytes, offset }
    }

    fn bytes(&mut self, length: usize) -> Result<&'a [u8], FullTextPersistenceError> {
        let end = self
            .offset
            .checked_add(length)
            .filter(|end| *end <= self.bytes.len())
            .ok_or(FullTextPersistenceError::InvalidIndex)?;
        let value = &self.bytes[self.offset..end];
        self.offset = end;
        Ok(value)
    }

    fn u32(&mut self) -> Result<u32, FullTextPersistenceError> {
        Ok(u32::from_le_bytes(
            self.bytes(4)?
                .try_into()
                .map_err(|_| FullTextPersistenceError::InvalidIndex)?,
        ))
    }

    fn u64(&mut self) -> Result<u64, FullTextPersistenceError> {
        Ok(u64::from_le_bytes(
            self.bytes(8)?
                .try_into()
                .map_err(|_| FullTextPersistenceError::InvalidIndex)?,
        ))
    }

    fn zeroes(&mut self, length: usize) -> Result<(), FullTextPersistenceError> {
        if self.bytes(length)?.iter().any(|byte| *byte != 0) {
            return Err(FullTextPersistenceError::InvalidIndex);
        }
        Ok(())
    }

    const fn is_finished(&self) -> bool {
        self.offset == self.bytes.len()
    }
}

/// Full-text segment format or persistence failure.
#[derive(Debug)]
pub enum FullTextPersistenceError {
    /// Buffer/storage access failed.
    Buffer(BufferError),
    /// Physical page access or mutation failed.
    Page(PageError),
    /// Identity, schema, tokenizer, or generation zero is reserved.
    InvalidIdentity,
    /// Segment header, checksum, reserved bytes, or lengths are invalid.
    InvalidHeader,
    /// Dictionary, documents, postings, positions, or counts are invalid.
    InvalidIndex,
    /// Root page zero is reserved.
    InvalidRoot,
    /// One chain page has the wrong physical type.
    WrongPageType(PageId),
    /// A page chain contains a cycle.
    Cycle(PageId),
    /// Chain flags, offsets, links, identity, or chunks are invalid.
    InvalidChain,
    /// Chain and segment identities disagree.
    IdentityMismatch,
    /// Page cannot hold the chain envelope.
    PageTooSmall(usize),
    /// Encoded image exceeds format bounds.
    SegmentTooLarge,
}

impl fmt::Display for FullTextPersistenceError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Buffer(source) => source.fmt(formatter),
            Self::Page(source) => source.fmt(formatter),
            Self::InvalidIdentity => write!(formatter, "invalid full-text segment identity"),
            Self::InvalidHeader => write!(formatter, "invalid full-text segment header"),
            Self::InvalidIndex => write!(formatter, "invalid full-text index encoding"),
            Self::InvalidRoot => write!(formatter, "full-text root zero is reserved"),
            Self::WrongPageType(page) => {
                write!(formatter, "page {} is not a full-text segment", page.0)
            }
            Self::Cycle(page) => write!(formatter, "full-text chain cycles at page {}", page.0),
            Self::InvalidChain => write!(formatter, "invalid full-text page chain"),
            Self::IdentityMismatch => write!(formatter, "full-text segment identity mismatch"),
            Self::PageTooSmall(size) => {
                write!(formatter, "page size {size} cannot hold full-text data")
            }
            Self::SegmentTooLarge => write!(formatter, "full-text segment exceeds format bounds"),
        }
    }
}

impl Error for FullTextPersistenceError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Buffer(source) => Some(source),
            Self::Page(source) => Some(source),
            _ => None,
        }
    }
}

impl From<BufferError> for FullTextPersistenceError {
    fn from(value: BufferError) -> Self {
        Self::Buffer(value)
    }
}

impl From<PageError> for FullTextPersistenceError {
    fn from(value: PageError) -> Self {
        Self::Page(value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{FullTextDocument, FullTextField, Tokenizer, UnicodeAlphanumericTokenizer};
    use coheryn_storage::{CreateOptions, DatabaseFile};

    fn segment() -> FullTextSegment {
        let field = FieldId::new(7).unwrap();
        let index = FullTextIndex::build_v1(
            (1..=256_u64)
                .map(|identity| FullTextDocument {
                    row_id: RowId::new(identity).unwrap(),
                    fields: vec![FullTextField {
                        field_id: field,
                        text: format!("document {identity} searchable database text"),
                    }],
                })
                .collect(),
        )
        .unwrap();
        FullTextSegment {
            metadata: FullTextBuildMetadata {
                index_id: 9,
                table_id: 3,
                column_id: 7,
                schema_version: 2,
                build_generation: 1,
                applied_commit_sequence: 11,
            },
            index,
        }
    }

    #[test]
    fn codec_round_trips_and_rejects_checksum_corruption() {
        let expected = segment();
        let encoded = encode_segment(&expected).unwrap();
        assert_eq!(decode_segment(&encoded).unwrap(), expected);
        let mut corrupt = encoded;
        *corrupt.last_mut().unwrap() ^= 1;
        assert!(matches!(
            decode_segment(&corrupt),
            Err(FullTextPersistenceError::InvalidHeader)
        ));
        assert_eq!(
            expected.index.tokenizer_version(),
            UnicodeAlphanumericTokenizer.version()
        );
    }

    #[test]
    fn immutable_chain_publishes_reopens_and_detects_page_corruption() {
        let directory = tempfile::tempdir().unwrap();
        let database = DatabaseFile::create(
            directory.path().join("full-text.coh"),
            CreateOptions::default(),
        )
        .unwrap();
        let pool = BufferPool::new(database, 4).unwrap();
        let expected = segment();
        let published = publish_full_text_segment(&pool, &expected).unwrap();
        assert!(published.pages.len() > 1);
        let (actual, pages) = open_full_text_segment(&pool, published.root).unwrap();
        assert_eq!(actual, expected);
        assert_eq!(pages, published.pages);

        let last = *published.pages.last().unwrap();
        let page = pool.pin(last).unwrap();
        let mut payload = page.read().unwrap().payload().unwrap().to_vec();
        *payload.last_mut().unwrap() ^= 1;
        page.write().unwrap().replace_payload(&payload).unwrap();
        assert!(open_full_text_segment(&pool, published.root).is_err());
    }
}
