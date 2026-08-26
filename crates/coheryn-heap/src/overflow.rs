use coheryn_page::PageId;
use std::collections::HashSet;
use std::error::Error;
use std::fmt;

const OVERFLOW_MAGIC: u32 = u32::from_le_bytes(*b"COHO");
const OVERFLOW_VERSION: u16 = 1;
const OVERFLOW_HEADER_SIZE: usize = 32;
const FLAG_FIRST: u16 = 1;
const FLAG_LAST: u16 = 2;

/// Encodes a value into linked overflow-page payloads using the supplied page IDs.
///
/// The number of page IDs must exactly equal the number required for the value.
/// Empty values still consume one page so a reference always has a first page.
///
/// # Errors
///
/// Returns [`OverflowError`] for insufficient payload capacity, duplicate or
/// reserved page IDs, page-count mismatch, or unrepresentable value length.
pub fn encode_overflow_chain(
    value: &[u8],
    payload_capacity: usize,
    page_ids: &[PageId],
) -> Result<Vec<Vec<u8>>, OverflowError> {
    let chunk_capacity = payload_capacity
        .checked_sub(OVERFLOW_HEADER_SIZE)
        .filter(|capacity| *capacity > 0)
        .ok_or(OverflowError::PageTooSmall(payload_capacity))?;
    let required = value.len().div_ceil(chunk_capacity).max(1);
    if page_ids.len() != required {
        return Err(OverflowError::PageCountMismatch {
            required,
            supplied: page_ids.len(),
        });
    }
    let mut unique = HashSet::with_capacity(page_ids.len());
    if page_ids
        .iter()
        .any(|page_id| page_id.0 < 2 || !unique.insert(page_id.0))
    {
        return Err(OverflowError::InvalidPageSequence);
    }
    let total_length = u64::try_from(value.len()).map_err(|_| OverflowError::ValueTooLarge)?;
    let mut output = Vec::with_capacity(required);
    for index in 0..page_ids.len() {
        let start = index * chunk_capacity;
        let end = value.len().min(start.saturating_add(chunk_capacity));
        let chunk = &value[start..end];
        let first = index == 0;
        let last = index + 1 == required;
        let mut payload = vec![0_u8; OVERFLOW_HEADER_SIZE + chunk.len()];
        put_u32(&mut payload, 0, OVERFLOW_MAGIC);
        put_u16(&mut payload, 4, OVERFLOW_VERSION);
        let flags = (u16::from(first) * FLAG_FIRST) | (u16::from(last) * FLAG_LAST);
        put_u16(&mut payload, 6, flags);
        put_u64(
            &mut payload,
            8,
            if last { 0 } else { page_ids[index + 1].0 },
        );
        put_u64(&mut payload, 16, if first { total_length } else { 0 });
        put_u32(
            &mut payload,
            24,
            u32::try_from(chunk.len()).map_err(|_| OverflowError::ValueTooLarge)?,
        );
        put_u32(&mut payload, 28, 0);
        payload[OVERFLOW_HEADER_SIZE..].copy_from_slice(chunk);
        output.push(payload);
    }
    Ok(output)
}

/// Validates and reassembles an ordered overflow chain.
///
/// # Errors
///
/// Returns [`OverflowError`] for broken links, repeated page IDs, malformed
/// payloads, invalid first/last markers, or total-length mismatch.
pub fn decode_overflow_chain(pages: &[(PageId, &[u8])]) -> Result<Vec<u8>, OverflowError> {
    if pages.is_empty() {
        return Err(OverflowError::EmptyChain);
    }
    let mut output = Vec::new();
    let mut expected_total = None;
    let mut seen = HashSet::with_capacity(pages.len());
    for (index, (page_id, payload)) in pages.iter().enumerate() {
        if !seen.insert(page_id.0) {
            return Err(OverflowError::CycleDetected(*page_id));
        }
        let decoded = decode_page(payload)?;
        let first = index == 0;
        let last = index + 1 == pages.len();
        if decoded.first != first || decoded.last != last {
            return Err(OverflowError::InvalidPageSequence);
        }
        if first {
            expected_total = Some(decoded.total_length);
        } else if decoded.total_length != 0 {
            return Err(OverflowError::InvalidPageSequence);
        }
        let expected_next = if last { 0 } else { pages[index + 1].0 .0 };
        if decoded.next_page != expected_next {
            return Err(OverflowError::BrokenLink {
                page: *page_id,
                expected: expected_next,
                actual: decoded.next_page,
            });
        }
        output.extend_from_slice(decoded.chunk);
    }
    let expected = expected_total.ok_or(OverflowError::InvalidPageSequence)?;
    let actual = u64::try_from(output.len()).map_err(|_| OverflowError::ValueTooLarge)?;
    if actual != expected {
        return Err(OverflowError::LengthMismatch { expected, actual });
    }
    Ok(output)
}

struct DecodedPage<'a> {
    first: bool,
    last: bool,
    next_page: u64,
    total_length: u64,
    chunk: &'a [u8],
}

fn decode_page(payload: &[u8]) -> Result<DecodedPage<'_>, OverflowError> {
    if payload.len() < OVERFLOW_HEADER_SIZE {
        return Err(OverflowError::Truncated);
    }
    if get_u32(payload, 0) != OVERFLOW_MAGIC {
        return Err(OverflowError::InvalidMagic);
    }
    let version = get_u16(payload, 4);
    if version != OVERFLOW_VERSION {
        return Err(OverflowError::UnsupportedVersion(version));
    }
    let flags = get_u16(payload, 6);
    if flags & !(FLAG_FIRST | FLAG_LAST) != 0 {
        return Err(OverflowError::InvalidFlags(flags));
    }
    let chunk_length =
        usize::try_from(get_u32(payload, 24)).map_err(|_| OverflowError::ValueTooLarge)?;
    if OVERFLOW_HEADER_SIZE.checked_add(chunk_length) != Some(payload.len()) {
        return Err(OverflowError::Truncated);
    }
    let last = flags & FLAG_LAST != 0;
    let next_page = get_u64(payload, 8);
    if last != (next_page == 0) {
        return Err(OverflowError::InvalidPageSequence);
    }
    Ok(DecodedPage {
        first: flags & FLAG_FIRST != 0,
        last,
        next_page,
        total_length: get_u64(payload, 16),
        chunk: &payload[OVERFLOW_HEADER_SIZE..],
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
            .expect("checked overflow bounds"),
    )
}
fn get_u32(buffer: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(
        buffer[offset..offset + 4]
            .try_into()
            .expect("checked overflow bounds"),
    )
}
fn get_u64(buffer: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(
        buffer[offset..offset + 8]
            .try_into()
            .expect("checked overflow bounds"),
    )
}

/// Overflow-chain encoding or validation failure.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum OverflowError {
    /// Physical payload cannot contain an overflow header and data.
    PageTooSmall(usize),
    /// Value length cannot be represented.
    ValueTooLarge,
    /// Caller supplied the wrong number of physical page IDs.
    PageCountMismatch {
        /// Required page count.
        required: usize,
        /// Supplied page count.
        supplied: usize,
    },
    /// Chain contains no first page.
    EmptyChain,
    /// Page payload is truncated or declares the wrong chunk length.
    Truncated,
    /// Overflow magic is invalid.
    InvalidMagic,
    /// Overflow format version is unsupported.
    UnsupportedVersion(u16),
    /// Page flags contain unknown bits.
    InvalidFlags(u16),
    /// First/last markers or supplied page identities are inconsistent.
    InvalidPageSequence,
    /// A next-page pointer does not match the provided successor.
    BrokenLink {
        /// Page containing the broken link.
        page: PageId,
        /// Required next physical page, or zero at chain end.
        expected: u64,
        /// Encoded next physical page.
        actual: u64,
    },
    /// A physical page occurs more than once.
    CycleDetected(PageId),
    /// Reassembled value length disagrees with the first page.
    LengthMismatch {
        /// Length declared by the first page.
        expected: u64,
        /// Reassembled chunk length.
        actual: u64,
    },
}

impl fmt::Display for OverflowError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PageTooSmall(size) => {
                write!(formatter, "overflow payload capacity {size} is too small")
            }
            Self::ValueTooLarge => write!(formatter, "overflow value is too large"),
            Self::PageCountMismatch { required, supplied } => {
                write!(
                    formatter,
                    "overflow chain requires {required} pages, supplied {supplied}"
                )
            }
            Self::EmptyChain => write!(formatter, "overflow chain is empty"),
            Self::Truncated => write!(formatter, "overflow page is truncated"),
            Self::InvalidMagic => write!(formatter, "invalid overflow-page magic"),
            Self::UnsupportedVersion(version) => {
                write!(formatter, "unsupported overflow version {version}")
            }
            Self::InvalidFlags(flags) => write!(formatter, "invalid overflow flags 0x{flags:04x}"),
            Self::InvalidPageSequence => write!(formatter, "invalid overflow page sequence"),
            Self::BrokenLink {
                page,
                expected,
                actual,
            } => write!(
                formatter,
                "overflow page {} links to {actual}, expected {expected}",
                page.0
            ),
            Self::CycleDetected(page) => {
                write!(formatter, "overflow cycle repeats page {}", page.0)
            }
            Self::LengthMismatch { expected, actual } => {
                write!(
                    formatter,
                    "overflow value declares {expected} bytes but reconstructs {actual}"
                )
            }
        }
    }
}

impl Error for OverflowError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multi_page_chain_round_trips() {
        let value: Vec<u8> = (0_u8..250).collect();
        let ids = [PageId(10), PageId(11), PageId(12), PageId(13)];
        let encoded = encode_overflow_chain(&value, 100, &ids).unwrap();
        let borrowed: Vec<_> = ids
            .iter()
            .copied()
            .zip(encoded.iter().map(Vec::as_slice))
            .collect();
        assert_eq!(decode_overflow_chain(&borrowed).unwrap(), value);
    }

    #[test]
    fn detects_broken_link() {
        let ids = [PageId(10), PageId(11)];
        let mut encoded = encode_overflow_chain(&[7; 90], 80, &ids).unwrap();
        put_u64(&mut encoded[0], 8, 99);
        let borrowed: Vec<_> = ids
            .iter()
            .copied()
            .zip(encoded.iter().map(Vec::as_slice))
            .collect();
        assert!(matches!(
            decode_overflow_chain(&borrowed),
            Err(OverflowError::BrokenLink { .. })
        ));
    }
}
