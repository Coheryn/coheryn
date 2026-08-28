use std::error::Error;
use std::fmt;

use coheryn_vector::{VectorId, VectorReference};

const ROW_MAGIC: u32 = u32::from_le_bytes(*b"COHT");
const ROW_VERSION: u16 = 1;
const ROW_HEADER_SIZE: usize = 48;

const TYPE_BOOLEAN: u8 = 1;
const TYPE_INT64: u8 = 2;
const TYPE_UINT64: u8 = 3;
const TYPE_FLOAT64: u8 = 4;
const TYPE_TEXT: u8 = 5;
const TYPE_BLOB: u8 = 6;
const TYPE_OVERFLOW: u8 = 7;
const TYPE_VECTOR_REFERENCE: u8 = 8;

/// Reference to a large value stored outside the heap tuple.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct OverflowRef {
    /// First physical page in the overflow chain.
    pub first_page: u64,
    /// Complete logical value length.
    pub length: u64,
}

/// Physical scalar representation stored in a row tuple.
#[derive(Clone, Debug, PartialEq)]
pub enum StoredValue {
    /// SQL null.
    Null,
    /// Boolean.
    Boolean(bool),
    /// Signed integer.
    Int64(i64),
    /// Unsigned integer.
    UInt64(u64),
    /// IEEE-754 double.
    Float64(f64),
    /// Inline UTF-8 text.
    Text(String),
    /// Inline bytes.
    Blob(Vec<u8>),
    /// Out-of-line text/blob reference.
    Overflow(OverflowRef),
    /// Generation-qualified reference to an authoritative vector record.
    Vector(VectorReference),
}

/// Version and visibility fields persisted with each tuple.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct RowMetadata {
    /// Table schema version used to encode the columns.
    pub schema_version: u32,
    /// Transaction that created this tuple version; zero before MVCC is active.
    pub created_tx: u64,
    /// Transaction that deleted this version; zero means not deleted.
    pub deleted_tx: u64,
    /// Commit sequence controlling snapshot visibility; zero means uncommitted.
    pub commit_sequence: u64,
    /// Tuple-level format flags.
    pub flags: u32,
}

/// Fully decoded persistent row.
#[derive(Clone, Debug, PartialEq)]
pub struct RowRecord {
    /// Tuple metadata.
    pub metadata: RowMetadata,
    /// Ordered physical column values.
    pub values: Vec<StoredValue>,
}

/// Encodes one row using a null bitmap and offset table.
///
/// # Errors
///
/// Returns [`RowError`] when the number of columns or encoded row length
/// exceeds the format's 32-bit bounds.
pub fn encode_row(metadata: RowMetadata, values: &[StoredValue]) -> Result<Vec<u8>, RowError> {
    let column_count = u16::try_from(values.len()).map_err(|_| RowError::TooManyColumns)?;
    let bitmap_length = values.len().div_ceil(8);
    let bitmap_length_u16 = u16::try_from(bitmap_length).map_err(|_| RowError::TooManyColumns)?;
    let offsets_length = values
        .len()
        .checked_add(1)
        .and_then(|count| count.checked_mul(4))
        .ok_or(RowError::RowTooLarge)?;
    let body_start = ROW_HEADER_SIZE
        .checked_add(bitmap_length)
        .and_then(|size| size.checked_add(offsets_length))
        .ok_or(RowError::RowTooLarge)?;
    let mut data = Vec::new();
    let mut offsets = Vec::with_capacity(values.len() + 1);
    let mut null_bitmap = vec![0_u8; bitmap_length];

    for (index, value) in values.iter().enumerate() {
        offsets.push(u32::try_from(data.len()).map_err(|_| RowError::RowTooLarge)?);
        match value {
            StoredValue::Null => null_bitmap[index / 8] |= 1 << (index % 8),
            StoredValue::Boolean(value) => {
                data.push(TYPE_BOOLEAN);
                data.push(u8::from(*value));
            }
            StoredValue::Int64(value) => {
                data.push(TYPE_INT64);
                data.extend_from_slice(&value.to_le_bytes());
            }
            StoredValue::UInt64(value) => {
                data.push(TYPE_UINT64);
                data.extend_from_slice(&value.to_le_bytes());
            }
            StoredValue::Float64(value) => {
                data.push(TYPE_FLOAT64);
                data.extend_from_slice(&value.to_bits().to_le_bytes());
            }
            StoredValue::Text(value) => {
                data.push(TYPE_TEXT);
                data.extend_from_slice(value.as_bytes());
            }
            StoredValue::Blob(value) => {
                data.push(TYPE_BLOB);
                data.extend_from_slice(value);
            }
            StoredValue::Overflow(value) => {
                data.push(TYPE_OVERFLOW);
                data.extend_from_slice(&value.first_page.to_le_bytes());
                data.extend_from_slice(&value.length.to_le_bytes());
            }
            StoredValue::Vector(value) => {
                data.push(TYPE_VECTOR_REFERENCE);
                data.extend_from_slice(&value.segment_id().to_le_bytes());
                data.extend_from_slice(&value.vector_id().get().to_le_bytes());
                data.extend_from_slice(&value.generation().to_le_bytes());
            }
        }
    }
    offsets.push(u32::try_from(data.len()).map_err(|_| RowError::RowTooLarge)?);

    let total_length = body_start
        .checked_add(data.len())
        .ok_or(RowError::RowTooLarge)?;
    let total_length_u32 = u32::try_from(total_length).map_err(|_| RowError::RowTooLarge)?;
    let mut output = vec![0_u8; body_start];
    put_u32(&mut output, 0, ROW_MAGIC);
    put_u16(&mut output, 4, ROW_VERSION);
    put_u16(&mut output, 6, column_count);
    put_u32(&mut output, 8, metadata.schema_version);
    put_u32(&mut output, 12, metadata.flags);
    put_u64(&mut output, 16, metadata.created_tx);
    put_u64(&mut output, 24, metadata.deleted_tx);
    put_u64(&mut output, 32, metadata.commit_sequence);
    put_u16(&mut output, 40, bitmap_length_u16);
    put_u16(&mut output, 42, 0);
    put_u32(&mut output, 44, total_length_u32);
    output[ROW_HEADER_SIZE..ROW_HEADER_SIZE + bitmap_length].copy_from_slice(&null_bitmap);
    let offsets_start = ROW_HEADER_SIZE + bitmap_length;
    for (index, offset) in offsets.into_iter().enumerate() {
        put_u32(&mut output, offsets_start + index * 4, offset);
    }
    output.extend_from_slice(&data);
    Ok(output)
}

/// Decodes and strictly bounds-checks one persistent row.
///
/// # Errors
///
/// Returns [`RowError`] for malformed headers, offsets, scalar encodings, null
/// metadata, or UTF-8.
pub fn decode_row(bytes: &[u8]) -> Result<RowRecord, RowError> {
    if bytes.len() < ROW_HEADER_SIZE {
        return Err(RowError::Truncated);
    }
    if get_u32(bytes, 0) != ROW_MAGIC {
        return Err(RowError::InvalidMagic);
    }
    let version = get_u16(bytes, 4);
    if version != ROW_VERSION {
        return Err(RowError::UnsupportedVersion(version));
    }
    let column_count = usize::from(get_u16(bytes, 6));
    let bitmap_length = usize::from(get_u16(bytes, 40));
    if bitmap_length != column_count.div_ceil(8) {
        return Err(RowError::InvalidNullBitmap);
    }
    let declared_length = usize::try_from(get_u32(bytes, 44)).map_err(|_| RowError::RowTooLarge)?;
    if declared_length != bytes.len() {
        return Err(RowError::LengthMismatch {
            declared: declared_length,
            actual: bytes.len(),
        });
    }
    let offset_count = column_count.checked_add(1).ok_or(RowError::RowTooLarge)?;
    let data_start = ROW_HEADER_SIZE
        .checked_add(bitmap_length)
        .and_then(|value| value.checked_add(offset_count.checked_mul(4)?))
        .ok_or(RowError::RowTooLarge)?;
    if data_start > bytes.len() {
        return Err(RowError::Truncated);
    }
    let bitmap = &bytes[ROW_HEADER_SIZE..ROW_HEADER_SIZE + bitmap_length];
    let offsets_start = ROW_HEADER_SIZE + bitmap_length;
    let data = &bytes[data_start..];
    let mut offsets = Vec::with_capacity(offset_count);
    for index in 0..offset_count {
        let offset = usize::try_from(get_u32(bytes, offsets_start + index * 4))
            .map_err(|_| RowError::RowTooLarge)?;
        if offset > data.len() || offsets.last().is_some_and(|previous| *previous > offset) {
            return Err(RowError::InvalidOffsets);
        }
        offsets.push(offset);
    }
    if offsets.first() != Some(&0) || offsets.last() != Some(&data.len()) {
        return Err(RowError::InvalidOffsets);
    }

    let mut values = Vec::with_capacity(column_count);
    for index in 0..column_count {
        let start = offsets[index];
        let end = offsets[index + 1];
        let is_null = bitmap[index / 8] & (1 << (index % 8)) != 0;
        if is_null {
            if start != end {
                return Err(RowError::InvalidNullBitmap);
            }
            values.push(StoredValue::Null);
        } else {
            values.push(decode_value(&data[start..end])?);
        }
    }
    Ok(RowRecord {
        metadata: RowMetadata {
            schema_version: get_u32(bytes, 8),
            flags: get_u32(bytes, 12),
            created_tx: get_u64(bytes, 16),
            deleted_tx: get_u64(bytes, 24),
            commit_sequence: get_u64(bytes, 32),
        },
        values,
    })
}

fn decode_value(bytes: &[u8]) -> Result<StoredValue, RowError> {
    let (&tag, body) = bytes.split_first().ok_or(RowError::MissingTypeTag)?;
    match tag {
        TYPE_BOOLEAN if body == [0] => Ok(StoredValue::Boolean(false)),
        TYPE_BOOLEAN if body == [1] => Ok(StoredValue::Boolean(true)),
        TYPE_BOOLEAN => Err(RowError::InvalidScalar("boolean")),
        TYPE_INT64 if body.len() == 8 => Ok(StoredValue::Int64(i64::from_le_bytes(
            body.try_into()
                .map_err(|_| RowError::InvalidScalar("int64"))?,
        ))),
        TYPE_UINT64 if body.len() == 8 => Ok(StoredValue::UInt64(u64::from_le_bytes(
            body.try_into()
                .map_err(|_| RowError::InvalidScalar("uint64"))?,
        ))),
        TYPE_FLOAT64 if body.len() == 8 => {
            Ok(StoredValue::Float64(f64::from_bits(u64::from_le_bytes(
                body.try_into()
                    .map_err(|_| RowError::InvalidScalar("float64"))?,
            ))))
        }
        TYPE_TEXT => Ok(StoredValue::Text(
            std::str::from_utf8(body)
                .map_err(|_| RowError::InvalidUtf8)?
                .to_owned(),
        )),
        TYPE_BLOB => Ok(StoredValue::Blob(body.to_vec())),
        TYPE_OVERFLOW if body.len() == 16 => Ok(StoredValue::Overflow(OverflowRef {
            first_page: get_u64(body, 0),
            length: get_u64(body, 8),
        })),
        TYPE_OVERFLOW => Err(RowError::InvalidScalar("overflow reference")),
        TYPE_VECTOR_REFERENCE if body.len() == 24 => {
            let vector_id = VectorId::new(get_u64(body, 8))
                .ok_or(RowError::InvalidScalar("vector reference"))?;
            VectorReference::new(get_u64(body, 0), vector_id, get_u64(body, 16))
                .map(StoredValue::Vector)
                .ok_or(RowError::InvalidScalar("vector reference"))
        }
        TYPE_VECTOR_REFERENCE => Err(RowError::InvalidScalar("vector reference")),
        other => Err(RowError::UnknownType(other)),
    }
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
            .expect("checked row bounds"),
    )
}
fn get_u32(buffer: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(
        buffer[offset..offset + 4]
            .try_into()
            .expect("checked row bounds"),
    )
}
fn get_u64(buffer: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(
        buffer[offset..offset + 8]
            .try_into()
            .expect("checked scalar bounds"),
    )
}

/// Persistent row encoding failure.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum RowError {
    /// Row header or auxiliary structures are truncated.
    Truncated,
    /// Tuple magic is not recognized.
    InvalidMagic,
    /// Tuple version is unsupported.
    UnsupportedVersion(u16),
    /// Column count exceeds the format limit.
    TooManyColumns,
    /// Total encoded length exceeds format or address-space limits.
    RowTooLarge,
    /// Header length does not match the supplied tuple slice.
    LengthMismatch {
        /// Header-declared length.
        declared: usize,
        /// Supplied slice length.
        actual: usize,
    },
    /// Null bitmap length/content conflicts with value offsets.
    InvalidNullBitmap,
    /// Offset table is unordered or outside the data region.
    InvalidOffsets,
    /// A non-null cell has no type byte.
    MissingTypeTag,
    /// Type tag is not part of format version 1.
    UnknownType(u8),
    /// Fixed-width or domain-constrained scalar is malformed.
    InvalidScalar(&'static str),
    /// Text cell is not valid UTF-8.
    InvalidUtf8,
}

impl fmt::Display for RowError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Truncated => write!(formatter, "row is truncated"),
            Self::InvalidMagic => write!(formatter, "invalid row magic"),
            Self::UnsupportedVersion(version) => {
                write!(formatter, "unsupported row version {version}")
            }
            Self::TooManyColumns => write!(formatter, "row has too many columns"),
            Self::RowTooLarge => write!(formatter, "encoded row is too large"),
            Self::LengthMismatch { declared, actual } => {
                write!(formatter, "row declares {declared} bytes but has {actual}")
            }
            Self::InvalidNullBitmap => write!(formatter, "invalid row null bitmap"),
            Self::InvalidOffsets => write!(formatter, "invalid row offset table"),
            Self::MissingTypeTag => write!(formatter, "non-null cell has no type tag"),
            Self::UnknownType(tag) => write!(formatter, "unknown row value type {tag}"),
            Self::InvalidScalar(kind) => write!(formatter, "invalid {kind} encoding"),
            Self::InvalidUtf8 => write!(formatter, "text cell is not valid UTF-8"),
        }
    }
}

impl Error for RowError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn row_round_trip_preserves_metadata_and_values() {
        let record = RowRecord {
            metadata: RowMetadata {
                schema_version: 3,
                created_tx: 11,
                deleted_tx: 0,
                commit_sequence: 19,
                flags: 2,
            },
            values: vec![
                StoredValue::Null,
                StoredValue::Boolean(true),
                StoredValue::Int64(-42),
                StoredValue::UInt64(42),
                StoredValue::Float64(1.5),
                StoredValue::Text("Dhaka".into()),
                StoredValue::Blob(vec![0, 1, 2]),
                StoredValue::Overflow(OverflowRef {
                    first_page: 91,
                    length: 1_000_000,
                }),
                StoredValue::Vector(VectorReference::new(4, VectorId::new(8).unwrap(), 2).unwrap()),
            ],
        };
        let encoded = encode_row(record.metadata, &record.values).unwrap();
        assert_eq!(decode_row(&encoded).unwrap(), record);
    }

    #[test]
    fn rejects_non_monotonic_offsets() {
        let mut encoded =
            encode_row(RowMetadata::default(), &[StoredValue::Text("x".into())]).unwrap();
        put_u32(&mut encoded, ROW_HEADER_SIZE + 4, 0);
        assert!(matches!(
            decode_row(&encoded),
            Err(RowError::InvalidOffsets)
        ));
    }
}
