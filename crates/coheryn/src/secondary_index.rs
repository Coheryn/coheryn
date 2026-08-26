use coheryn_catalog::LogicalType;
use coheryn_sql::ScalarValue;
use coheryn_types::RowId;
use std::error::Error;
use std::fmt;

const KEY_VERSION: u8 = 1;
const NULL_MARKER: u8 = 0;
const VALUE_MARKER: u8 = 1;

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct EncodedIndexKey {
    pub(crate) bytes: Vec<u8>,
    pub(crate) equality_matchable: bool,
}

pub(crate) fn encode_key(
    logical_type: LogicalType,
    value: &ScalarValue,
) -> Result<EncodedIndexKey, IndexCodecError> {
    let mut output = vec![KEY_VERSION];
    if matches!(value, ScalarValue::Null) {
        output.push(NULL_MARKER);
        return Ok(EncodedIndexKey {
            bytes: output,
            equality_matchable: false,
        });
    }
    output.push(VALUE_MARKER);
    match (logical_type, value) {
        (LogicalType::Boolean, ScalarValue::Boolean(value)) => output.push(u8::from(*value)),
        (LogicalType::Int64, ScalarValue::Int64(value)) => {
            let bits = u64::from_be_bytes(value.to_be_bytes());
            output.extend_from_slice(&(bits ^ (1_u64 << 63)).to_be_bytes());
        }
        (LogicalType::UInt64, ScalarValue::UInt64(value)) => {
            output.extend_from_slice(&value.to_be_bytes());
        }
        (LogicalType::Float64, ScalarValue::Float64(value)) if value.is_nan() => {
            output.extend_from_slice(&canonical_nan().to_be_bytes());
            return Ok(EncodedIndexKey {
                bytes: output,
                equality_matchable: false,
            });
        }
        (LogicalType::Float64, ScalarValue::Float64(value)) => {
            let value = if *value == 0.0 { 0.0 } else { *value };
            let bits = value.to_bits();
            let ordered = if bits & (1_u64 << 63) == 0 {
                bits ^ (1_u64 << 63)
            } else {
                !bits
            };
            output.extend_from_slice(&ordered.to_be_bytes());
        }
        (LogicalType::Text, ScalarValue::Text(value)) => {
            put_variable(&mut output, value.as_bytes())?;
        }
        (LogicalType::Blob, ScalarValue::Blob(value)) => put_variable(&mut output, value)?,
        _ => return Err(IndexCodecError::TypeMismatch),
    }
    Ok(EncodedIndexKey {
        bytes: output,
        equality_matchable: true,
    })
}

fn canonical_nan() -> u64 {
    let bits = f64::NAN.to_bits();
    bits ^ (1_u64 << 63)
}

fn put_variable(output: &mut Vec<u8>, value: &[u8]) -> Result<(), IndexCodecError> {
    let length = u32::try_from(value.len()).map_err(|_| IndexCodecError::ValueTooLarge)?;
    output.extend_from_slice(&length.to_be_bytes());
    output.extend_from_slice(value);
    Ok(())
}

pub(crate) fn encode_row_id(row_id: RowId) -> [u8; 8] {
    row_id.get().to_be_bytes()
}

pub(crate) fn decode_row_id(bytes: &[u8]) -> Result<RowId, IndexCodecError> {
    let bytes: [u8; 8] = bytes
        .try_into()
        .map_err(|_| IndexCodecError::InvalidRowId)?;
    RowId::new(u64::from_be_bytes(bytes)).ok_or(IndexCodecError::InvalidRowId)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
/// Failure to encode or decode the persistent secondary-index representation.
pub enum IndexCodecError {
    /// A scalar does not match the indexed column's catalog type.
    TypeMismatch,
    /// A variable-width scalar cannot be represented by the format's length field.
    ValueTooLarge,
    /// A leaf value is not exactly one valid, nonzero logical row identity.
    InvalidRowId,
}

impl fmt::Display for IndexCodecError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TypeMismatch => write!(formatter, "secondary-index key type mismatch"),
            Self::ValueTooLarge => write!(formatter, "secondary-index key value is too large"),
            Self::InvalidRowId => write!(formatter, "secondary-index row reference is invalid"),
        }
    }
}

impl Error for IndexCodecError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_keys_and_row_references_are_stable() {
        let boolean_false = encode_key(LogicalType::Boolean, &ScalarValue::Boolean(false))
            .unwrap()
            .bytes;
        let boolean_true = encode_key(LogicalType::Boolean, &ScalarValue::Boolean(true))
            .unwrap()
            .bytes;
        assert!(boolean_false < boolean_true);
        let negative = encode_key(LogicalType::Int64, &ScalarValue::Int64(-1))
            .unwrap()
            .bytes;
        let positive = encode_key(LogicalType::Int64, &ScalarValue::Int64(1))
            .unwrap()
            .bytes;
        assert!(negative < positive);
        assert!(
            encode_key(LogicalType::UInt64, &ScalarValue::UInt64(1))
                .unwrap()
                .bytes
                < encode_key(LogicalType::UInt64, &ScalarValue::UInt64(2))
                    .unwrap()
                    .bytes
        );
        assert_eq!(
            encode_key(LogicalType::Text, &ScalarValue::Text("x".into()))
                .unwrap()
                .bytes,
            encode_key(LogicalType::Blob, &ScalarValue::Blob(vec![b'x']))
                .unwrap()
                .bytes
        );
        assert_eq!(
            encode_key(LogicalType::Float64, &ScalarValue::Float64(-0.0)).unwrap(),
            encode_key(LogicalType::Float64, &ScalarValue::Float64(0.0)).unwrap()
        );
        assert!(
            !encode_key(LogicalType::Float64, &ScalarValue::Float64(f64::NAN))
                .unwrap()
                .equality_matchable
        );
        assert_eq!(
            encode_key(LogicalType::Text, &ScalarValue::Null).unwrap(),
            EncodedIndexKey {
                bytes: vec![KEY_VERSION, NULL_MARKER],
                equality_matchable: false,
            }
        );
        let row_id = RowId::new(42).unwrap();
        assert_eq!(decode_row_id(&encode_row_id(row_id)).unwrap(), row_id);
        assert_eq!(decode_row_id(&[0; 8]), Err(IndexCodecError::InvalidRowId));
        assert_eq!(decode_row_id(&[1, 2]), Err(IndexCodecError::InvalidRowId));
        assert_eq!(
            encode_key(LogicalType::Text, &ScalarValue::Int64(1)),
            Err(IndexCodecError::TypeMismatch)
        );
    }
}
