//! Canonical dense-vector values and persistent record encoding.
//!
//! RFC-0008 makes vector records authoritative and keeps heap/index references
//! compact. This crate owns that format without depending on SQL, catalogs, or
//! approximate indexes.

use std::error::Error;
use std::fmt;

mod search;
mod segment;

pub use search::{
    exact_distance, exact_top_k, selected_exact_kernel, ExactKernel, ExactTopK, ScoredVector,
    TypedVector, VectorCandidate, VectorSearchError,
};
pub use segment::{
    exact_scan_records, open_record, open_segment, publish_record, publish_segment,
    ExactScanReport, PublishedVectorRecord, PublishedVectorSegment, VectorScanError,
    VectorSegmentError, MAX_VECTOR_SEGMENT_BYTES, MAX_VECTOR_SEGMENT_RECORDS,
};

const RECORD_MAGIC: u32 = u32::from_le_bytes(*b"COVR");
const RECORD_VERSION: u16 = 1;
const RECORD_HEADER_SIZE: usize = 128;
const RECORD_ALIGNMENT: usize = 64;
const CHECKSUM_OFFSET: usize = 16;
const CHECKSUM_END: usize = 20;

/// Maximum component count accepted by format 0.1.
pub const MAX_VECTOR_DIMENSIONS: u32 = 1_048_576;
/// Maximum canonical component payload accepted by format 0.1.
pub const MAX_VECTOR_BYTES: usize = 16 * 1024 * 1024;
/// Maximum complete record length including header and alignment padding.
pub const MAX_VECTOR_RECORD_BYTES: usize =
    RECORD_HEADER_SIZE + MAX_VECTOR_BYTES + RECORD_ALIGNMENT - 1;

/// Dense-vector component representation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum VectorElementType {
    /// IEEE-754 binary32 components.
    F32 = 1,
    /// IEEE-754 binary16 component bit patterns.
    F16 = 2,
    /// Signed two's-complement 8-bit components.
    I8 = 3,
}

impl VectorElementType {
    /// Returns the canonical byte width of one component.
    pub const fn width(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 => 2,
            Self::I8 => 1,
        }
    }

    const fn from_tag(tag: u8) -> Option<Self> {
        match tag {
            1 => Some(Self::F32),
            2 => Some(Self::F16),
            3 => Some(Self::I8),
            _ => None,
        }
    }
}

/// Distance ordering attached to one vector column/space.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum DistanceMetric {
    /// Cosine distance, where lower values are closer.
    Cosine = 1,
    /// Negative dot product, preserving lower-is-closer ordering.
    NegativeDotProduct = 2,
    /// Squared Euclidean distance.
    SquaredEuclidean = 3,
}

impl DistanceMetric {
    const fn from_tag(tag: u8) -> Option<Self> {
        match tag {
            1 => Some(Self::Cosine),
            2 => Some(Self::NegativeDotProduct),
            3 => Some(Self::SquaredEuclidean),
            _ => None,
        }
    }
}

/// Normalization contract for one semantic vector space.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum NormalizationPolicy {
    /// Values are not required to have a pre-normalized magnitude.
    Unrestricted = 1,
    /// Ingestion must validate a unit-length vector before publication.
    RequiredUnit = 2,
}

impl NormalizationPolicy {
    const fn from_tag(tag: u8) -> Option<Self> {
        match tag {
            1 => Some(Self::Unrestricted),
            2 => Some(Self::RequiredUnit),
            _ => None,
        }
    }
}

/// Stable 256-bit identity for one compatible embedding space.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct VectorSpaceId([u8; 32]);

impl VectorSpaceId {
    /// Creates an identity, reserving all-zero bytes for invalid metadata.
    pub fn new(bytes: [u8; 32]) -> Option<Self> {
        bytes.iter().any(|byte| *byte != 0).then_some(Self(bytes))
    }

    /// Returns the persistent identity bytes.
    pub const fn bytes(self) -> [u8; 32] {
        self.0
    }
}

/// Complete immutable type/space metadata for dense vectors.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct VectorType {
    element_type: VectorElementType,
    dimensions: u32,
    metric: DistanceMetric,
    normalization: NormalizationPolicy,
    space_id: VectorSpaceId,
}

impl VectorType {
    /// Creates validated vector metadata.
    ///
    /// # Errors
    ///
    /// Returns [`VectorError::InvalidDimensions`] for zero or excessive
    /// dimensions, or when the canonical payload would exceed format bounds.
    pub fn new(
        element_type: VectorElementType,
        dimensions: u32,
        metric: DistanceMetric,
        normalization: NormalizationPolicy,
        space_id: VectorSpaceId,
    ) -> Result<Self, VectorError> {
        validate_dimensions(element_type, dimensions)?;
        Ok(Self {
            element_type,
            dimensions,
            metric,
            normalization,
            space_id,
        })
    }

    /// Returns the exact canonical component byte count.
    pub fn payload_length(self) -> usize {
        self.dimensions as usize * self.element_type.width()
    }

    /// Returns the component representation.
    pub const fn element_type(self) -> VectorElementType {
        self.element_type
    }

    /// Returns the exact nonzero component count.
    pub const fn dimensions(self) -> u32 {
        self.dimensions
    }

    /// Returns the configured distance ordering.
    pub const fn metric(self) -> DistanceMetric {
        self.metric
    }

    /// Returns the required normalization behavior.
    pub const fn normalization(self) -> NormalizationPolicy {
        self.normalization
    }

    /// Returns the semantic compatibility identity.
    pub const fn space_id(self) -> VectorSpaceId {
        self.space_id
    }
}

/// Stable nonzero logical vector identity.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct VectorId(u64);

impl VectorId {
    /// Creates a nonzero identity.
    pub const fn new(value: u64) -> Option<Self> {
        if value == 0 {
            None
        } else {
            Some(Self(value))
        }
    }

    /// Returns the persistent integer representation.
    pub const fn get(self) -> u64 {
        self.0
    }
}

/// Compact generation-qualified reference stored in a heap tuple or index.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct VectorReference {
    segment_id: u64,
    vector_id: VectorId,
    generation: u64,
}

impl VectorReference {
    /// Creates a fully qualified vector reference.
    pub const fn new(segment_id: u64, vector_id: VectorId, generation: u64) -> Option<Self> {
        if segment_id == 0 || generation == 0 {
            None
        } else {
            Some(Self {
                segment_id,
                vector_id,
                generation,
            })
        }
    }

    /// Returns the nonzero owning segment identity.
    pub const fn segment_id(self) -> u64 {
        self.segment_id
    }

    /// Returns the stable logical vector identity.
    pub const fn vector_id(self) -> VectorId {
        self.vector_id
    }

    /// Returns the immutable nonzero record generation.
    pub const fn generation(self) -> u64 {
        self.generation
    }
}

/// Owned canonical component payload.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DenseVector {
    element_type: VectorElementType,
    dimensions: u32,
    bytes: Vec<u8>,
}

impl DenseVector {
    /// Encodes finite F32 components as canonical little-endian bits.
    ///
    /// # Errors
    ///
    /// Rejects invalid dimensions and non-finite components.
    pub fn from_f32(values: &[f32]) -> Result<Self, VectorError> {
        let dimensions = dimension_from_len(values.len())?;
        validate_dimensions(VectorElementType::F32, dimensions)?;
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for (index, value) in values.iter().enumerate() {
            if !value.is_finite() {
                return Err(VectorError::NonFiniteComponent { index });
            }
            bytes.extend_from_slice(&value.to_bits().to_le_bytes());
        }
        Ok(Self {
            element_type: VectorElementType::F32,
            dimensions,
            bytes,
        })
    }

    /// Encodes finite IEEE binary16 component bit patterns.
    ///
    /// # Errors
    ///
    /// Rejects invalid dimensions and infinity/NaN bit patterns.
    pub fn from_f16_bits(values: &[u16]) -> Result<Self, VectorError> {
        let dimensions = dimension_from_len(values.len())?;
        validate_dimensions(VectorElementType::F16, dimensions)?;
        let mut bytes = Vec::with_capacity(values.len() * 2);
        for (index, value) in values.iter().enumerate() {
            if value & 0x7c00 == 0x7c00 {
                return Err(VectorError::NonFiniteComponent { index });
            }
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        Ok(Self {
            element_type: VectorElementType::F16,
            dimensions,
            bytes,
        })
    }

    /// Encodes signed I8 components without reinterpretation.
    ///
    /// # Errors
    ///
    /// Rejects invalid dimensions.
    pub fn from_i8(values: &[i8]) -> Result<Self, VectorError> {
        let dimensions = dimension_from_len(values.len())?;
        validate_dimensions(VectorElementType::I8, dimensions)?;
        Ok(Self {
            element_type: VectorElementType::I8,
            dimensions,
            bytes: values.iter().map(|value| value.to_le_bytes()[0]).collect(),
        })
    }

    fn from_canonical_bytes(
        element_type: VectorElementType,
        dimensions: u32,
        bytes: Vec<u8>,
    ) -> Result<Self, VectorError> {
        validate_dimensions(element_type, dimensions)?;
        let expected = usize::try_from(dimensions).expect("u32 fits usize") * element_type.width();
        if bytes.len() != expected {
            return Err(VectorError::InvalidPayloadLength {
                expected,
                actual: bytes.len(),
            });
        }
        validate_finite(element_type, &bytes)?;
        Ok(Self {
            element_type,
            dimensions,
            bytes,
        })
    }

    /// Returns the component representation.
    pub const fn element_type(&self) -> VectorElementType {
        self.element_type
    }

    /// Returns the exact component count.
    pub const fn dimensions(&self) -> u32 {
        self.dimensions
    }

    /// Returns canonical little-endian component bytes.
    pub fn canonical_bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Validates representation, dimensions, and normalization against a type.
    ///
    /// # Errors
    ///
    /// Returns [`VectorError::TypeMismatch`] or
    /// [`VectorError::NormalizationMismatch`] when the value cannot belong to
    /// the declared vector space.
    pub fn validate_for(&self, vector_type: VectorType) -> Result<(), VectorError> {
        if self.element_type != vector_type.element_type
            || self.dimensions != vector_type.dimensions
        {
            return Err(VectorError::TypeMismatch);
        }
        if vector_type.normalization == NormalizationPolicy::RequiredUnit {
            let squared_norm = crate::search::squared_norm(self);
            let tolerance = match self.element_type {
                VectorElementType::F32 => 1.0e-5,
                VectorElementType::F16 => 5.0e-3,
                VectorElementType::I8 => 0.0,
            };
            if (squared_norm - 1.0).abs() > tolerance {
                return Err(VectorError::NormalizationMismatch);
            }
        }
        Ok(())
    }
}

/// One immutable authoritative vector record.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct VectorRecord {
    reference: VectorReference,
    vector_type: VectorType,
    source_hash: [u8; 32],
    vector: DenseVector,
}

impl VectorRecord {
    /// Constructs a type-compatible authoritative record.
    ///
    /// # Errors
    ///
    /// Returns [`VectorError::TypeMismatch`] when the payload representation or
    /// dimension differs from the declared vector type.
    pub fn new(
        reference: VectorReference,
        vector_type: VectorType,
        source_hash: [u8; 32],
        vector: DenseVector,
    ) -> Result<Self, VectorError> {
        vector.validate_for(vector_type)?;
        Ok(Self {
            reference,
            vector_type,
            source_hash,
            vector,
        })
    }

    /// Returns the generation-qualified record reference.
    pub const fn reference(&self) -> VectorReference {
        self.reference
    }

    /// Returns the complete type and semantic-space metadata.
    pub const fn vector_type(&self) -> VectorType {
        self.vector_type
    }

    /// Returns the source-state hash.
    pub const fn source_hash(&self) -> [u8; 32] {
        self.source_hash
    }

    /// Returns the canonical dense-vector payload.
    pub const fn vector(&self) -> &DenseVector {
        &self.vector
    }
}

/// Encodes one record with zero padding to a 64-byte boundary.
///
/// # Errors
///
/// Returns [`VectorError::RecordTooLarge`] if length arithmetic exceeds the
/// persistent record fields or current address space.
pub fn encode_record(record: &VectorRecord) -> Result<Vec<u8>, VectorError> {
    let payload_length = record.vector.bytes.len();
    let unaligned = RECORD_HEADER_SIZE
        .checked_add(payload_length)
        .ok_or(VectorError::RecordTooLarge)?;
    let total_length = align_record_length(unaligned).ok_or(VectorError::RecordTooLarge)?;
    let total_length_u32 = u32::try_from(total_length).map_err(|_| VectorError::RecordTooLarge)?;
    let payload_length_u32 =
        u32::try_from(payload_length).map_err(|_| VectorError::RecordTooLarge)?;
    let mut output = vec![0_u8; total_length];
    put_u32(&mut output, 0, RECORD_MAGIC);
    put_u16(&mut output, 4, RECORD_VERSION);
    put_u16(&mut output, 6, 128);
    put_u32(&mut output, 8, total_length_u32);
    put_u32(&mut output, 12, payload_length_u32);
    put_u64(&mut output, 24, record.reference.segment_id);
    put_u64(&mut output, 32, record.reference.vector_id.get());
    put_u64(&mut output, 40, record.reference.generation);
    put_u32(&mut output, 48, record.vector_type.dimensions);
    output[52] = record.vector_type.element_type as u8;
    output[53] = record.vector_type.metric as u8;
    output[54] = record.vector_type.normalization as u8;
    output[56..88].copy_from_slice(&record.vector_type.space_id.bytes());
    output[88..120].copy_from_slice(&record.source_hash);
    output[RECORD_HEADER_SIZE..RECORD_HEADER_SIZE + payload_length]
        .copy_from_slice(&record.vector.bytes);
    let checksum = checksum(&output);
    put_u32(&mut output, CHECKSUM_OFFSET, checksum);
    Ok(output)
}

/// Decodes and validates one complete authoritative vector record.
///
/// # Errors
///
/// Rejects malformed, unsupported, noncanonical, non-finite, or corrupt input.
pub fn decode_record(bytes: &[u8]) -> Result<VectorRecord, VectorError> {
    if bytes.len() < RECORD_HEADER_SIZE {
        return Err(VectorError::Truncated);
    }
    if get_u32(bytes, 0) != RECORD_MAGIC {
        return Err(VectorError::InvalidMagic);
    }
    let version = get_u16(bytes, 4);
    if version != RECORD_VERSION {
        return Err(VectorError::UnsupportedVersion(version));
    }
    if usize::from(get_u16(bytes, 6)) != RECORD_HEADER_SIZE {
        return Err(VectorError::InvalidHeader);
    }
    let declared = usize::try_from(get_u32(bytes, 8)).map_err(|_| VectorError::RecordTooLarge)?;
    if declared != bytes.len() || declared % RECORD_ALIGNMENT != 0 {
        return Err(VectorError::LengthMismatch {
            declared,
            actual: bytes.len(),
        });
    }
    if bytes[20..24]
        .iter()
        .chain(&bytes[55..56])
        .chain(&bytes[120..128])
        .any(|byte| *byte != 0)
    {
        return Err(VectorError::InvalidReservedBytes);
    }
    if get_u32(bytes, CHECKSUM_OFFSET) != checksum(bytes) {
        return Err(VectorError::ChecksumMismatch);
    }
    let payload_length =
        usize::try_from(get_u32(bytes, 12)).map_err(|_| VectorError::RecordTooLarge)?;
    if payload_length > MAX_VECTOR_BYTES {
        return Err(VectorError::RecordTooLarge);
    }
    let payload_end = RECORD_HEADER_SIZE
        .checked_add(payload_length)
        .ok_or(VectorError::RecordTooLarge)?;
    if payload_end > bytes.len() || bytes[payload_end..].iter().any(|byte| *byte != 0) {
        return Err(VectorError::InvalidPadding);
    }
    let element_type =
        VectorElementType::from_tag(bytes[52]).ok_or(VectorError::UnknownElementType(bytes[52]))?;
    let metric =
        DistanceMetric::from_tag(bytes[53]).ok_or(VectorError::UnknownMetric(bytes[53]))?;
    let normalization = NormalizationPolicy::from_tag(bytes[54])
        .ok_or(VectorError::UnknownNormalization(bytes[54]))?;
    let space_bytes: [u8; 32] = bytes[56..88]
        .try_into()
        .map_err(|_| VectorError::InvalidHeader)?;
    let space_id = VectorSpaceId::new(space_bytes).ok_or(VectorError::ReservedIdentity)?;
    let vector_type = VectorType::new(
        element_type,
        get_u32(bytes, 48),
        metric,
        normalization,
        space_id,
    )?;
    let vector_id = VectorId::new(get_u64(bytes, 32)).ok_or(VectorError::ReservedIdentity)?;
    let reference = VectorReference::new(get_u64(bytes, 24), vector_id, get_u64(bytes, 40))
        .ok_or(VectorError::ReservedIdentity)?;
    let vector = DenseVector::from_canonical_bytes(
        element_type,
        vector_type.dimensions,
        bytes[RECORD_HEADER_SIZE..payload_end].to_vec(),
    )?;
    let source_hash = bytes[88..120]
        .try_into()
        .map_err(|_| VectorError::InvalidHeader)?;
    VectorRecord::new(reference, vector_type, source_hash, vector)
}

fn dimension_from_len(length: usize) -> Result<u32, VectorError> {
    u32::try_from(length).map_err(|_| VectorError::InvalidDimensions)
}

fn validate_dimensions(
    element_type: VectorElementType,
    dimensions: u32,
) -> Result<(), VectorError> {
    if dimensions == 0 || dimensions > MAX_VECTOR_DIMENSIONS {
        return Err(VectorError::InvalidDimensions);
    }
    let bytes = usize::try_from(dimensions)
        .ok()
        .and_then(|value| value.checked_mul(element_type.width()))
        .ok_or(VectorError::InvalidDimensions)?;
    if bytes > MAX_VECTOR_BYTES {
        return Err(VectorError::InvalidDimensions);
    }
    Ok(())
}

fn validate_finite(element_type: VectorElementType, bytes: &[u8]) -> Result<(), VectorError> {
    match element_type {
        VectorElementType::F32 => {
            for (index, component) in bytes.chunks_exact(4).enumerate() {
                let bits = u32::from_le_bytes(component.try_into().expect("four-byte chunk"));
                if f32::from_bits(bits).is_infinite() || f32::from_bits(bits).is_nan() {
                    return Err(VectorError::NonFiniteComponent { index });
                }
            }
        }
        VectorElementType::F16 => {
            for (index, component) in bytes.chunks_exact(2).enumerate() {
                let bits = u16::from_le_bytes(component.try_into().expect("two-byte chunk"));
                if bits & 0x7c00 == 0x7c00 {
                    return Err(VectorError::NonFiniteComponent { index });
                }
            }
        }
        VectorElementType::I8 => {}
    }
    Ok(())
}

fn align_record_length(length: usize) -> Option<usize> {
    length
        .checked_add(RECORD_ALIGNMENT - 1)
        .map(|value| value / RECORD_ALIGNMENT * RECORD_ALIGNMENT)
}

fn checksum(bytes: &[u8]) -> u32 {
    let mut canonical = bytes.to_vec();
    canonical[CHECKSUM_OFFSET..CHECKSUM_END].fill(0);
    crc32c::crc32c(&canonical)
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

/// Vector construction or persistent decoding failure.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum VectorError {
    /// The component count is zero, excessive, or overflows its byte length.
    InvalidDimensions,
    /// A float component is NaN or infinite.
    NonFiniteComponent {
        /// Zero-based component position.
        index: usize,
    },
    /// Payload bytes do not match the declared type and dimensions.
    InvalidPayloadLength {
        /// Required bytes.
        expected: usize,
        /// Observed bytes.
        actual: usize,
    },
    /// Record payload and declared vector metadata disagree.
    TypeMismatch,
    /// A required-unit vector lies outside its representation tolerance.
    NormalizationMismatch,
    /// The complete record is shorter than its fixed header.
    Truncated,
    /// Record magic is not recognized.
    InvalidMagic,
    /// Record format version is unsupported.
    UnsupportedVersion(u16),
    /// Fixed header metadata is malformed.
    InvalidHeader,
    /// A declared record or payload exceeds supported bounds.
    RecordTooLarge,
    /// Declared and supplied record lengths disagree or are not aligned.
    LengthMismatch {
        /// Header-declared length.
        declared: usize,
        /// Supplied byte length.
        actual: usize,
    },
    /// Reserved header fields are not zero.
    InvalidReservedBytes,
    /// Trailing alignment bytes are not canonical zero padding.
    InvalidPadding,
    /// Persistent CRC32C does not match the record bytes.
    ChecksumMismatch,
    /// Element representation tag is unknown.
    UnknownElementType(u8),
    /// Distance metric tag is unknown.
    UnknownMetric(u8),
    /// Normalization-policy tag is unknown.
    UnknownNormalization(u8),
    /// A segment, vector, generation, or semantic-space identity is reserved.
    ReservedIdentity,
}

impl fmt::Display for VectorError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDimensions => write!(formatter, "invalid vector dimensions"),
            Self::NonFiniteComponent { index } => {
                write!(formatter, "vector component {index} is not finite")
            }
            Self::InvalidPayloadLength { expected, actual } => {
                write!(
                    formatter,
                    "vector payload requires {expected} bytes but has {actual}"
                )
            }
            Self::TypeMismatch => write!(formatter, "vector payload does not match its type"),
            Self::NormalizationMismatch => {
                write!(
                    formatter,
                    "vector does not satisfy required unit normalization"
                )
            }
            Self::Truncated => write!(formatter, "vector record is truncated"),
            Self::InvalidMagic => write!(formatter, "invalid vector record magic"),
            Self::UnsupportedVersion(version) => {
                write!(formatter, "unsupported vector record version {version}")
            }
            Self::InvalidHeader => write!(formatter, "invalid vector record header"),
            Self::RecordTooLarge => write!(formatter, "vector record exceeds format bounds"),
            Self::LengthMismatch { declared, actual } => {
                write!(
                    formatter,
                    "vector record declares {declared} bytes but has {actual}"
                )
            }
            Self::InvalidReservedBytes => write!(formatter, "nonzero reserved vector metadata"),
            Self::InvalidPadding => write!(formatter, "invalid vector record alignment padding"),
            Self::ChecksumMismatch => write!(formatter, "vector record checksum mismatch"),
            Self::UnknownElementType(tag) => write!(formatter, "unknown vector element tag {tag}"),
            Self::UnknownMetric(tag) => write!(formatter, "unknown vector metric tag {tag}"),
            Self::UnknownNormalization(tag) => {
                write!(formatter, "unknown vector normalization tag {tag}")
            }
            Self::ReservedIdentity => write!(formatter, "reserved zero vector identity"),
        }
    }
}

impl Error for VectorError {}

#[cfg(test)]
mod tests {
    use super::*;

    fn vector_type(element_type: VectorElementType, dimensions: u32) -> VectorType {
        VectorType::new(
            element_type,
            dimensions,
            DistanceMetric::Cosine,
            NormalizationPolicy::Unrestricted,
            VectorSpaceId::new([7; 32]).unwrap(),
        )
        .unwrap()
    }

    fn reference() -> VectorReference {
        VectorReference::new(11, VectorId::new(19).unwrap(), 3).unwrap()
    }

    #[test]
    fn every_element_representation_round_trips_canonically() {
        for (vector_type, vector) in [
            (
                vector_type(VectorElementType::F32, 3),
                DenseVector::from_f32(&[-0.0, 1.5, -2.25]).unwrap(),
            ),
            (
                vector_type(VectorElementType::F16, 3),
                DenseVector::from_f16_bits(&[0x8000, 0x3e00, 0xc080]).unwrap(),
            ),
            (
                vector_type(VectorElementType::I8, 3),
                DenseVector::from_i8(&[i8::MIN, 0, i8::MAX]).unwrap(),
            ),
        ] {
            let record = VectorRecord::new(reference(), vector_type, [9; 32], vector).unwrap();
            let encoded = encode_record(&record).unwrap();
            assert_eq!(encoded.len() % RECORD_ALIGNMENT, 0);
            assert_eq!(decode_record(&encoded).unwrap(), record);
        }
    }

    #[test]
    fn rejects_invalid_dimensions_and_non_finite_components() {
        assert_eq!(
            DenseVector::from_f32(&[]),
            Err(VectorError::InvalidDimensions)
        );
        assert_eq!(
            DenseVector::from_f32(&[1.0, f32::INFINITY]),
            Err(VectorError::NonFiniteComponent { index: 1 })
        );
        assert_eq!(
            DenseVector::from_f16_bits(&[0x7e00]),
            Err(VectorError::NonFiniteComponent { index: 0 })
        );
        assert!(VectorSpaceId::new([0; 32]).is_none());
        assert!(VectorReference::new(0, VectorId::new(1).unwrap(), 1).is_none());
    }

    #[test]
    fn corruption_reserved_bytes_and_padding_fail_closed() {
        let vector = DenseVector::from_i8(&[1, 2, 3]).unwrap();
        let record = VectorRecord::new(
            reference(),
            vector_type(VectorElementType::I8, 3),
            [5; 32],
            vector,
        )
        .unwrap();
        let encoded = encode_record(&record).unwrap();

        let mut corrupted = encoded.clone();
        corrupted[RECORD_HEADER_SIZE] ^= 0x80;
        assert_eq!(
            decode_record(&corrupted),
            Err(VectorError::ChecksumMismatch)
        );

        let mut reserved = encoded.clone();
        reserved[120] = 1;
        assert_eq!(
            decode_record(&reserved),
            Err(VectorError::InvalidReservedBytes)
        );

        let mut padding = encoded;
        *padding.last_mut().unwrap() = 1;
        let checksum = checksum(&padding);
        put_u32(&mut padding, CHECKSUM_OFFSET, checksum);
        assert_eq!(decode_record(&padding), Err(VectorError::InvalidPadding));
    }
}
