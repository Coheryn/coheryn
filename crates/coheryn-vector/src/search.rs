use crate::{DenseVector, DistanceMetric, VectorElementType, VectorReference, VectorType};
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::error::Error;
use std::fmt;

/// Exact distance implementation selected for a vector type on this host.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ExactKernel {
    /// Portable scalar F64 oracle.
    Scalar,
    /// `ARMv8` Advanced SIMD (NEON) with scalar-order accumulation.
    Neon,
    /// x86-64 SSE2 with scalar-order accumulation.
    Sse2,
}

/// Reports the exact kernel selected for one complete vector type.
pub fn selected_exact_kernel(vector_type: VectorType) -> ExactKernel {
    if vector_type.element_type() != VectorElementType::F32 {
        return ExactKernel::Scalar;
    }
    match coheryn_vector_simd::selected_f32_kernel(vector_type.dimensions() as usize) {
        coheryn_vector_simd::F32Kernel::Scalar => ExactKernel::Scalar,
        coheryn_vector_simd::F32Kernel::Neon => ExactKernel::Neon,
        coheryn_vector_simd::F32Kernel::Sse2 => ExactKernel::Sse2,
    }
}

/// A dense vector validated against its complete semantic type.
///
/// The wrapper keeps representation, dimensions, normalization, metric, and
/// semantic-space identity attached to a borrowed value at search boundaries.
#[derive(Clone, Copy, Debug)]
pub struct TypedVector<'a> {
    vector_type: VectorType,
    vector: &'a DenseVector,
}

impl<'a> TypedVector<'a> {
    /// Validates and binds a dense value to its complete vector type.
    ///
    /// # Errors
    ///
    /// Returns [`VectorSearchError::TypeOrNormalizationMismatch`] when the
    /// representation, dimensions, or required normalization do not match.
    pub fn new(
        vector_type: VectorType,
        vector: &'a DenseVector,
    ) -> Result<Self, VectorSearchError> {
        vector
            .validate_for(vector_type)
            .map_err(|_| VectorSearchError::TypeOrNormalizationMismatch)?;
        Ok(Self {
            vector_type,
            vector,
        })
    }

    /// Returns the complete semantic vector type.
    pub const fn vector_type(self) -> VectorType {
        self.vector_type
    }

    /// Returns the validated dense value.
    pub const fn vector(self) -> &'a DenseVector {
        self.vector
    }
}

/// One borrowed exact-search candidate.
#[derive(Clone, Copy, Debug)]
pub struct VectorCandidate<'a> {
    reference: VectorReference,
    vector: TypedVector<'a>,
}

impl<'a> VectorCandidate<'a> {
    /// Creates a candidate with a stable deterministic identity.
    pub const fn new(reference: VectorReference, vector: TypedVector<'a>) -> Self {
        Self { reference, vector }
    }

    /// Returns the generation-qualified candidate identity.
    pub const fn reference(self) -> VectorReference {
        self.reference
    }

    /// Returns the candidate value.
    pub const fn vector(self) -> TypedVector<'a> {
        self.vector
    }
}

/// One exact-search result ordered by ascending distance then stable identity.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScoredVector {
    /// Generation-qualified candidate identity.
    pub reference: VectorReference,
    /// Finite lower-is-closer metric value.
    pub distance: f64,
}

/// Streaming exact top-K selector with bounded result memory.
///
/// Candidates can be decoded and discarded one at a time. The selector keeps
/// only the best `k` scored references and therefore does not retain vector
/// payloads or grow with the scanned collection.
#[derive(Debug)]
pub struct ExactTopK<'a> {
    query: TypedVector<'a>,
    selected: BinaryHeap<HeapEntry>,
    k: usize,
}

impl<'a> ExactTopK<'a> {
    /// Creates a selector for a nonzero result count.
    ///
    /// # Errors
    ///
    /// Returns [`VectorSearchError::ZeroK`] when `k` is zero.
    pub fn new(query: TypedVector<'a>, k: usize) -> Result<Self, VectorSearchError> {
        if k == 0 {
            return Err(VectorSearchError::ZeroK);
        }
        Ok(Self {
            query,
            selected: BinaryHeap::with_capacity(k),
            k,
        })
    }

    /// Scores and conditionally retains one candidate.
    ///
    /// # Errors
    ///
    /// Propagates incompatible-space or cosine zero-norm failures.
    pub fn consider(&mut self, candidate: VectorCandidate<'_>) -> Result<(), VectorSearchError> {
        let scored = ScoredVector {
            reference: candidate.reference,
            distance: exact_distance(self.query, candidate.vector)?,
        };
        let entry = HeapEntry(scored);
        if self.selected.len() < self.k {
            self.selected.push(entry);
        } else if self.selected.peek().is_some_and(|worst| entry < *worst) {
            self.selected.pop();
            self.selected.push(entry);
        }
        Ok(())
    }

    /// Returns retained results in canonical nearest-first order.
    pub fn finish(self) -> Vec<ScoredVector> {
        let mut output: Vec<_> = self.selected.into_iter().map(|entry| entry.0).collect();
        output.sort_by(score_order);
        output
    }
}

/// Computes the exact distance required by the shared typed metadata.
///
/// Eligible F32 values use an architecture SIMD kernel; all other values use
/// the scalar oracle. Both widen components to F64 and accumulate in stable
/// ordinal order. I8 conversion is exact, and negative zero is canonicalized.
///
/// # Errors
///
/// Returns [`VectorSearchError::IncompatibleVectorSpace`] unless both typed
/// views have exactly equal metadata, or [`VectorSearchError::ZeroNorm`] when
/// cosine distance receives a zero-magnitude vector.
pub fn exact_distance(
    left: TypedVector<'_>,
    right: TypedVector<'_>,
) -> Result<f64, VectorSearchError> {
    if left.vector_type != right.vector_type {
        return Err(VectorSearchError::IncompatibleVectorSpace);
    }
    let vector_type = left.vector_type;
    let left = left.vector;
    let right = right.vector;
    if vector_type.element_type() == VectorElementType::F32 {
        let bytes = (left.canonical_bytes(), right.canonical_bytes());
        match vector_type.metric() {
            DistanceMetric::Cosine => {
                if let Some((dot, left_squared, right_squared)) =
                    coheryn_vector_simd::cosine_terms_f32(bytes.0, bytes.1)
                {
                    return finish_distance(
                        vector_type.metric(),
                        dot,
                        left_squared,
                        right_squared,
                        0.0,
                    );
                }
            }
            DistanceMetric::NegativeDotProduct => {
                if let Some(dot) = coheryn_vector_simd::dot_f32(bytes.0, bytes.1) {
                    return finish_distance(vector_type.metric(), dot, 0.0, 0.0, 0.0);
                }
            }
            DistanceMetric::SquaredEuclidean => {
                if let Some(difference_squared) =
                    coheryn_vector_simd::squared_euclidean_f32(bytes.0, bytes.1)
                {
                    return finish_distance(
                        vector_type.metric(),
                        0.0,
                        0.0,
                        0.0,
                        difference_squared,
                    );
                }
            }
        }
    }
    scalar_distance(vector_type, left, right)
}

fn scalar_distance(
    vector_type: VectorType,
    left: &DenseVector,
    right: &DenseVector,
) -> Result<f64, VectorSearchError> {
    let mut dot = 0.0_f64;
    let mut left_squared = 0.0_f64;
    let mut right_squared = 0.0_f64;
    let mut difference_squared = 0.0_f64;
    for index in 0..left.dimensions() as usize {
        let left_value = component(left, index);
        let right_value = component(right, index);
        dot += left_value * right_value;
        match vector_type.metric() {
            DistanceMetric::Cosine => {
                left_squared += left_value * left_value;
                right_squared += right_value * right_value;
            }
            DistanceMetric::NegativeDotProduct => {}
            DistanceMetric::SquaredEuclidean => {
                let difference = left_value - right_value;
                difference_squared += difference * difference;
            }
        }
    }
    finish_distance(
        vector_type.metric(),
        dot,
        left_squared,
        right_squared,
        difference_squared,
    )
}

fn finish_distance(
    metric: DistanceMetric,
    dot: f64,
    left_squared: f64,
    right_squared: f64,
    difference_squared: f64,
) -> Result<f64, VectorSearchError> {
    let distance = match metric {
        DistanceMetric::Cosine => {
            if left_squared == 0.0 || right_squared == 0.0 {
                return Err(VectorSearchError::ZeroNorm);
            }
            let similarity = (dot / (left_squared.sqrt() * right_squared.sqrt())).clamp(-1.0, 1.0);
            1.0 - similarity
        }
        DistanceMetric::NegativeDotProduct => -dot,
        DistanceMetric::SquaredEuclidean => difference_squared,
    };
    if distance == 0.0 {
        Ok(0.0)
    } else {
        Ok(distance)
    }
}

/// Selects exact top-K candidates using bounded `O(k)` result memory.
///
/// Results are ordered by ascending distance. Equal distances break ties by
/// `(segment_id, vector_id, generation)`, making selection independent of
/// authored candidate order.
///
/// # Errors
///
/// Returns [`VectorSearchError::ZeroK`] when `k` is zero, or propagates an
/// incompatible candidate type or cosine zero-norm failure.
pub fn exact_top_k(
    query: TypedVector<'_>,
    candidates: &[VectorCandidate<'_>],
    k: usize,
) -> Result<Vec<ScoredVector>, VectorSearchError> {
    let mut selected = ExactTopK::new(query, k)?;
    for candidate in candidates {
        selected.consider(*candidate)?;
    }
    Ok(selected.finish())
}

pub(crate) fn squared_norm(vector: &DenseVector) -> f64 {
    (0..vector.dimensions() as usize)
        .map(|index| {
            let value = component(vector, index);
            value * value
        })
        .sum()
}

fn component(vector: &DenseVector, index: usize) -> f64 {
    match vector.element_type() {
        VectorElementType::F32 => {
            let start = index * 4;
            let bits = u32::from_le_bytes(
                vector.canonical_bytes()[start..start + 4]
                    .try_into()
                    .expect("validated F32 vector width"),
            );
            f64::from(f32::from_bits(bits))
        }
        VectorElementType::F16 => {
            let start = index * 2;
            let bits = u16::from_le_bytes(
                vector.canonical_bytes()[start..start + 2]
                    .try_into()
                    .expect("validated F16 vector width"),
            );
            f16_to_f64(bits)
        }
        VectorElementType::I8 => f64::from(i8::from_le_bytes([vector.canonical_bytes()[index]])),
    }
}

fn f16_to_f64(bits: u16) -> f64 {
    let sign = if bits & 0x8000 == 0 { 1.0 } else { -1.0 };
    let exponent = (bits >> 10) & 0x1f;
    let fraction = bits & 0x03ff;
    if exponent == 0 {
        sign * f64::from(fraction) * 2.0_f64.powi(-24)
    } else {
        sign * (1.0 + f64::from(fraction) / 1_024.0) * 2.0_f64.powi(i32::from(exponent) - 15)
    }
}

fn score_order(left: &ScoredVector, right: &ScoredVector) -> Ordering {
    left.distance
        .total_cmp(&right.distance)
        .then_with(|| left.reference.cmp(&right.reference))
}

#[derive(Clone, Copy, Debug)]
struct HeapEntry(ScoredVector);

impl PartialEq for HeapEntry {
    fn eq(&self, other: &Self) -> bool {
        score_order(&self.0, &other.0) == Ordering::Equal
    }
}

impl Eq for HeapEntry {}

impl PartialOrd for HeapEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for HeapEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        score_order(&self.0, &other.0)
    }
}

/// Exact vector-search validation failure.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum VectorSearchError {
    /// Query or candidate representation, dimensions, or normalization differ.
    TypeOrNormalizationMismatch,
    /// Complete vector types differ, including metric or semantic-space identity.
    IncompatibleVectorSpace,
    /// Cosine distance is undefined for a zero-magnitude vector.
    ZeroNorm,
    /// Top-K requires a nonzero requested result count.
    ZeroK,
}

impl fmt::Display for VectorSearchError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TypeOrNormalizationMismatch => {
                write!(formatter, "vector does not match exact-search type")
            }
            Self::IncompatibleVectorSpace => {
                write!(formatter, "vectors belong to incompatible semantic spaces")
            }
            Self::ZeroNorm => write!(formatter, "cosine distance requires nonzero vectors"),
            Self::ZeroK => write!(formatter, "top-K result count must be nonzero"),
        }
    }
}

impl Error for VectorSearchError {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{NormalizationPolicy, VectorId, VectorSpaceId};

    fn vector_type(
        element_type: VectorElementType,
        dimensions: u32,
        metric: DistanceMetric,
    ) -> VectorType {
        VectorType::new(
            element_type,
            dimensions,
            metric,
            NormalizationPolicy::Unrestricted,
            VectorSpaceId::new([1; 32]).unwrap(),
        )
        .unwrap()
    }

    fn reference(id: u64) -> VectorReference {
        VectorReference::new(1, VectorId::new(id).unwrap(), 1).unwrap()
    }

    fn typed(vector_type: VectorType, vector: &DenseVector) -> TypedVector<'_> {
        TypedVector::new(vector_type, vector).unwrap()
    }

    #[test]
    fn scalar_metrics_match_known_f32_oracles() {
        let left = DenseVector::from_f32(&[1.0, 2.0, 3.0]).unwrap();
        let right = DenseVector::from_f32(&[4.0, 5.0, 6.0]).unwrap();
        let dot_type = vector_type(
            VectorElementType::F32,
            3,
            DistanceMetric::NegativeDotProduct,
        );
        let dot = exact_distance(typed(dot_type, &left), typed(dot_type, &right)).unwrap();
        assert_eq!(dot.to_bits(), (-32.0_f64).to_bits());
        let euclidean_type =
            vector_type(VectorElementType::F32, 3, DistanceMetric::SquaredEuclidean);
        let euclidean =
            exact_distance(typed(euclidean_type, &left), typed(euclidean_type, &right)).unwrap();
        assert_eq!(euclidean.to_bits(), 27.0_f64.to_bits());
        let cosine_type = vector_type(VectorElementType::F32, 3, DistanceMetric::Cosine);
        let cosine = exact_distance(typed(cosine_type, &left), typed(cosine_type, &right)).unwrap();
        let oracle = 1.0 - 32.0 / (14.0_f64.sqrt() * 77.0_f64.sqrt());
        assert!((cosine - oracle).abs() < f64::EPSILON);
    }

    #[test]
    fn f16_and_i8_kernels_widen_components_exactly() {
        let f16_left = DenseVector::from_f16_bits(&[0x3c00, 0xc000]).unwrap();
        let f16_right = DenseVector::from_f16_bits(&[0x4200, 0x4400]).unwrap();
        let f16_type = vector_type(
            VectorElementType::F16,
            2,
            DistanceMetric::NegativeDotProduct,
        );
        let f16_distance =
            exact_distance(typed(f16_type, &f16_left), typed(f16_type, &f16_right)).unwrap();
        assert_eq!(f16_distance.to_bits(), 5.0_f64.to_bits());
        let i8_left = DenseVector::from_i8(&[i8::MIN, 127]).unwrap();
        let i8_right = DenseVector::from_i8(&[127, i8::MIN]).unwrap();
        let i8_type = vector_type(VectorElementType::I8, 2, DistanceMetric::SquaredEuclidean);
        let i8_distance =
            exact_distance(typed(i8_type, &i8_left), typed(i8_type, &i8_right)).unwrap();
        assert_eq!(i8_distance.to_bits(), 130_050.0_f64.to_bits());
    }

    #[test]
    fn top_k_is_bounded_sorted_and_identity_deterministic() {
        let vector_type = vector_type(VectorElementType::F32, 2, DistanceMetric::SquaredEuclidean);
        let query = DenseVector::from_f32(&[0.0, 0.0]).unwrap();
        let first = DenseVector::from_f32(&[1.0, 0.0]).unwrap();
        let second = DenseVector::from_f32(&[-1.0, 0.0]).unwrap();
        let distant = DenseVector::from_f32(&[4.0, 0.0]).unwrap();
        let candidates = [
            VectorCandidate::new(reference(3), typed(vector_type, &distant)),
            VectorCandidate::new(reference(2), typed(vector_type, &second)),
            VectorCandidate::new(reference(1), typed(vector_type, &first)),
        ];
        assert_eq!(
            exact_top_k(typed(vector_type, &query), &candidates, 2).unwrap(),
            vec![
                ScoredVector {
                    reference: reference(1),
                    distance: 1.0,
                },
                ScoredVector {
                    reference: reference(2),
                    distance: 1.0,
                },
            ]
        );
    }

    #[test]
    fn normalization_mismatch_zero_norm_and_zero_k_fail_closed() {
        let unit_type = VectorType::new(
            VectorElementType::F32,
            2,
            DistanceMetric::Cosine,
            NormalizationPolicy::RequiredUnit,
            VectorSpaceId::new([2; 32]).unwrap(),
        )
        .unwrap();
        let non_unit = DenseVector::from_f32(&[1.0, 1.0]).unwrap();
        assert_eq!(
            non_unit.validate_for(unit_type),
            Err(crate::VectorError::NormalizationMismatch)
        );
        let zero = DenseVector::from_f32(&[0.0, 0.0]).unwrap();
        let one = DenseVector::from_f32(&[1.0, 0.0]).unwrap();
        let cosine_type = vector_type(VectorElementType::F32, 2, DistanceMetric::Cosine);
        assert_eq!(
            exact_distance(typed(cosine_type, &zero), typed(cosine_type, &one)),
            Err(VectorSearchError::ZeroNorm)
        );
        assert_eq!(
            exact_top_k(typed(unit_type, &one), &[], 0),
            Err(VectorSearchError::ZeroK)
        );
    }

    #[test]
    fn exact_search_rejects_different_semantic_spaces() {
        let value = DenseVector::from_f32(&[1.0, 0.0]).unwrap();
        let first = vector_type(VectorElementType::F32, 2, DistanceMetric::Cosine);
        let second = VectorType::new(
            VectorElementType::F32,
            2,
            DistanceMetric::Cosine,
            NormalizationPolicy::Unrestricted,
            VectorSpaceId::new([9; 32]).unwrap(),
        )
        .unwrap();
        assert_eq!(
            exact_distance(typed(first, &value), typed(second, &value)),
            Err(VectorSearchError::IncompatibleVectorSpace)
        );
    }

    #[test]
    fn dispatched_f32_kernels_match_scalar_oracle_bit_for_bit() {
        let left_values: Vec<_> = (0_u16..65)
            .map(|index| (f32::from(index) - 31.0) * 0.125)
            .collect();
        let right_values: Vec<_> = (0_u16..65)
            .map(|index| (17.0 - f32::from(index)) * 0.25)
            .collect();
        let left = DenseVector::from_f32(&left_values).unwrap();
        let right = DenseVector::from_f32(&right_values).unwrap();
        for metric in [
            DistanceMetric::Cosine,
            DistanceMetric::NegativeDotProduct,
            DistanceMetric::SquaredEuclidean,
        ] {
            let vector_type = vector_type(VectorElementType::F32, 65, metric);
            let dispatched =
                exact_distance(typed(vector_type, &left), typed(vector_type, &right)).unwrap();
            let scalar = scalar_distance(vector_type, &left, &right).unwrap();
            assert_eq!(dispatched.to_bits(), scalar.to_bits());
        }
        #[cfg(all(
            target_endian = "little",
            any(target_arch = "aarch64", target_arch = "x86_64")
        ))]
        assert_ne!(
            selected_exact_kernel(vector_type(
                VectorElementType::F32,
                65,
                DistanceMetric::Cosine,
            )),
            ExactKernel::Scalar
        );
    }
}
