//! Audited architecture-specific F32 kernels for exact vector search.
//!
//! Unsafe code is isolated in this leaf crate. Public functions validate equal
//! canonical byte widths before dispatch. SIMD products are extracted and
//! accumulated in component order, preserving the scalar F64 oracle exactly.

#![deny(unsafe_op_in_unsafe_fn)]

/// Minimum component count at which SIMD dispatch amortizes setup overhead.
pub const MIN_SIMD_COMPONENTS: usize = 32;

/// Architecture implementation selected for a compatible F32 input.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum F32Kernel {
    /// No supported architecture kernel is selected.
    Scalar,
    /// `ARMv8` Advanced SIMD (NEON).
    Neon,
    /// x86-64 SSE2.
    Sse2,
}

/// Selects the architecture kernel for one component count.
pub const fn selected_f32_kernel(components: usize) -> F32Kernel {
    if components < MIN_SIMD_COMPONENTS {
        return F32Kernel::Scalar;
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        F32Kernel::Neon
    }
    #[cfg(all(target_arch = "x86_64", target_endian = "little"))]
    {
        F32Kernel::Sse2
    }
    #[cfg(not(any(
        all(target_arch = "aarch64", target_endian = "little"),
        all(target_arch = "x86_64", target_endian = "little")
    )))]
    {
        F32Kernel::Scalar
    }
}

/// Computes dot product using the selected exact F32 SIMD kernel.
///
/// Returns `None` for malformed byte widths or when scalar fallback is selected.
pub fn dot_f32(left: &[u8], right: &[u8]) -> Option<f64> {
    validate(left, right)?;
    match selected_f32_kernel(left.len() / 4) {
        F32Kernel::Scalar => None,
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        F32Kernel::Neon => Some(unsafe { aarch64::dot(left, right) }),
        #[cfg(all(target_arch = "x86_64", target_endian = "little"))]
        F32Kernel::Sse2 => Some(unsafe { x86_64::dot(left, right) }),
        #[allow(unreachable_patterns)]
        _ => None,
    }
}

/// Computes `(dot, left squared norm, right squared norm)` in scalar order.
///
/// Returns `None` for malformed byte widths or when scalar fallback is selected.
pub fn cosine_terms_f32(left: &[u8], right: &[u8]) -> Option<(f64, f64, f64)> {
    validate(left, right)?;
    match selected_f32_kernel(left.len() / 4) {
        F32Kernel::Scalar => None,
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        F32Kernel::Neon => Some(unsafe { aarch64::cosine_terms(left, right) }),
        #[cfg(all(target_arch = "x86_64", target_endian = "little"))]
        F32Kernel::Sse2 => Some(unsafe { x86_64::cosine_terms(left, right) }),
        #[allow(unreachable_patterns)]
        _ => None,
    }
}

/// Computes squared Euclidean distance in scalar component order.
///
/// Returns `None` for malformed byte widths or when scalar fallback is selected.
pub fn squared_euclidean_f32(left: &[u8], right: &[u8]) -> Option<f64> {
    validate(left, right)?;
    match selected_f32_kernel(left.len() / 4) {
        F32Kernel::Scalar => None,
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        F32Kernel::Neon => Some(unsafe { aarch64::squared_euclidean(left, right) }),
        #[cfg(all(target_arch = "x86_64", target_endian = "little"))]
        F32Kernel::Sse2 => Some(unsafe { x86_64::squared_euclidean(left, right) }),
        #[allow(unreachable_patterns)]
        _ => None,
    }
}

fn validate(left: &[u8], right: &[u8]) -> Option<()> {
    (left.len() == right.len() && left.len() % 4 == 0).then_some(())
}

fn tail_f32(bytes: &[u8], index: usize) -> f64 {
    let start = index * 4;
    f64::from(f32::from_le_bytes(
        bytes[start..start + 4]
            .try_into()
            .expect("validated F32 byte width"),
    ))
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
mod aarch64 {
    use super::tail_f32;
    use std::arch::aarch64::{
        float32x4_t, vcvt_f64_f32, vcvt_high_f64_f32, vget_low_f32, vgetq_lane_f64, vld1q_u8,
        vmulq_f64, vreinterpretq_f32_u8, vsubq_f64,
    };

    unsafe fn load(bytes: &[u8], index: usize) -> float32x4_t {
        // SAFETY: callers keep `index..index + 4` within a validated byte slice;
        // `vld1q_u8` permits unaligned byte addresses.
        unsafe { vreinterpretq_f32_u8(vld1q_u8(bytes.as_ptr().add(index * 4))) }
    }

    unsafe fn widened(value: float32x4_t) -> [std::arch::aarch64::float64x2_t; 2] {
        unsafe { [vcvt_f64_f32(vget_low_f32(value)), vcvt_high_f64_f32(value)] }
    }

    unsafe fn lanes(value: std::arch::aarch64::float64x2_t) -> [f64; 2] {
        unsafe { [vgetq_lane_f64::<0>(value), vgetq_lane_f64::<1>(value)] }
    }

    pub(super) unsafe fn dot(left: &[u8], right: &[u8]) -> f64 {
        let components = left.len() / 4;
        let simd_end = components / 4 * 4;
        let mut sum = 0.0;
        for index in (0..simd_end).step_by(4) {
            // SAFETY: the loop admits four complete components in each slice.
            let left = unsafe { widened(load(left, index)) };
            // SAFETY: the loop admits four complete components in each slice.
            let right = unsafe { widened(load(right, index)) };
            for half in 0..2 {
                for value in unsafe { lanes(vmulq_f64(left[half], right[half])) } {
                    sum += value;
                }
            }
        }
        for index in simd_end..components {
            sum += tail_f32(left, index) * tail_f32(right, index);
        }
        sum
    }

    pub(super) unsafe fn cosine_terms(left: &[u8], right: &[u8]) -> (f64, f64, f64) {
        let components = left.len() / 4;
        let simd_end = components / 4 * 4;
        let (mut dot, mut left_squared, mut right_squared) = (0.0, 0.0, 0.0);
        for index in (0..simd_end).step_by(4) {
            // SAFETY: the loop admits four complete components in each slice.
            let left = unsafe { widened(load(left, index)) };
            // SAFETY: the loop admits four complete components in each slice.
            let right = unsafe { widened(load(right, index)) };
            for half in 0..2 {
                let products = unsafe { lanes(vmulq_f64(left[half], right[half])) };
                let left_products = unsafe { lanes(vmulq_f64(left[half], left[half])) };
                let right_products = unsafe { lanes(vmulq_f64(right[half], right[half])) };
                for lane in 0..2 {
                    dot += products[lane];
                    left_squared += left_products[lane];
                    right_squared += right_products[lane];
                }
            }
        }
        for index in simd_end..components {
            let left = tail_f32(left, index);
            let right = tail_f32(right, index);
            dot += left * right;
            left_squared += left * left;
            right_squared += right * right;
        }
        (dot, left_squared, right_squared)
    }

    pub(super) unsafe fn squared_euclidean(left: &[u8], right: &[u8]) -> f64 {
        let components = left.len() / 4;
        let simd_end = components / 4 * 4;
        let mut sum = 0.0;
        for index in (0..simd_end).step_by(4) {
            // SAFETY: the loop admits four complete components in each slice.
            let left = unsafe { widened(load(left, index)) };
            // SAFETY: the loop admits four complete components in each slice.
            let right = unsafe { widened(load(right, index)) };
            for half in 0..2 {
                let difference = unsafe { vsubq_f64(left[half], right[half]) };
                for value in unsafe { lanes(vmulq_f64(difference, difference)) } {
                    sum += value;
                }
            }
        }
        for index in simd_end..components {
            let difference = tail_f32(left, index) - tail_f32(right, index);
            sum += difference * difference;
        }
        sum
    }
}

#[cfg(all(target_arch = "x86_64", target_endian = "little"))]
mod x86_64 {
    use super::tail_f32;
    use std::arch::x86_64::{
        __m128, __m128d, _mm_cvtps_pd, _mm_loadu_ps, _mm_movehl_ps, _mm_mul_pd, _mm_storeu_pd,
        _mm_sub_pd,
    };

    unsafe fn load(bytes: &[u8], index: usize) -> __m128 {
        // SAFETY: callers keep four complete components within the slice and
        // `_mm_loadu_ps` explicitly permits unaligned addresses.
        unsafe { _mm_loadu_ps(bytes.as_ptr().add(index * 4).cast()) }
    }

    unsafe fn widened(value: __m128) -> [__m128d; 2] {
        unsafe {
            [
                _mm_cvtps_pd(value),
                _mm_cvtps_pd(_mm_movehl_ps(value, value)),
            ]
        }
    }

    unsafe fn lanes(value: __m128d) -> [f64; 2] {
        let mut output = [0.0; 2];
        // SAFETY: `output` has storage for two unaligned F64 lanes.
        unsafe { _mm_storeu_pd(output.as_mut_ptr(), value) };
        output
    }

    pub(super) unsafe fn dot(left: &[u8], right: &[u8]) -> f64 {
        let components = left.len() / 4;
        let simd_end = components / 4 * 4;
        let mut sum = 0.0;
        for index in (0..simd_end).step_by(4) {
            let left = unsafe { widened(load(left, index)) };
            let right = unsafe { widened(load(right, index)) };
            for half in 0..2 {
                for value in unsafe { lanes(_mm_mul_pd(left[half], right[half])) } {
                    sum += value;
                }
            }
        }
        for index in simd_end..components {
            sum += tail_f32(left, index) * tail_f32(right, index);
        }
        sum
    }

    pub(super) unsafe fn cosine_terms(left: &[u8], right: &[u8]) -> (f64, f64, f64) {
        let components = left.len() / 4;
        let simd_end = components / 4 * 4;
        let (mut dot, mut left_squared, mut right_squared) = (0.0, 0.0, 0.0);
        for index in (0..simd_end).step_by(4) {
            let left = unsafe { widened(load(left, index)) };
            let right = unsafe { widened(load(right, index)) };
            for half in 0..2 {
                let products = unsafe { lanes(_mm_mul_pd(left[half], right[half])) };
                let left_products = unsafe { lanes(_mm_mul_pd(left[half], left[half])) };
                let right_products = unsafe { lanes(_mm_mul_pd(right[half], right[half])) };
                for lane in 0..2 {
                    dot += products[lane];
                    left_squared += left_products[lane];
                    right_squared += right_products[lane];
                }
            }
        }
        for index in simd_end..components {
            let left = tail_f32(left, index);
            let right = tail_f32(right, index);
            dot += left * right;
            left_squared += left * left;
            right_squared += right * right;
        }
        (dot, left_squared, right_squared)
    }

    pub(super) unsafe fn squared_euclidean(left: &[u8], right: &[u8]) -> f64 {
        let components = left.len() / 4;
        let simd_end = components / 4 * 4;
        let mut sum = 0.0;
        for index in (0..simd_end).step_by(4) {
            let left = unsafe { widened(load(left, index)) };
            let right = unsafe { widened(load(right, index)) };
            for half in 0..2 {
                let difference = unsafe { _mm_sub_pd(left[half], right[half]) };
                for value in unsafe { lanes(_mm_mul_pd(difference, difference)) } {
                    sum += value;
                }
            }
        }
        for index in simd_end..components {
            let difference = tail_f32(left, index) - tail_f32(right, index);
            sum += difference * difference;
        }
        sum
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bytes(values: &[f32]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect()
    }

    #[test]
    fn selected_kernel_matches_scalar_order_oracle() {
        let left: Vec<_> = (0_u16..65)
            .map(|index| (f32::from(index) - 31.0) * 0.125)
            .collect();
        let right: Vec<_> = (0_u16..65)
            .map(|index| (17.0 - f32::from(index)) * 0.25)
            .collect();
        let left_bytes = bytes(&left);
        let right_bytes = bytes(&right);
        let dot = left.iter().zip(&right).fold(0.0_f64, |sum, (left, right)| {
            sum + f64::from(*left) * f64::from(*right)
        });
        let left_squared = left.iter().fold(0.0_f64, |sum, value| {
            sum + f64::from(*value) * f64::from(*value)
        });
        let right_squared = right.iter().fold(0.0_f64, |sum, value| {
            sum + f64::from(*value) * f64::from(*value)
        });
        let squared_euclidean = left.iter().zip(&right).fold(0.0_f64, |sum, (left, right)| {
            let difference = f64::from(*left) - f64::from(*right);
            sum + difference * difference
        });
        if selected_f32_kernel(left.len()) != F32Kernel::Scalar {
            assert_eq!(
                dot_f32(&left_bytes, &right_bytes).unwrap().to_bits(),
                dot.to_bits()
            );
            let terms = cosine_terms_f32(&left_bytes, &right_bytes).unwrap();
            assert_eq!(terms.0.to_bits(), dot.to_bits());
            assert_eq!(terms.1.to_bits(), left_squared.to_bits());
            assert_eq!(terms.2.to_bits(), right_squared.to_bits());
            assert_eq!(
                squared_euclidean_f32(&left_bytes, &right_bytes)
                    .unwrap()
                    .to_bits(),
                squared_euclidean.to_bits()
            );
        }
    }

    #[test]
    fn malformed_or_short_inputs_select_scalar_fallback() {
        assert_eq!(
            selected_f32_kernel(MIN_SIMD_COMPONENTS - 1),
            F32Kernel::Scalar
        );
        assert!(dot_f32(&[0; 3], &[0; 3]).is_none());
        assert!(dot_f32(&[0; 128], &[0; 124]).is_none());
    }
}
