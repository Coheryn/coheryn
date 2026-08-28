//! Non-gating scalar-versus-dispatched exact dot-product microbenchmark.

use coheryn_vector_simd::dot_f32;
use std::hint::black_box;
use std::time::Instant;

fn scalar(left: &[f32], right: &[f32]) -> f64 {
    left.iter().zip(right).fold(0.0, |sum, (left, right)| {
        sum + f64::from(*left) * f64::from(*right)
    })
}

fn main() {
    for dimensions in [32_usize, 64, 128, 768, 4_096] {
        let left: Vec<_> = (0..dimensions)
            .map(|index| f32::from(u16::try_from(index % 251).unwrap()) * 0.125 - 12.0)
            .collect();
        let right: Vec<_> = (0..dimensions)
            .map(|index| 7.0 - f32::from(u16::try_from(index % 239).unwrap()) * 0.25)
            .collect();
        let left_bytes: Vec<_> = left.iter().flat_map(|value| value.to_le_bytes()).collect();
        let right_bytes: Vec<_> = right.iter().flat_map(|value| value.to_le_bytes()).collect();
        let iterations = 40_000_000 / dimensions;
        let started = Instant::now();
        for _ in 0..iterations {
            black_box(scalar(black_box(&left), black_box(&right)));
        }
        let scalar_elapsed = started.elapsed();
        let started = Instant::now();
        for _ in 0..iterations {
            black_box(dot_f32(black_box(&left_bytes), black_box(&right_bytes)).unwrap());
        }
        let dispatched_elapsed = started.elapsed();
        println!(
            "{dimensions}: scalar={scalar_elapsed:?} dispatched={dispatched_elapsed:?} ratio={:.3}",
            dispatched_elapsed.as_secs_f64() / scalar_elapsed.as_secs_f64()
        );
    }
}
