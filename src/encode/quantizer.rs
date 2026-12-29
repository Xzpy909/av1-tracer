//! Turns coefficients into small whole numbers, called levels. This is where detail is lost.

use crate::block::TxSize;
use crate::header::Quantization;
use crate::simd::{dispatch, Floats, Ints, Simd};
use crate::tables::quantizer::{AC, DC};

/// The step sizes for one plane.
pub(super) struct Quantizer {
    /// For the first coefficient, and for all others.
    pub steps: [u32; 2],
    pub bit_depth: u8,
}

/// The squares of coefficients are so many times as large as the squares of samples.
pub(super) const SCALE: f32 = 64.0;

impl Quantizer {
    pub fn new(quantization: &Quantization, plane: usize, bit_depth: u8) -> Self {
        let find = |table: &[[u16; 256]; 3], delta: i8| {
            let index = i32::from(quantization.base_index) + i32::from(delta);
            u32::from(table[usize::from(bit_depth - 8) / 2][index.clamp(0, 255) as usize])
        };
        let steps =
            [find(&DC, quantization.dc_delta[plane]), find(&AC, quantization.ac_delta[plane])];
        Quantizer { steps, bit_depth }
    }

    /// The step size of most coefficients, in units of samples.
    pub fn step(&self) -> f32 {
        self.steps[1] as f32 / SCALE.sqrt()
    }

    /// Estimates how many bits a transform with these coefficients costs, where lost detail also
    /// counts as bits. The result is in units of `1 / 2^DIGITS` bits.
    pub fn estimate(&self, coefficients: &[f32]) -> i32 {
        add_up_logarithms(coefficients, self.estimate_factor())
    }

    /// The factor for `logarithms`. The estimate is the sum of `log2(1 + 13 * (coefficient /
    /// step)^2)`, which is close to the cost both for coefficients that become zero and for others.
    pub fn estimate_factor(&self) -> f32 {
        13f32.sqrt() / self.steps[1] as f32
    }

    /// Finds out what the decoder gets for the levels of a transform.
    pub fn inverse(&self, size: TxSize) -> InverseQuantizer {
        let shift = match size.width_log2() + size.height_log2() {
            0..=8 => 0,
            9 | 10 => 1,
            _ => 2,
        };
        InverseQuantizer { steps: self.steps, shift, limit: 1 << (7 + self.bit_depth) }
    }
}

/// Turns the levels of a transform into coefficients again.
pub(super) struct InverseQuantizer {
    steps: [u32; 2],
    shift: u32,
    limit: i32,
}

impl InverseQuantizer {
    /// Turns levels, which are in the places of their coefficients, into these. There have to be a
    /// multiple of 8. `steps` has the step for each place, if they come from a matrix.
    pub fn run(&self, levels: &mut [i32], steps: Option<&[u32]>) {
        restore_coefficients(levels, self, steps);
    }

    #[inline(always)]
    fn coefficient(&self, level: i32, step: u32) -> i32 {
        let value = (level.unsigned_abs().wrapping_mul(step) & 0xFF_FFFF) >> self.shift;
        // Changes the sign without a branch, because it is hard to guess.
        let sign = level >> 31;
        ((value as i32 ^ sign) - sign).clamp(-self.limit, self.limit - 1)
    }
}

dispatch! {
    fn restore_coefficients(
        levels: &mut [i32],
        quantizer: &InverseQuantizer,
        steps: Option<&[u32]>,
    ) = restore_with_vectors;
}

/// The compiler turns the inner loops into vector instructions.
#[inline(always)]
fn restore_with_vectors<S: Simd>(
    _: S,
    levels: &mut [i32],
    quantizer: &InverseQuantizer,
    steps: Option<&[u32]>,
) {
    let (parts, _) = levels.as_chunks_mut::<8>();
    if let Some(steps) = steps {
        for (levels, steps) in parts.iter_mut().zip(steps.as_chunks::<8>().0) {
            for (level, &step) in levels.iter_mut().zip(steps) {
                *level = quantizer.coefficient(*level, step);
            }
        }
        return;
    }
    let first = quantizer.coefficient(parts[0][0], quantizer.steps[0]);
    for level in parts.iter_mut().flatten() {
        *level = quantizer.coefficient(*level, quantizer.steps[1]);
    }
    parts[0][0] = first;
}

/// How many digits of logarithms count.
pub(super) const DIGITS: u32 = 13;

dispatch! {
    /// The sum of `log2(1 + (factor * value)^2)` for at least 16 values, in units of
    /// `1 / 2^DIGITS`.
    pub(super) fn add_up_logarithms(values: &[f32], factor: f32) -> i32 = add_up_logarithms_with;
}

#[inline(always)]
fn add_up_logarithms_with<S: Simd>(simd: S, values: &[f32], factor: f32) -> i32 {
    let mut sum = simd.ints(0);
    for values in values.chunks_exact(S::LANES) {
        sum = sum + logarithms(simd, simd.load_floats(values) * factor);
    }
    sum.sum()
}

/// Gives `log2(1 + value^2)` for each value, in units of `1 / 2^DIGITS`.
#[inline(always)]
pub(super) fn logarithms<S: Simd>(simd: S, values: S::Floats) -> S::Ints {
    // The bits of a number are close to its logarithm, in units of 1 / 2^23. Those of the number
    // 1.0 are not zero.
    let bits = (simd.floats(1.0) + values * values).to_bits().offset(-0x3F80_0000);
    bits.shift_right(23 - DIGITS)
}
