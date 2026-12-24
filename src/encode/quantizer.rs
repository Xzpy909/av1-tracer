//! Turns coefficients into small whole numbers, called levels. This is where detail is lost.

use crate::block::TxSize;
use crate::header::Quantization;
use crate::tables::quantizer::{AC, DC};

/// The step sizes for one plane.
pub(super) struct Quantizer {
    /// For the first coefficient, and for all others.
    steps: [u32; 2],
    bit_depth: u8,
}

/// Coefficients are rounded up from this distance to the next higher level. Being close to zero is
/// cheap, so others than the first are rounded down more often.
const ROUNDING: [f32; 2] = [0.5, 0.375];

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

    /// Finds the levels for the results of the forward transform.
    pub fn quantize(&self, coefficients: &[f32], levels: &mut [i32]) {
        let [first, others] = [0, 1].map(|i| {
            let factor = 1.0 / self.steps[i] as f32;
            move |coefficient: f32| {
                let level = (coefficient.abs() * factor + ROUNDING[i]) as i32;
                if coefficient < 0.0 {
                    -level
                } else {
                    level
                }
            }
        });
        for (level, &coefficient) in levels.iter_mut().zip(coefficients) {
            *level = others(coefficient);
        }
        levels[0] = first(coefficients[0]);
    }

    /// The coefficient that the decoder gets for a level.
    pub fn dequantize(&self, level: i32, is_first: bool, size: TxSize) -> i32 {
        let shift = match size.width_log2() + size.height_log2() {
            0..=8 => 0,
            9 | 10 => 1,
            _ => 2,
        };
        let step = self.steps[usize::from(!is_first)];
        let value = ((level.unsigned_abs().wrapping_mul(step) & 0xFF_FFFF) >> shift) as i32;
        let limit = 1 << (7 + self.bit_depth);
        (value * level.signum()).clamp(-limit, limit - 1)
    }
}
