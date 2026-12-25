//! Turns coefficients into small whole numbers, called levels. This is where detail is lost.

use super::coefficients::Order;
use super::costs::TransformCosts;
use super::quality::BIT_PRICE;
use crate::block::TxSize;
use crate::header::Quantization;
use crate::simd::{dispatch, Floats, Ints, Simd};
use crate::tables::quantizer::{AC, DC};
use crate::tile::coefficients::{Class, Levels};

/// The step sizes for one plane.
pub(super) struct Quantizer {
    /// For the first coefficient, and for all others.
    steps: [u32; 2],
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
    /// counts as bits.
    pub fn estimate(&self, coefficients: &[f32]) -> f32 {
        // This is the sum of `log2(1 + 13 * (coefficient / step)^2)`, which is close to the cost
        // both for coefficients that become zero and for others.
        let sum = add_up_logarithms(coefficients, 13f32.sqrt() / self.steps[1] as f32);
        sum as f32 * (1.0 / (1 << DIGITS) as f32)
    }

    /// The coefficient that the decoder gets for a level. `factor` comes from a matrix and is in
    /// units of 1/32.
    pub fn dequantize(&self, level: i32, is_first: bool, size: TxSize, factor: u32) -> i32 {
        let shift = match size.width_log2() + size.height_log2() {
            0..=8 => 0,
            9 | 10 => 1,
            _ => 2,
        };
        let step = (self.steps[usize::from(!is_first)] * factor + 16) >> 5;
        let value = ((level.unsigned_abs().wrapping_mul(step) & 0xFF_FFFF) >> shift) as i32;
        let limit = 1 << (7 + self.bit_depth);
        (value * level.signum()).clamp(-limit, limit - 1)
    }
}

/// How many digits of logarithms count.
const DIGITS: u32 = 13;

dispatch! {
    /// The sum of `log2(1 + (factor * value)^2)` for at least 16 values, in units of
    /// `1 / 2^DIGITS`.
    fn add_up_logarithms(values: &[f32], factor: f32) -> i32 = add_up_logarithms_with;
}

#[inline(always)]
fn add_up_logarithms_with<S: Simd>(simd: S, values: &[f32], factor: f32) -> i32 {
    let ones = simd.floats(1.0);
    let mut sum = simd.ints(0);
    for values in values.chunks_exact(S::LANES) {
        let values = simd.load_floats(values) * factor;
        // The bits of a number are close to its logarithm, in units of 1 / 2^23. Those of the
        // number 1.0 are not zero.
        let bits = (ones + values * values).to_bits().offset(-0x3F80_0000);
        sum = sum + bits.shift_right(23 - DIGITS);
    }
    sum.sum()
}

/// Chooses levels, and has room for them.
pub(super) struct LevelChooser {
    /// The levels around each place. All are zero between two transforms.
    levels: Levels,
    /// The nearest levels without their signs, in the order of the coefficients.
    nearest: Box<[u32; 32 * 32]>,
    /// The result, in the order of the scan.
    chosen: Box<[i32; 32 * 32]>,
}

impl Default for LevelChooser {
    fn default() -> Self {
        LevelChooser {
            levels: Levels::default(),
            nearest: Box::new([0; 32 * 32]),
            chosen: Box::new([0; 32 * 32]),
        }
    }
}

/// What `LevelChooser::choose` has found.
#[derive(Clone, Copy)]
pub(super) struct Choice {
    /// How many levels there are, up to the last one that is not zero.
    pub count: usize,
    /// What they cost.
    pub bits: f32,
    /// By how much they make the cost of the error smaller.
    pub gain: f32,
}

impl LevelChooser {
    /// The levels that were chosen last.
    pub fn levels(&self, choice: Choice) -> &[i32] {
        &self.chosen[..choice.count]
    }

    /// Finds levels that make the sum of the squared error and the cost of their bits small.
    /// `weight` says how much the error counts. Returns nothing if all coefficients are close to
    /// zero.
    pub fn choose(
        &mut self,
        coefficients: &[f32],
        order: Order,
        quantizer: &Quantizer,
        weight: f32,
        costs: &TransformCosts,
        sign_context: usize,
    ) -> Option<Choice> {
        if self.round(coefficients, quantizer) == 0 {
            return None;
        }
        let mut run = |order| self.run(coefficients, order, quantizer, weight, costs, sign_context);
        match order.class {
            Class::Both => run(order.with_class(Class::Both)),
            Class::Rows => run(order.with_class(Class::Rows)),
            Class::Columns => run(order.with_class(Class::Columns)),
        }
    }

    /// Finds the nearest level for each coefficient. Returns zero if all of them are zero.
    fn round(&mut self, coefficients: &[f32], quantizer: &Quantizer) -> u32 {
        // Numbers of this size have no digits behind the point, so adding it rounds a number. The
        // result is then in the lowest bits. This is much faster than a conversion.
        const LARGE: f32 = (3 << 22) as f32;
        let round = |value: f32| (value + LARGE).to_bits() - LARGE.to_bits();
        let [first, others] = quantizer.steps.map(|step| 1.0 / step as f32);
        let mut any = 0;
        for (level, coefficient) in self.nearest.iter_mut().zip(coefficients) {
            *level = round(coefficient.abs() * others);
            any |= *level;
        }
        any -= any.min(self.nearest[0]);
        self.nearest[0] = round(coefficients[0].abs() * first);
        any | self.nearest[0]
    }

    #[inline(always)]
    fn run(
        &mut self,
        coefficients: &[f32],
        order: Order,
        quantizer: &Quantizer,
        weight: f32,
        costs: &TransformCosts,
        sign_context: usize,
    ) -> Option<Choice> {
        let steps = quantizer.steps.map(|step| step as f32);
        let weight = weight / SCALE;
        let last = (0..coefficients.len()).rev();
        let last = last.into_iter().find(|&i| self.nearest[order.index_of(i) % 1024] > 0)?;

        // Goes from the last coefficient to the first, like the decoder. `total` is what the
        // levels so far cost, minus what they gain. Whatever comes behind a level can also be left
        // out, which then makes it the last one.
        let mut total = f32::INFINITY;
        let mut gain = 0.0;
        let mut count = 0;
        for i in (0..=last).rev() {
            let place = order.place(i);
            let index = order.index(place) % 1024;
            let nearest = self.nearest[index];
            let (context, range_context) = order.contexts(i, place, &self.levels);
            let without = total + costs.base[context][0];
            self.chosen[i % 1024] = 0;
            if nearest == 0 {
                total = without;
                continue;
            }
            let coefficient = coefficients[index];
            let size = coefficient.abs();
            let step = steps[usize::from(i > 0)];
            let sign = match i {
                0 => costs.signs[sign_context][usize::from(coefficient < 0.0)],
                _ => BIT_PRICE,
            };
            let (last_context, last_range_context) = order.last_contexts(i, place);
            let count_cost = costs.count(i + 1);
            let mut best = (without, 0, gain, false);
            // The level below is only of interest if the nearest one is too high.
            let lowest = nearest - u32::from(nearest > 1 && nearest as f32 * step > size);
            for level in lowest..=nearest {
                let value = level as f32 * step;
                let level_gain = value * (2.0 * size - value) * weight;
                let (part, has_range) = (level.min(3) as usize, level >= 3);
                let range = |context: usize| match has_range {
                    true => costs.range(context, level),
                    false => 0.0,
                };
                let cost = sign - level_gain;
                let after = total + costs.base[context][part] + range(range_context) + cost;
                if after < best.0 {
                    best = (after, level, gain + level_gain, false);
                }
                let base = costs.base_last[last_context][part - 1];
                let alone = count_cost + base + range(last_range_context) + cost;
                if alone < best.0 {
                    best = (alone, level, level_gain, true);
                }
            }
            let (level, is_last);
            (total, level, gain, is_last) = best;
            if is_last {
                self.clear(order, i + 1..count);
                count = i + 1;
            }
            if level > 0 {
                self.chosen[i % 1024] =
                    if coefficient < 0.0 { -(level as i32) } else { level as i32 };
                self.levels.set(order.level_index(place), level.min(15) as usize);
            }
        }
        self.clear(order, 0..count);
        Some(Choice { count, bits: total + gain, gain })
    }

    /// Sets the levels in a part of the scan to zero.
    #[inline(always)]
    fn clear(&mut self, order: Order, range: std::ops::Range<usize>) {
        for i in range {
            if self.chosen[i] != 0 {
                self.levels.set(order.level_index(order.place(i)), 0);
            }
        }
    }
}
