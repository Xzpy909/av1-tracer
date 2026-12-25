//! How many bits symbols would take, to compare several ways to encode something.

use super::symbol::SymbolSink;
use crate::block::TxSize;
use crate::cdf::{Cdfs, CoeffCdfs};
use crate::symbol::adapt;

/// Bits are counted in units of this.
const PARTS: u32 = 1 << 10;

/// The size of a symbol whose probability is `i` / 512. The encoder never makes a symbol less
/// likely than about 1 / 8192.
static SIZES: [u16; 513] = {
    let mut sizes = [0; 513];
    let mut i = 0;
    while i < 512 {
        sizes[i] = size_of_symbol(64 * i as u32 + 4);
        i += 1;
    }
    sizes
};

/// The base 2 logarithm of 32768 / `probability`.
const fn size_of_symbol(probability: u32) -> u16 {
    let log2 = probability.ilog2();
    let mut size = (15 - log2) * PARTS;
    // The rest is a number from 1 to 2. Each time it is squared, its logarithm gets another digit.
    let mut rest = (probability as u64) << (31 - log2);
    let mut digit = PARTS / 2;
    while digit > 0 {
        rest = (rest * rest) >> 31;
        if rest >> 32 > 0 {
            rest >>= 1;
            size -= digit;
        }
        digit /= 2;
    }
    size as u16
}

/// The size of a symbol with a certain value, in units of 1 / `PARTS` bits.
#[inline(always)]
fn size(value: usize, cdf: &[u16]) -> u32 {
    let start = if value > 0 { cdf[value - 1] >> 6 } else { 512 };
    u32::from(SIZES[usize::from(start - (cdf[value] >> 6)) % 513])
}

/// Counts how many bits symbols take. The probabilities do not adapt to them.
#[derive(Default)]
pub(super) struct BitCounter {
    total: u32,
}

impl BitCounter {
    pub fn bits(&self) -> f32 {
        self.total as f32 * (1.0 / PARTS as f32)
    }
}

impl SymbolSink for BitCounter {
    #[inline(always)]
    fn symbol(&mut self, value: usize, cdf: &mut [u16]) {
        self.total += size(value, cdf);
    }

    #[inline]
    fn flag_with(&mut self, value: bool, part: u32) {
        let part = part.min(32768 - 64) as usize / 64;
        self.total += u32::from(SIZES[if value { part } else { 512 - part }]);
    }
}

/// Only lets the probabilities adapt to symbols, as if they were written.
pub(super) struct Rehearsal;

impl SymbolSink for Rehearsal {
    #[inline(always)]
    fn symbol(&mut self, value: usize, cdf: &mut [u16]) {
        adapt(cdf, cdf.len() - 1, value);
    }

    #[inline(always)]
    fn flag_with(&mut self, _: bool, _: u32) {}
}

/// What each part of the coefficients costs. The sizes are multiplied by the price of a bit, so
/// that they can be added to squared errors.
pub(super) struct LevelCosts {
    /// What a single bit costs, for luma and color.
    bits: [f32; 2],
    /// By the size of the transform, see `size_context`.
    sizes: Box<[SizeCosts; 5]>,
    /// For the part of a level above 3.
    ranges: Box<[[[RangeCosts; 21]; 2]; 4]>,
    /// How many coefficients there are: by the number of all places, color, and class.
    counts: [[[[f32; 12]; 2]; 2]; 7],
    signs: [[[f32; 2]; 3]; 2],
}

/// What it costs that a level is higher than 3 by the index of the entry. The last entry also
/// stands for everything above.
type RangeCosts = [f32; 13];

#[derive(Clone, Copy, Default)]
struct SizeCosts {
    all_zero: [[f32; 2]; 13],
    /// By color.
    planes: [PlaneCosts; 2],
}

#[derive(Clone, Copy)]
struct PlaneCosts {
    base: [[f32; 4]; 42],
    base_last: [[f32; 3]; 4],
    count_extra: [[f32; 2]; 9],
}

impl Default for PlaneCosts {
    fn default() -> Self {
        PlaneCosts { base: [[0.0; 4]; 42], base_last: [[0.0; 3]; 4], count_extra: [[0.0; 2]; 9] }
    }
}

impl LevelCosts {
    /// `bits` is what a bit costs, for luma and color.
    pub fn new(cdfs: &Cdfs, bits: [f32; 2]) -> Self {
        let mut costs = LevelCosts {
            bits,
            sizes: Default::default(),
            ranges: Box::new([[[[0.0; 13]; 21]; 2]; 4]),
            counts: [[[[0.0; 12]; 2]; 2]; 7],
            signs: [[[0.0; 2]; 3]; 2],
        };
        costs.update(cdfs);
        costs
    }

    /// Looks at the probabilities again.
    pub fn update(&mut self, cdfs: &Cdfs) {
        let parts = self.bits.map(|bit| bit * (1.0 / PARTS as f32));
        let fill = |costs: &mut [f32], cdf: &[u16], plane: usize| {
            for (value, cost) in costs.iter_mut().enumerate().take(cdf.len() - 1) {
                *cost = size(value, cdf) as f32 * parts[plane];
            }
        };
        let CoeffCdfs { all_zero, eob_extra, coeff_base, coeff_base_eob, coeff_br, .. } =
            &cdfs.coeffs;
        for (size, costs) in self.sizes.iter_mut().enumerate() {
            for (i, costs) in costs.all_zero.iter_mut().enumerate() {
                // The first 7 are for luma.
                fill(costs, &all_zero[size][i], usize::from(i >= 7));
            }
            for (plane, costs) in costs.planes.iter_mut().enumerate() {
                for (costs, cdf) in costs.base.iter_mut().zip(&coeff_base[size][plane]) {
                    fill(costs, cdf, plane);
                }
                for (costs, cdf) in costs.base_last.iter_mut().zip(&coeff_base_eob[size][plane]) {
                    fill(costs, cdf, plane);
                }
                for (costs, cdf) in costs.count_extra.iter_mut().zip(&eob_extra[size][plane]) {
                    fill(costs, cdf, plane);
                }
            }
        }
        for plane in 0..2 {
            for (costs, cdfs) in self.ranges.iter_mut().zip(coeff_br) {
                for (costs, cdf) in costs[plane].iter_mut().zip(&cdfs[plane]) {
                    // Up to four steps of up to 3
                    let mut steps = [0.0; 4];
                    fill(&mut steps, cdf, plane);
                    for (above, cost) in costs.iter_mut().enumerate() {
                        let last = if above < 12 { steps[above % 3] } else { 0.0 };
                        *cost = (above / 3) as f32 * steps[3] + last;
                    }
                }
            }
            for class in 0..2 {
                let coeffs = &cdfs.coeffs;
                let rows: [&[u16]; 7] = [
                    &coeffs.eob_pt_16[plane][class],
                    &coeffs.eob_pt_32[plane][class],
                    &coeffs.eob_pt_64[plane][class],
                    &coeffs.eob_pt_128[plane][class],
                    &coeffs.eob_pt_256[plane][class],
                    &coeffs.eob_pt_512[plane],
                    &coeffs.eob_pt_1024[plane],
                ];
                for (costs, cdf) in self.counts.iter_mut().zip(rows) {
                    fill(&mut costs[plane][class], cdf, plane);
                }
            }
            for (costs, cdf) in self.signs[plane].iter_mut().zip(&cdfs.coeffs.dc_sign[plane]) {
                fill(costs, cdf, plane);
            }
        }
    }

    /// The costs that matter for the transforms of a size. `class` is 1 if only the rows or the
    /// columns are transformed.
    pub fn for_transform(&self, size: TxSize, plane: usize, class: usize) -> TransformCosts<'_> {
        let plane = plane.min(1);
        let context = size_context(size);
        let area_log2 = size.width_log2().min(5) + size.height_log2().min(5);
        let costs = &self.sizes[context];
        let PlaneCosts { base, base_last, count_extra } = &costs.planes[plane];
        TransformCosts {
            bit: self.bits[plane],
            all_zero: &costs.all_zero,
            base,
            base_last,
            count_extra,
            ranges: &self.ranges[context.min(3)][plane],
            counts: &self.counts[area_log2 - 4][plane][class],
            signs: &self.signs[plane],
        }
    }
}

/// Selects probabilities by the size of a transform.
pub(super) fn size_context(size: TxSize) -> usize {
    (size.shorter() + size.longer()).div_ceil(2)
}

/// What the coefficients of a transform cost.
#[derive(Clone, Copy)]
pub(super) struct TransformCosts<'a> {
    pub bit: f32,
    /// For a transform with coefficients, and for one without them.
    pub all_zero: &'a [[f32; 2]; 13],
    /// The part of a level up to 3.
    pub base: &'a [[f32; 4]; 42],
    /// The same for the last coefficient, whose level is at least 1.
    pub base_last: &'a [[f32; 3]; 4],
    count_extra: &'a [[f32; 2]; 9],
    ranges: &'a [RangeCosts; 21],
    counts: &'a [f32; 12],
    pub signs: &'a [[f32; 2]; 3],
}

impl TransformCosts<'_> {
    /// What the number of coefficients costs.
    pub fn count(&self, count: usize) -> f32 {
        if count <= 2 {
            return self.counts[count - 1];
        }
        let bits = (count - 1).ilog2() as usize;
        let high = (count - 1) >> (bits - 1) & 1;
        self.counts[bits + 1] + self.count_extra[bits - 1][high] + (bits - 1) as f32 * self.bit
    }

    /// What the part of a level above 3 costs.
    #[inline(always)]
    pub fn range(&self, context: usize, level: u32) -> f32 {
        let costs = &self.ranges[context];
        if level < 15 {
            return costs[(level - 3) as usize];
        }
        let length = (level - 14).ilog2();
        costs[12] + (2 * length + 1) as f32 * self.bit
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::symbol::SymbolEncoder;
    use crate::encode::tests::Random;

    /// The counted bits are close to the length of the real data.
    #[test]
    fn counter_matches_encoder() {
        let mut random = Random::new(1);
        for cdf in [[26_000, 19_000, 9000, 700, 0, 0], [32_700, 32_600, 200, 100, 0, 0]] {
            let (mut counter, mut encoder) = (BitCounter::default(), SymbolEncoder::new());
            let mut row = cdf;
            for _ in 0..20_000 {
                let value = random.below(32_768) as u16;
                let value = cdf[..5].iter().position(|&part| value >= part).unwrap();
                counter.symbol(value, &mut row);
                encoder.symbol(value, &mut row);
                let (flag, part) = (random.below(10) == 0, 3300);
                counter.flag_with(flag, part);
                encoder.flag_with(flag, part);
            }
            let real = 8.0 * encoder.finish().len() as f32;
            let error = counter.bits() / real - 1.0;
            assert!(error.abs() < 0.01, "{} instead of {real}", counter.bits());
        }
    }
}
