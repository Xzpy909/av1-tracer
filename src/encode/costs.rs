//! How many bits symbols would take, to compare several ways to encode something.

use super::coefficients::{tx_type_cdf, TypeContext};
use super::palette::Palette;
use super::quality::BIT_PRICE;
use super::quantizer::DIGITS;
use super::symbol::SymbolSink;
use super::transform::{ForPairs, KernelSet};
use crate::block::TxSize;
use crate::cdf::{Cdfs, CoeffCdfs, MvCdfs, MvComponentCdfs};
use crate::header::FrameHeader;
use crate::symbol::adapt;

/// Bits are counted in units of 1 / `PARTS`.
const PARTS: u32 = 1 << 10;
/// One bit in these units.
pub(super) const BIT: i32 = PARTS as i32;
/// By how much the squared error has to go down for each of them.
pub(super) const PART_PRICE: f32 = BIT_PRICE / PARTS as f32;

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
pub(super) struct BitCounter<'a> {
    total: u32,
    vectors: Option<&'a VectorCosts>,
}

impl<'a> BitCounter<'a> {
    pub fn new(vectors: &'a VectorCosts) -> Self {
        BitCounter { total: 0, vectors: Some(vectors) }
    }

    pub fn bits(&self) -> f32 {
        self.total as f32 * (1.0 / PARTS as f32)
    }

    /// The same in units of 1 / `PARTS` bits.
    pub fn parts(&self) -> u32 {
        self.total
    }
}

impl SymbolSink for BitCounter<'_> {
    #[inline(always)]
    fn symbol_of(&mut self, _: usize, value: usize, cdf: &mut [u16]) {
        self.total += size(value, cdf);
    }

    #[inline]
    fn flag_with(&mut self, value: bool, part: u32) {
        let part = part.min(32768 - 64) as usize / 64;
        self.total += u32::from(SIZES[if value { part } else { 512 - part }]);
    }

    #[inline(always)]
    fn vector(&mut self, difference: [i32; 2]) -> bool {
        let Some(parts) = self.vectors.and_then(|costs| costs.find(difference)) else {
            return false;
        };
        self.total += parts;
        true
    }

    fn indices(
        &mut self,
        palette: &Palette,
        visible: (usize, usize),
        cdfs: &[[u16; 9]; 5],
    ) -> bool {
        let colors = palette.colors.len();
        for (counts, cdf) in palette.count_places(visible).iter().zip(cdfs) {
            for (place, &count) in counts[..colors].iter().enumerate() {
                self.total += count * size(place, cdf);
            }
        }
        true
    }
}

/// Only lets the probabilities adapt to symbols, as if they were written.
pub(super) struct Rehearsal;

impl SymbolSink for Rehearsal {
    #[inline(always)]
    fn symbol_of(&mut self, count: usize, value: usize, cdf: &mut [u16]) {
        adapt(cdf, count, value);
    }

    #[inline(always)]
    fn flag_with(&mut self, _: bool, _: u32) {}
}

/// Costs of vectors are in tables if both parts are at most so many samples long.
const MAX_VECTOR: usize = 128;

/// What the difference between a vector to another frame and its candidate costs, in units of
/// 1 / `PARTS` bits.
#[derive(Default)]
pub(super) struct VectorCosts {
    /// Which parts are not zero: 2 is for the vertical one, and 1 for the horizontal one.
    joints: [u32; 4],
    parts: [VectorPartCosts; 2],
}

/// The costs for the vertical or the horizontal part of a vector.
struct VectorPartCosts {
    signs: [u32; 2],
    /// The number of whole samples below the length.
    whole: [u32; MAX_VECTOR],
    /// The rest in units of 1/8 sample if that number is 0, 1, or higher.
    rest: [[u32; 8]; 3],
}

impl Default for VectorPartCosts {
    fn default() -> Self {
        VectorPartCosts { signs: [0; 2], whole: [0; MAX_VECTOR], rest: [[0; 8]; 3] }
    }
}

impl VectorCosts {
    /// Works out the costs.
    pub fn update(&mut self, cdfs: &MvCdfs, header: &FrameHeader) {
        for (value, cost) in self.joints.iter_mut().enumerate() {
            *cost = size(value, &cdfs.joint);
        }
        for (costs, cdfs) in self.parts.iter_mut().zip(&cdfs.components) {
            costs.update(cdfs, header);
        }
    }

    /// The cost of a difference with a vertical and a horizontal part, if it is known.
    #[inline(always)]
    fn find(&self, difference: [i32; 2]) -> Option<u32> {
        let [row, column] = difference;
        let joint = usize::from(row != 0) * 2 + usize::from(column != 0);
        let mut sum = self.joints[joint];
        for (difference, costs) in difference.into_iter().zip(&self.parts) {
            if difference != 0 {
                let length = difference.unsigned_abs() as usize - 1;
                let whole = length >> 3;
                sum += costs.signs[usize::from(difference < 0)]
                    + costs.whole.get(whole)?
                    + costs.rest[whole.min(2)][length & 7];
            }
        }
        Some(sum)
    }
}

impl VectorPartCosts {
    fn update(&mut self, cdfs: &MvComponentCdfs, header: &FrameHeader) {
        self.signs = [0, 1].map(|sign| size(sign, &cdfs.sign));
        for (whole, cost) in self.whole.iter_mut().enumerate() {
            let class = whole.max(1).ilog2() as usize;
            *cost = size(class, &cdfs.class);
            if class == 0 {
                *cost += size(whole, &cdfs.class0_bit);
            } else {
                let bits = cdfs.bits[..class].iter().enumerate();
                *cost += bits.map(|(i, cdf)| size(whole >> i & 1, cdf)).sum::<u32>();
            }
        }
        let [zero, one] = &cdfs.class0_fr;
        let rows = [(zero, &cdfs.class0_hp), (one, &cdfs.class0_hp), (&cdfs.fr, &cdfs.hp)];
        for (costs, (fraction, high_precision)) in self.rest.iter_mut().zip(rows) {
            for (rest, cost) in costs.iter_mut().enumerate() {
                *cost = 0;
                if !header.integer_mv {
                    *cost += size(rest >> 1, fraction);
                }
                if header.high_precision_mv {
                    *cost += size(rest & 1, high_precision);
                }
            }
        }
    }
}

/// What each part of the coefficients costs, in units of 1 / `PARTS` bits.
pub(super) struct LevelCosts {
    /// By the size of the transform, see `size_context`.
    sizes: Box<[SizeCosts; 5]>,
    /// For the part of a level above 3.
    ranges: Box<[[[RangeCosts; 21]; 2]; 4]>,
    /// How many coefficients there are: by the number of all places, color, and class.
    counts: [[[[i32; 12]; 2]; 2]; 7],
    signs: [[[i32; 2]; 3]; 2],
    /// By the size of the transform, and `TypeContext::index`.
    types: Box<[[TypeCosts; TypeContext::COUNT]; 19]>,
}

/// What it costs to write the type of a luma transform.
#[derive(Clone, Copy, Default)]
pub(super) struct TypeCosts {
    /// The costs of all types, in the same units as `Quantizer::estimate`.
    pub costs: ForPairs<i32>,
    /// Which types there are: for each kernel for the rows, the ones for the columns.
    pub allowed: [KernelSet; 4],
}

/// More than anything else costs, but small enough so that this can be added.
const IMPOSSIBLE: i32 = i32::MAX / 4;

/// The contexts for the part of a level up to 3 if there is nothing around it, for all places but
/// the first one, and transforms of both rows and columns.
pub(super) const DIAGONAL_CONTEXTS: [usize; 5] = [1, 6, 11, 16, 21];

/// What it costs that a level is higher than 3 by the index of the entry. The last entry also
/// stands for everything above.
type RangeCosts = [i32; 13];

#[derive(Clone, Copy, Default)]
struct SizeCosts {
    all_zero: [[i32; 2]; 13],
    /// By color.
    planes: [PlaneCosts; 2],
}

#[derive(Clone, Copy)]
struct PlaneCosts {
    base: [[i32; 4]; 42],
    diagonals: [[[i32; 8]; 4]; 5],
    base_last: [[i32; 3]; 4],
    least_last: [[i32; 8]; 5],
    count_extra: [[i32; 2]; 9],
    least_extra: [i32; 12],
}

impl Default for PlaneCosts {
    fn default() -> Self {
        PlaneCosts {
            base: [[0; 4]; 42],
            diagonals: [[[0; 8]; 4]; 5],
            base_last: [[0; 3]; 4],
            least_last: [[0; 8]; 5],
            count_extra: [[0; 2]; 9],
            least_extra: [0; 12],
        }
    }
}

impl Default for LevelCosts {
    fn default() -> Self {
        LevelCosts {
            sizes: Default::default(),
            ranges: Box::new([[[[0; 13]; 21]; 2]; 4]),
            counts: [[[[0; 12]; 2]; 2]; 7],
            signs: [[[0; 2]; 3]; 2],
            types: Box::new([[TypeCosts::default(); TypeContext::COUNT]; 19]),
        }
    }
}

impl LevelCosts {
    /// Works out the costs.
    pub fn update(&mut self, cdfs: &mut Cdfs) {
        self.update_types(cdfs);
        let fill = |costs: &mut [i32], cdf: &[u16]| {
            for (value, cost) in costs.iter_mut().enumerate().take(cdf.len() - 1) {
                *cost = size(value, cdf) as i32;
            }
        };
        let CoeffCdfs { all_zero, eob_extra, coeff_base, coeff_base_eob, coeff_br, .. } =
            &cdfs.coeffs;
        for (size, costs) in self.sizes.iter_mut().enumerate() {
            for (costs, cdf) in costs.all_zero.iter_mut().zip(&all_zero[size]) {
                fill(costs, cdf);
            }
            for (plane, costs) in costs.planes.iter_mut().enumerate() {
                for (costs, cdf) in costs.base.iter_mut().zip(&coeff_base[size][plane]) {
                    fill(costs, cdf);
                }
                for (offset, table) in DIAGONAL_CONTEXTS.into_iter().zip(&mut costs.diagonals) {
                    for (level, table) in table.iter_mut().enumerate() {
                        for (context, cost) in table.iter_mut().enumerate().take(5) {
                            let sign = if level > 0 { BIT } else { 0 };
                            *cost = costs.base[offset + context][level] + sign;
                        }
                    }
                }
                for (costs, cdf) in costs.base_last.iter_mut().zip(&coeff_base_eob[size][plane]) {
                    fill(costs, cdf);
                }
                for (i, table) in costs.least_last.iter_mut().enumerate() {
                    let (a, b) = (costs.base_last[1 + i / 2], costs.base_last[1 + i.div_ceil(2)]);
                    let [one, two, more] = [0, 1, 2].map(|level| a[level].min(b[level]) + BIT);
                    *table = [IMPOSSIBLE, one, two, more, 0, 0, 0, IMPOSSIBLE];
                }
                for (i, cdf) in eob_extra[size][plane].iter().enumerate() {
                    let costs_of_bit = &mut costs.count_extra[i];
                    fill(costs_of_bit, cdf);
                    let least = costs_of_bit[0].min(costs_of_bit[1]);
                    costs.least_extra[i + 2] = least + i as i32 * BIT;
                }
            }
        }
        for plane in 0..2 {
            for (costs, cdfs) in self.ranges.iter_mut().zip(coeff_br) {
                for (costs, cdf) in costs[plane].iter_mut().zip(&cdfs[plane]) {
                    // Up to four steps of up to 3
                    let mut steps = [0; 4];
                    fill(&mut steps, cdf);
                    for (above, cost) in costs.iter_mut().enumerate() {
                        let last = if above < 12 { steps[above % 3] } else { 0 };
                        *cost = (above / 3) as i32 * steps[3] + last;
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
                for (area, cdf) in rows.into_iter().enumerate() {
                    fill(&mut self.counts[area][plane][class], cdf);
                }
            }
            for (costs, cdf) in self.signs[plane].iter_mut().zip(&cdfs.coeffs.dc_sign[plane]) {
                fill(costs, cdf);
            }
        }
    }

    fn update_types(&mut self, cdfs: &mut Cdfs) {
        // Larger ones have only one type.
        let sizes = (2..=5usize).flat_map(|width| (2..=5usize).map(move |height| (width, height)));
        for (width, height) in sizes.filter(|(width, height)| width.abs_diff(*height) <= 2) {
            let tx_size = TxSize::from_log2(width, height);
            for (context, costs) in TypeContext::all().zip(&mut self.types[tx_size as usize]) {
                *costs = TypeCosts::default();
                let Some(cdf) = tx_type_cdf(cdfs, tx_size, context) else {
                    continue;
                };
                for (i, kind) in context.types(tx_size).iter().enumerate() {
                    let (columns, rows) = kind.kernels();
                    let cost = size(i, cdf) << (DIGITS - PARTS.ilog2());
                    costs.costs[columns as usize][rows as usize] = cost as i32;
                    costs.allowed[rows as usize] |= 1 << columns as u8;
                }
            }
        }
    }

    /// What it costs to write the type of a luma transform. There has to be a choice.
    pub fn for_types(&self, size: TxSize, context: TypeContext) -> &TypeCosts {
        &self.types[size as usize][context.index()]
    }

    /// The costs that matter for the transforms of a size. `class` is 1 if only the rows or the
    /// columns are transformed.
    pub fn for_transform(&self, size: TxSize, plane: usize, class: usize) -> TransformCosts<'_> {
        let plane = plane.min(1);
        let context = size_context(size);
        let area_log2 = size.width_log2().min(5) + size.height_log2().min(5);
        let costs = &self.sizes[context];
        let PlaneCosts { base, diagonals, base_last, least_last, count_extra, least_extra } =
            &costs.planes[plane];
        TransformCosts {
            all_zero: &costs.all_zero,
            base,
            diagonals,
            base_last,
            least_last,
            count_extra,
            least_extra,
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

/// What the coefficients of a transform cost, in units of 1 / `PARTS` bits.
pub(super) struct TransformCosts<'a> {
    /// For a transform with coefficients, and for one without them.
    all_zero: &'a [[i32; 2]; 13],
    /// The part of a level up to 3.
    pub base: &'a [[i32; 4]; 42],
    /// The same for `DIAGONAL_CONTEXTS`: by level, and then by what the levels around it add to the
    /// context. This contains the sign. All entries after the first five are zero.
    pub diagonals: &'a [[[i32; 8]; 4]; 5],
    /// The same for the last coefficient, whose level is at least 1.
    pub base_last: &'a [[i32; 3]; 4],
    /// The least of these for one or two of the contexts after the first one: 1, 1 and 2, 2, 2 and
    /// 3, or 3. This contains the sign. The entries are for levels from 0 to 3, where 0 is
    /// `IMPOSSIBLE`. This is also in the last entry.
    pub least_last: &'a [[i32; 8]; 5],
    count_extra: &'a [[i32; 2]; 9],
    /// What a number of coefficients costs in addition to `counts`, at least.
    least_extra: &'a [i32; 12],
    ranges: &'a [RangeCosts; 21],
    counts: &'a [i32; 12],
    /// The sign of the first coefficient. That of others is one bit.
    pub signs: &'a [[i32; 2]; 3],
}

impl TransformCosts<'_> {
    /// What it costs to say whether all levels are zero, with the price of a bit.
    pub fn all_zero(&self, context: usize, is_empty: bool) -> f32 {
        self.all_zero[context][usize::from(is_empty)] as f32 * PART_PRICE
    }

    /// What the number of coefficients costs.
    #[inline(always)]
    pub fn count(&self, count: usize) -> i32 {
        if count <= 2 {
            return self.counts[count - 1];
        }
        let bits = (count - 1).ilog2() as usize;
        let high = (count - 1) >> (bits - 1) & 1;
        self.counts[bits + 1] + self.count_extra[bits - 1][high] + (bits as i32 - 1) * BIT
    }

    /// What any number of coefficients from the first to the last one costs at least. The first one
    /// is not below 2, and the last one is not more than twice as large.
    #[inline(always)]
    pub fn least_count(&self, first: usize, last: usize) -> i32 {
        let least = |count: usize| {
            let kind = ((count - 1).ilog2() as usize + 1) % 12;
            self.counts[kind] + self.least_extra[kind]
        };
        least(first).min(least(last))
    }

    /// What the part of a level above 3 costs.
    #[inline(always)]
    pub fn range(&self, context: usize, level: i32) -> i32 {
        let costs = &self.ranges[context];
        if level < 15 {
            return costs[(level - 3) as usize];
        }
        let length = (level - 14).ilog2() as i32;
        costs[12] + (2 * length + 1) * BIT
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
