//! How many bits symbols would take, to compare several ways to encode something.

use super::coefficients::{tx_type_cdf, TypeContext};
use super::palette::Palette;
use super::quality::BIT_PRICE;
use super::quantizer::DIGITS;
use super::symbol::SymbolSink;
use super::transform::{ForPairs, KernelSet};
use crate::block::TxSize;
use crate::cdf::{Cdfs, MvCdfs, MvComponentCdfs};
use crate::header::FrameHeader;
use crate::simd::Aligned;
use crate::symbol::adapt;
use crate::tile::coefficients::Class;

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
pub(super) fn size(value: usize, cdf: &[u16]) -> u32 {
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

/// What each part of the levels costs, in units of 1 / `PARTS` bits.
#[derive(Default)]
pub(super) struct LevelCosts {
    /// For a transform that has levels, and for one without them: by the size of the transform (see
    /// `size_context`) and the context.
    all_zero: [[[i32; 2]; 13]; 5],
    /// By the size of the transform (see `size_context`) and color.
    tables: Box<[[LevelTables; 2]; 5]>,
    /// How many levels there are: by the number of all places and the size of the transform (see
    /// `count_index`), color, and class.
    counts: Box<[[[CountCosts; 2]; 2]; 8]>,
    signs: [[[i32; 2]; 3]; 2],
    /// By the size of the transform, and `TypeContext::index`.
    types: Box<[[TypeCosts; TypeContext::COUNT]; 19]>,
}

/// What levels cost. There are two parts that have to be added, and both depend on the levels
/// around a place.
pub(super) struct LevelTables {
    /// The part up to 3, with the sign. A row has the levels 0 to 4, where 4 also stands for all
    /// above. There are 16 rows for each group of places: one for each sum of the levels around,
    /// which count up to 3. The probabilities are for half of these sums, but this is faster.
    pub base: [[i32; 8]; 9 * 16],
    /// The part above 3, for the levels 0 to 15. There is a row for each context.
    pub ranges: Aligned<[[i32; 16]; 21]>,
    /// The part up to 3 of the last level, with the sign, for the same levels as in `base`.
    pub last: [[i32; 8]; 4],
}

/// What the kinds of numbers of levels cost, see `count_kind`.
type CountCosts = [i32; COUNT_KINDS];
const COUNT_KINDS: usize = 20;

/// Numbers of levels with the same kind cost the same.
pub(super) const fn count_kind(count: usize) -> usize {
    if count <= 2 {
        return count - 1;
    }
    // The position of the highest bit matters, and the bit below it. All others are written as they
    // are.
    let bits = (count - 1).ilog2() as usize;
    2 * bits + ((count - 1) >> (bits - 1) & 1)
}

/// What it costs to write the type of a luma transform.
#[derive(Clone, Copy, Default)]
pub(super) struct TypeCosts {
    /// The costs of all types, in the same units as `Quantizer::estimate`.
    pub costs: ForPairs<i32>,
    /// Which types there are: for each kernel for the rows, the ones for the columns.
    pub allowed: [KernelSet; 4],
}

impl Default for LevelTables {
    fn default() -> Self {
        LevelTables { base: [[0; 8]; 9 * 16], ranges: Aligned([[0; 16]; 21]), last: [[0; 8]; 4] }
    }
}

impl LevelTables {
    /// Works out the costs from the probabilities of the part up to 3, of the same for the last
    /// level, and of the part above 3.
    fn update(&mut self, base: &[[u16; 5]; 42], last: &[[u16; 4]; 4], ranges: &[[u16; 5]; 21]) {
        let row = |[zero, one, two, more]: [i32; 4]| {
            let more = more + BIT;
            [zero, one + BIT, two + BIT, more, more, more, more, more]
        };
        // The first place always has the same context. All other groups have five of them: for the
        // sum 0, three times for two sums, and for the rest. The last context is never used.
        self.base[..16].fill(row(costs(&base[0])));
        for (rows, cdfs) in self.base[16..].chunks_exact_mut(16).zip(base[1..].chunks_exact(5)) {
            for (half, cdf) in cdfs.iter().enumerate() {
                let end = if half < 4 { 2 * half + 1 } else { 16 };
                rows[(2 * half).saturating_sub(1)..end].fill(row(costs(cdf)));
            }
        }
        for (rows, cdf) in self.last.iter_mut().zip(last) {
            // This level is never zero.
            let [one, two, more] = costs(cdf);
            *rows = row([0, one, two, more]);
        }
        for (row, cdf) in self.ranges.iter_mut().zip(ranges) {
            // Up to four steps of up to 3
            let steps: [i32; 4] = costs(cdf);
            for (above, cost) in row[3..].iter_mut().enumerate() {
                let last = if above < 12 { steps[above % 3] } else { 0 };
                *cost = (above / 3) as i32 * steps[3] + last;
            }
        }
    }
}

/// What the first values of a symbol cost.
#[inline(always)]
fn costs<const N: usize>(cdf: &[u16]) -> [i32; N] {
    std::array::from_fn(|value| size(value, cdf) as i32)
}

impl LevelCosts {
    /// Works out the costs.
    pub fn update(&mut self, cdfs: &mut Cdfs) {
        self.update_types(cdfs);
        let coeffs = &cdfs.coeffs;
        let all_zero = self.all_zero.iter_mut().flatten();
        for (cost, cdf) in all_zero.zip(coeffs.all_zero.iter().flatten()) {
            *cost = costs(cdf);
        }
        for (cost, cdf) in self.signs.iter_mut().flatten().zip(coeffs.dc_sign.iter().flatten()) {
            *cost = costs(cdf);
        }
        for (size, tables) in self.tables.iter_mut().enumerate() {
            for (plane, tables) in tables.iter_mut().enumerate() {
                tables.update(
                    &coeffs.coeff_base[size][plane],
                    &coeffs.coeff_base_eob[size][plane],
                    &coeffs.coeff_br[size.min(3)][plane],
                );
            }
        }
        for plane in 0..2 {
            for class in 0..2 {
                let lengths: [&[u16]; 8] = [
                    &coeffs.eob_pt_16[plane][class],
                    &coeffs.eob_pt_32[plane][class],
                    &coeffs.eob_pt_64[plane][class],
                    &coeffs.eob_pt_128[plane][class],
                    &coeffs.eob_pt_256[plane][class],
                    &coeffs.eob_pt_512[plane],
                    &coeffs.eob_pt_1024[plane],
                    &coeffs.eob_pt_1024[plane],
                ];
                for (index, cdf) in lengths.into_iter().enumerate() {
                    // Transforms with this index have this `size_context`.
                    let next_bits = &coeffs.eob_extra[index.div_ceil(2)][plane];
                    self.counts[index][plane][class] = count_costs(cdf, next_bits);
                }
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

    /// The costs that matter for the transforms of a size.
    #[inline(always)]
    pub fn for_transform(&self, size: TxSize, plane: usize, class: Class) -> TransformCosts<'_> {
        let plane = plane.min(1);
        let is_line = usize::from(class != Class::Both);
        TransformCosts {
            levels: &self.tables[size_context(size)][plane],
            counts: &self.counts[count_index(size)][plane][is_line],
            signs: &self.signs[plane],
        }
    }

    /// What it costs to say whether all levels of a transform are zero, with the price of a bit.
    pub fn all_zero(&self, size: TxSize, context: usize, is_empty: bool) -> f32 {
        self.all_zero[size_context(size)][context][usize::from(is_empty)] as f32 * PART_PRICE
    }
}

/// Selects probabilities by the size of a transform.
pub(super) fn size_context(size: TxSize) -> usize {
    (size.shorter() + size.longer()).div_ceil(2)
}

/// The position in `LevelCosts::counts`. The largest number of places is in the list twice, because
/// transforms with more than 32 rows or columns also have it, but not the same probabilities.
fn count_index(size: TxSize) -> usize {
    let area_log2 = size.width_log2().min(5) + size.height_log2().min(5);
    area_log2 - 4 + usize::from(size_context(size) == 4)
}

/// What the kinds of numbers cost, see `count_kind`. This needs the probabilities of the position of
/// the highest bit, and those of the bit below.
fn count_costs(lengths: &[u16], next_bits: &[[u16; 3]; 9]) -> CountCosts {
    // The last entry is not for a value.
    let values = lengths.len() - 1;
    std::array::from_fn(|kind| {
        let bits = kind / 2;
        let cost = match kind {
            0 | 1 => size(kind, lengths),
            _ if bits + 1 >= values => 0,
            _ => size(bits + 1, lengths) + size(kind % 2, &next_bits[bits - 1]),
        };
        cost as i32 + bits.saturating_sub(1) as i32 * BIT
    })
}

/// What the levels of a transform cost, in units of 1 / `PARTS` bits.
pub(super) struct TransformCosts<'a> {
    pub levels: &'a LevelTables,
    /// What the number of levels costs, see `count_kind`.
    pub counts: &'a CountCosts,
    /// The sign of the first level, by its context. That of others is one bit.
    pub signs: &'a [[i32; 2]; 3],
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
