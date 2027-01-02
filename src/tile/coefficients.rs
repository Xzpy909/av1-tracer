//! Reading transform coefficients.

use super::levels::{places_for, read_above, LevelReader, Levels, ABOVE, STRIDE};
use super::plan::Coefficient;
use super::scaling::{Factors, Scaling};
use super::{set_few, Block, Tile};
use crate::block::{flag, mode, BlockSize, TxSize};
use crate::simd::{dispatch, Simd};
use crate::symbol::{Bits, SymbolDecoder};
use crate::transform::TxType;

/// How the coefficients of a block depend on each other.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Class {
    /// Transformed in both directions, or in none.
    Both,
    /// Only rows are transformed.
    Rows,
    /// Only columns are transformed.
    Columns,
}

impl Class {
    pub fn new(kind: TxType) -> Self {
        match kind {
            TxType::HDct | TxType::HAdst | TxType::HFlipAdst => Class::Rows,
            TxType::VDct | TxType::VAdst | TxType::VFlipAdst => Class::Columns,
            _ => Class::Both,
        }
    }
}

/// The transform types that a block can choose from, by the value that selects them.
pub(crate) type TypeSet = &'static [TxType];

const DCT_ONLY: TypeSet = &[TxType::DctDct];
const INTRA_SEVEN: TypeSet = &[
    TxType::Identity,
    TxType::DctDct,
    TxType::VDct,
    TxType::HDct,
    TxType::AdstAdst,
    TxType::AdstDct,
    TxType::DctAdst,
];
const INTRA_FIVE: TypeSet =
    &[TxType::Identity, TxType::DctDct, TxType::AdstAdst, TxType::AdstDct, TxType::DctAdst];
const INTER_ALL: TypeSet = &[
    TxType::Identity,
    TxType::VDct,
    TxType::HDct,
    TxType::VAdst,
    TxType::HAdst,
    TxType::VFlipAdst,
    TxType::HFlipAdst,
    TxType::DctDct,
    TxType::AdstDct,
    TxType::DctAdst,
    TxType::FlipAdstDct,
    TxType::DctFlipAdst,
    TxType::AdstAdst,
    TxType::FlipAdstFlipAdst,
    TxType::AdstFlipAdst,
    TxType::FlipAdstAdst,
];
const INTER_TWELVE: TypeSet = &[
    TxType::Identity,
    TxType::VDct,
    TxType::HDct,
    TxType::DctDct,
    TxType::AdstDct,
    TxType::DctAdst,
    TxType::FlipAdstDct,
    TxType::DctFlipAdst,
    TxType::AdstAdst,
    TxType::FlipAdstFlipAdst,
    TxType::AdstFlipAdst,
    TxType::FlipAdstAdst,
];
const INTER_TWO: TypeSet = &[TxType::Identity, TxType::DctDct];

#[inline]
pub(crate) fn type_set(size: TxSize, is_inter: bool, reduced: bool) -> TypeSet {
    match (is_inter, size.longer()) {
        (_, 4..) | (false, 3) => DCT_ONLY,
        (true, 3) => INTER_TWO,
        (true, _) if reduced => INTER_TWO,
        (true, _) if size.shorter() == 2 => INTER_TWELVE,
        (true, _) => INTER_ALL,
        (false, _) if reduced || size.shorter() == 2 => INTRA_FIVE,
        (false, _) => INTRA_SEVEN,
    }
}

/// The transform type that goes with an intra prediction mode.
pub(crate) fn type_for_mode(mode: u8) -> TxType {
    match mode {
        mode::V | mode::D113 | mode::D67 | mode::SMOOTH_V => TxType::AdstDct,
        mode::H | mode::D157 | mode::D203 | mode::SMOOTH_H => TxType::DctAdst,
        mode::D135 | mode::SMOOTH | mode::PAETH => TxType::AdstAdst,
        _ => TxType::DctDct,
    }
}

/// The luma mode that selects the probabilities of transform types.
pub(crate) fn mode_for_type(mode: u8, filter_intra: Option<usize>) -> u8 {
    match filter_intra {
        Some(filter) => [mode::DC, mode::V, mode::H, mode::D157, mode::DC][filter],
        None => mode,
    }
}

/// Coefficients are listed by diagonals. This gives the order for blocks of a size, and with it
/// everything about a position that selects probabilities:
///
/// - Bits 0 to 9 are the position: the column times the height, plus the row.
/// - Bits 10 to 14 are added to the context for the base level.
/// - Bit 15 is not set in the first two rows and columns.
///
/// `shape` is the width minus the height of the block, of which only the sign is used.
pub(crate) const fn scan<const N: usize>(width: usize, height: usize, shape: i32) -> [u16; N] {
    let mut order = [0; N];
    let mut next = 0;
    let mut diagonal = 0;
    while next < N {
        let down = width < height || width == height && diagonal % 2 == 1;
        let mut i = 0;
        while i <= diagonal {
            let y = if down { i } else { diagonal - i };
            let x = diagonal - y;
            i += 1;
            if x >= width || y >= height {
                continue;
            }
            let offset = if diagonal == 0 {
                0
            } else if shape == 0 && diagonal < 2 {
                1
            } else if shape < 0 && y < 2 {
                11
            } else if shape > 0 && x < 2 {
                16
            } else if diagonal < 4 {
                6
            } else {
                21
            };
            let far = x >= 2 || y >= 2;
            order[next] = (x * height + y) as u16 | offset << 10 | (far as u16) << 15;
            next += 1;
        }
        diagonal += 1;
    }
    order
}

dispatch! {
    /// Reads the signs of all levels that are not zero, but only those of the first `count` that were
    /// found, and the rest of very large levels. Adds the coefficients to `output`, and returns the
    /// sum of the levels.
    fn read_signs(
        symbols: &mut SymbolDecoder,
        levels: &mut Levels,
        count: usize,
        scaling: &Scaling,
        output: &mut Vec<Coefficient>,
    ) -> u32 = read_signs_with;
}

#[inline(always)]
fn read_signs_with<S: Simd>(
    _: S,
    symbols: &mut SymbolDecoder,
    levels: &mut Levels,
    count: usize,
    scaling: &Scaling,
    output: &mut Vec<Coefficient>,
) -> u32 {
    // The compiler keeps this copy in registers.
    let mut reader = symbols.clone();
    let mut bits = Bits::NONE;
    let Levels { levels, found, signed, factors } = levels;
    let mut total = 0;
    let places = found[..count].iter().rev();
    for ((signed, factor), &place) in signed.iter_mut().zip(&mut *factors).zip(places) {
        let place = usize::from(place) % 2048;
        let level = u32::from(levels[place] & 15);
        levels[place] = 0;
        let is_negative = bits.bit(&mut reader);
        let level =
            if level < 15 { level } else { bits.golomb(&mut reader).wrapping_add(15) & 0xFFFFF };
        total += level;
        *signed = Scaling::pack(level, is_negative, place);
        *factor = scaling.factors[place];
    }
    bits.finish(&mut reader);
    *symbols = reader;
    let length = output.len() + count;
    // Whole vectors are faster than a copy of the right length. What is too much is removed after it.
    for i in 0..count.div_ceil(8) {
        // Copies let the compiler use vectors.
        let (signed, factors) = (signed.as_chunks::<8>().0[i], factors.as_chunks::<8>().0[i]);
        let mut group = [Coefficient::default(); 8];
        for i in 0..8 {
            group[i] = scaling.coefficient(signed[i], scaling.steps[1], factors[i]);
        }
        output.extend_from_slice(&group);
    }
    output.truncate(length);
    total
}

/// Reads the rest of a level that is at least 15.
#[inline(always)]
fn read_large_level(symbols: &mut SymbolDecoder) -> u32 {
    // Another function gets a copy, so that the original can stay in registers.
    let mut copy = symbols.clone();
    let level = copy.golomb().wrapping_add(15) & 0xFFFFF;
    *symbols = copy;
    level
}

/// What a transform with coefficients leaves behind for the next ones: 1, plus 4 if the sum of its
/// levels is above 3, plus 16 if the first level is negative or 64 if it is positive. With these
/// distances two such values can be added.
pub(crate) fn edge_value(total: u32, first: i32) -> u8 {
    let first = match first {
        ..0 => 16,
        0 => 0,
        _ => 64,
    };
    u8::from(total > 0) + if total > 3 { 4 } else { 0 } + first
}

/// The values at the places along a side of a transform. Of 16 values, the second half is added
/// to the first.
#[inline(always)]
fn gather(edge: &[u8]) -> u64 {
    let eight = |edge: &[u8]| edge.first_chunk().map_or(0, |&eight| u64::from_le_bytes(eight));
    match *edge {
        [a] => a.into(),
        [a, b] => u16::from_le_bytes([a, b]).into(),
        [a, b, c, d] => u32::from_le_bytes([a, b, c, d]).into(),
        [_, _, _, _, _, _, _, _] => eight(edge),
        _ => eight(edge) + eight(edge.get(8..).unwrap_or_default()),
    }
}

/// What is known about the coefficients of a transform block.
#[derive(Default)]
pub(super) struct Coded {
    pub kind: TxType,
    /// Only the first columns and rows can have coefficients.
    pub columns: usize,
    pub rows: usize,
    /// How many are not zero.
    pub count: usize,
}

impl Tile<'_> {
    /// Reads the coefficients of a transform block at a position in units of 4 samples of the
    /// plane, and adds them to the plan. Returns nothing if there are none.
    pub(super) fn read_coefficients(
        &mut self,
        block: &Block,
        plane: usize,
        (row, column): (usize, usize),
        size: TxSize,
    ) -> Option<Coded> {
        let (width4, height4) = (size.width4(), size.height4());
        let above = self.above.index(plane, column)..;
        let left = self.left.index(plane, row)..;
        let above = gather(&self.above.coefficients[plane][above][..width4]);
        let left = gather(&self.left.coefficients[plane][left][..height4]);
        let area = if plane == 0 { block.info.size } else { block.uv_size };
        let context = zero_context(area, plane, size, above, left);

        let size_context = (size.shorter() + size.longer()).div_ceil(2);
        let is_chroma = usize::from(plane > 0);
        let all_zero = self.symbols.flag(&mut self.cdfs.coeffs.all_zero[size_context][context]);
        if all_zero {
            if plane == 0 {
                self.set_tx_type((row, column), size, TxType::DctDct);
            }
            self.set_coefficient_contexts(plane, (row, column), size, 0);
            return None;
        }

        let kind = self.read_tx_type(block, plane, (row, column), size);
        let class = Class::new(kind);
        let width_log2 = size.width_log2().min(5);
        let height_log2 = size.height_log2().min(5);
        let count = self.read_count(size_context, is_chroma, class, width_log2 + height_log2);

        // The last coefficient cannot be zero, so it has its own probabilities.
        let last = count - 1;
        let places = places_for(size);
        let area = 1 << (width_log2 + height_log2);
        let (x, y) = match class {
            Class::Both => places[last].split(),
            Class::Rows => (last >> height_log2, last & ((1 << height_log2) - 1)),
            Class::Columns => (last & ((1 << width_log2) - 1), last >> width_log2),
        };
        let coeffs = &mut self.cdfs.coeffs;
        let mut reader = LevelReader {
            symbols: &mut self.symbols,
            rows: self.level_rows.get(size_context, is_chroma),
            levels: &mut self.levels,
            count: 1,
        };
        let context = match last {
            0 => 0,
            _ if last <= area / 8 => 1,
            _ if last <= area / 4 => 2,
            _ => 3,
        };
        let cdf = &mut coeffs.coeff_base_eob[size_context][is_chroma][context];
        let mut level = 0x101 * (reader.symbols.symbol(cdf) + 1) as u16;
        if level == 0x303 {
            let is_near = match class {
                Class::Both => x < 2 && y < 2,
                Class::Rows => x == 0,
                Class::Columns => y == 0,
            };
            let context = match (last, is_near) {
                (0, _) => 0,
                (_, true) => 7,
                (_, false) => 14,
            };
            level += read_above(reader.symbols, &mut reader.rows[ABOVE + context]);
        }
        let place = x * STRIDE + y;
        reader.levels.levels[place] = level;
        reader.levels.found[0] = place as u16;
        if last > 0 {
            reader.read(class, &places[..last], (width_log2, height_log2));
        }
        let found = reader.count;

        let (columns, rows) = match class {
            Class::Both => ((x + y + 1).min(1 << width_log2), (x + y + 1).min(1 << height_log2)),
            Class::Rows => (x + 1, if x == 0 { count } else { 1 << height_log2 }),
            Class::Columns => (if y == 0 { count } else { 1 << width_log2 }, y + 1),
        };

        // Signs and very large levels follow in the opposite order.
        let factors = match block.matrix_levels[plane] {
            level if level < 15 && (kind as u8) < TxType::Identity as u8 => {
                self.factors.get(plane, level, size)
            }
            _ => Factors::NONE,
        };
        let bit_depth = self.frame.sequence.info.bit_depth;
        let scaling = Scaling::new(size, bit_depth, block.steps[plane], factors);
        let mut total = 0;
        let mut first = 0;
        let mut count_after = found;
        if self.levels.found[found - 1] == 0 {
            count_after -= 1;
            let context = sign_context(above, left);
            let is_negative = self.symbols.flag(&mut coeffs.dc_sign[is_chroma][context]);
            first = if is_negative { -1 } else { 1 };
            total = u32::from(std::mem::take(&mut self.levels.levels[0]) & 15);
            if total == 15 {
                total = read_large_level(&mut self.symbols);
            }
            let signed = Scaling::pack(total, is_negative, 0);
            let coefficient = scaling.coefficient(signed, scaling.steps[0], scaling.factors[0]);
            self.plan.coefficients.push(coefficient);
        }
        if count_after > 0 {
            let output = &mut self.plan.coefficients;
            let symbols = &mut self.symbols;
            total += read_signs(symbols, &mut self.levels, count_after, &scaling, output);
        }
        self.set_coefficient_contexts(plane, (row, column), size, edge_value(total, first));
        Some(Coded { kind, columns, rows, count: found })
    }

    /// Reads how many coefficients there are, counting to the last one that is not zero.
    fn read_count(
        &mut self,
        size_context: usize,
        is_chroma: usize,
        class: Class,
        area_log2: usize,
    ) -> usize {
        let coeffs = &mut self.cdfs.coeffs;
        let symbols = &mut self.symbols;
        let context = usize::from(class != Class::Both);
        let magnitude = match area_log2 {
            4 => symbols.symbol(&mut coeffs.eob_pt_16[is_chroma][context]),
            5 => symbols.symbol(&mut coeffs.eob_pt_32[is_chroma][context]),
            6 => symbols.symbol(&mut coeffs.eob_pt_64[is_chroma][context]),
            7 => symbols.symbol(&mut coeffs.eob_pt_128[is_chroma][context]),
            8 => symbols.symbol(&mut coeffs.eob_pt_256[is_chroma][context]),
            9 => symbols.symbol(&mut coeffs.eob_pt_512[is_chroma]),
            _ => symbols.symbol(&mut coeffs.eob_pt_1024[is_chroma]),
        };
        if magnitude < 2 {
            return magnitude + 1;
        }
        let bits = magnitude - 1;
        let high = symbols.flag(&mut coeffs.eob_extra[size_context][is_chroma][bits - 1]);
        let rest = symbols.bits(bits as u32 - 1) as usize;
        (1 << bits) + 1 + (usize::from(high) << (bits - 1)) + rest
    }

    /// Finds the transform type, which is only written for luma blocks.
    fn read_tx_type(
        &mut self,
        block: &Block,
        plane: usize,
        (row, column): (usize, usize),
        size: TxSize,
    ) -> TxType {
        let is_inter = block.info.has(flag::INTER);
        let set = type_set(size, is_inter, self.frame.header.reduced_tx_set);
        if plane > 0 {
            if block.lossless {
                return TxType::DctDct;
            }
            let kind = if is_inter {
                let row = block.row.max(row << self.shift_y);
                let column = block.column.max(column << self.shift_x);
                self.tx_types[(row % 32, column % 32)]
            } else {
                type_for_mode(block.info.uv_mode())
            };
            return if set.contains(&kind) { kind } else { TxType::DctDct };
        }
        let mut kind = TxType::DctDct;
        if set.len() > 1 && block.has_quantizer {
            let modes = &mut self.cdfs.modes;
            let square = size.shorter();
            let filter = block.filter_intra.map(usize::from);
            let mode = mode_for_type(block.info.mode, filter);
            let symbol = match (is_inter, set.len()) {
                (true, 16) => self.symbols.symbol(&mut modes.inter_tx_type_1[square]),
                (true, 12) => self.symbols.symbol(&mut modes.inter_tx_type_2),
                (true, _) => self.symbols.symbol(&mut modes.inter_tx_type_3[square]),
                (false, 7) => {
                    self.symbols.symbol(&mut modes.intra_tx_type_1[square][usize::from(mode)])
                }
                (false, _) => {
                    self.symbols.symbol(&mut modes.intra_tx_type_2[square][usize::from(mode)])
                }
            };
            kind = set[symbol];
        }
        self.set_tx_type((row, column), size, kind);
        if block.lossless {
            return TxType::DctDct;
        }
        kind
    }

    fn set_tx_type(&mut self, (row, column): (usize, usize), size: TxSize, kind: TxType) {
        let (row, column) = (row % 32, column % 32);
        let (rows, columns) = (row..row + size.height4(), column..column + size.width4());
        self.tx_types.fill(rows, columns, kind);
    }

    /// Leaves a value for the blocks below and to the right. There is nothing behind the edge of
    /// the frame.
    fn set_coefficient_contexts(
        &mut self,
        plane: usize,
        (row, column): (usize, usize),
        size: TxSize,
        value: u8,
    ) {
        let (width, height) = (size.width4(), size.height4());
        let above = &mut self.above.coefficients[plane];
        let left = &mut self.left.coefficients[plane];
        let (start_x, start_y) = (column - self.above.start[plane], row - self.left.start[plane]);
        set_few(above, start_x, width, value);
        set_few(left, start_y, height, value);
        let frame_size = &self.frame.header.size;
        let (shift_x, shift_y) = if plane > 0 { (self.shift_x, self.shift_y) } else { (0, 0) };
        let columns = (frame_size.mi_cols >> shift_x) - column;
        if columns < width {
            above[start_x + columns..start_x + width].fill(0);
        }
        let rows = (frame_size.mi_rows >> shift_y) - row;
        if rows < height {
            left[start_y + rows..start_y + height].fill(0);
        }
    }
}

/// Selects the probability that a transform block has no coefficients. `area` is the size of the
/// block in the plane. `above` and `left` are what is there, see [`edge_value`].
#[inline(always)]
fn zero_context(area: BlockSize, plane: usize, size: TxSize, above: u64, left: u64) -> usize {
    if plane > 0 {
        let is_part = area.width() * area.height() > size.width() * size.height();
        return 7 + usize::from(above > 0) + usize::from(left > 0) + if is_part { 3 } else { 0 };
    }
    if area.width() == size.width() && area.height() == size.height() {
        return 0;
    }
    // 0 without coefficients, 1 with small ones, and 2 with larger ones
    let any = |values: u64| usize::from(values & u64::from_ne_bytes([3; 8]) > 0);
    let class = |values: u64| any(values) + any(values >> 2);
    [[1, 2, 3], [2, 4, 5], [3, 5, 6]][class(above)][class(left)]
}

/// Selects the probability that the first coefficient is negative: 1 if it was in most blocks
/// around, 2 if it was positive.
#[inline(always)]
fn sign_context(above: u64, left: u64) -> usize {
    const ONES: u64 = u64::from_ne_bytes([1; 8]);
    let count = |values: u64| (values & (3 * ONES)).wrapping_mul(ONES) >> 56;
    let negative = count(above >> 4) + count(left >> 4);
    let positive = count(above >> 6) + count(left >> 6);
    match positive.cmp(&negative) {
        std::cmp::Ordering::Equal => 0,
        std::cmp::Ordering::Less => 1,
        std::cmp::Ordering::Greater => 2,
    }
}

/// Selects both for the values above and to the left of a transform.
pub(crate) fn contexts(
    area: BlockSize,
    plane: usize,
    size: TxSize,
    above: &[u8],
    left: &[u8],
) -> (usize, usize) {
    let (above, left) = (gather(above), gather(left));
    (zero_context(area, plane, size, above, left), sign_context(above, left))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::tests::Random;
    use crate::simd::with_each_level;
    use crate::tile::scaling::QuantizerMatrix;

    /// Coefficients are the same as those in the specification, which looks at one after the other.
    #[test]
    fn levels_become_coefficients() {
        let mut random = Random::new(2);
        let sizes = [TxSize::T4x4, TxSize::T16x8, TxSize::T8x32, TxSize::T32x32, TxSize::T64x16];
        let mut factors = Factors::default();
        for i in 0..400 {
            let size = sizes[i % sizes.len()];
            let (width, height) = (size.width().min(32), size.height().min(32));
            // With many bits that are set, very large levels get very long.
            let limit = [256, 256, 3][i % 3];
            let data: Vec<u8> = (0..2000).map(|_| random.below(limit) as u8).collect();
            let bit_depth = [8, 10, 12][i / 2 % 3];
            let steps = [0; 2].map(|_| 4 + random.below(21383) as u32);
            let plane = random.below(3);
            let level = [3, 9, 14][plane];
            let matrix = (i % 4 > 0).then(|| {
                let log2 = |length: usize| length.ilog2() as usize;
                QuantizerMatrix::new(level, plane.min(1), log2(width), log2(height))
            });
            let factors = match matrix {
                Some(_) => factors.get(plane, level, size),
                None => Factors::NONE,
            };
            let scaling = Scaling::new(size, bit_depth, steps, factors);
            // Each position can be there only once.
            let mut places: Vec<(usize, usize)> =
                (1..width * height).map(|i| (i / height, i % height)).collect();
            let count = 1 + random.below(places.len().min(1 << (i % 11)));
            for i in 0..count {
                let other = i + random.below(places.len() - i);
                places.swap(i, other);
            }
            let found: Vec<_> =
                places[..count].iter().map(|&place| (place, 1 + random.below(15) as u32)).collect();

            let mut symbols = SymbolDecoder::new(&data, false);
            let mut expected_total = 0;
            let expected: Vec<(usize, i32)> = found
                .iter()
                .rev()
                .map(|&((x, y), mut level)| {
                    let is_negative = symbols.bit();
                    if level == 15 {
                        level = (u64::from(level) + u64::from(symbols.golomb())) as u32 % (1 << 20);
                    }
                    expected_total += level;
                    let factor = matrix.as_ref().map_or(32, |matrix| matrix.get(x, y));
                    let step = (u64::from(steps[1]) * u64::from(factor) + 16) / 32;
                    let product = (u64::from(level) * step % (1 << 24)) as i32;
                    let value = match size.width() * size.height() {
                        ..257 => product,
                        257..1025 => product / 2,
                        _ => product / 4,
                    };
                    let value = if is_negative { -value } else { value };
                    let limit = 1 << (7 + bit_depth);
                    (x * height + y, value.clamp(-limit, limit - 1))
                })
                .collect();

            with_each_level(|| {
                let mut levels = Box::<Levels>::default();
                for (i, &((x, y), level)) in found.iter().enumerate() {
                    levels.levels[x * STRIDE + y] = (level.min(3) << 8 | level) as u16;
                    levels.found[i] = (x * STRIDE + y) as u16;
                }
                let mut reader = SymbolDecoder::new(&data, false);
                let mut output = vec![];
                let total = read_signs(&mut reader, &mut levels, count, &scaling, &mut output);
                let result: Vec<(usize, i32)> = output
                    .iter()
                    .map(|coefficient| (coefficient.position(), coefficient.value()))
                    .collect();
                assert_eq!(result, expected, "{size:?} with {bit_depth} bits");
                assert_eq!(total, expected_total);
                assert_eq!(reader.bits(20), symbols.clone().bits(20), "what follows");
                assert!(levels.levels.iter().all(|&level| level == 0), "ready for the next one");
            });
        }
    }

    /// The contexts are the same as those in the specification, which keeps the sum of the levels
    /// and the sign of the first one for each place.
    #[test]
    fn contexts_match_simple_way() {
        let mut random = Random::new(1);
        let mut found = [0; 13];
        for i in 0..20_000 {
            let mut side = |length: usize| -> Vec<(u32, i32)> {
                let range = 1 + random.below(3);
                (0..length)
                    .map(|_| match random.below(range) {
                        0 => (0, 0),
                        _ => {
                            let first = random.below(3) as i32 - 1;
                            (first.unsigned_abs().max(1) + random.below(6) as u32, first)
                        }
                    })
                    .collect()
            };
            let size = [TxSize::T4x4, TxSize::T8x4, TxSize::T16x16, TxSize::T16x64, TxSize::T64x64];
            let size = size[i % size.len()];
            let area = [BlockSize::B4x4, BlockSize::B16x16, BlockSize::B64x64][i / 8 % 3];
            let plane = i / 4 % 2;
            let (above, left) = (side(size.width4()), side(size.height4()));

            let largest = |side: &[(u32, i32)]| side.iter().map(|&(total, _)| total).max().unwrap();
            let (a, b) = (largest(&above), largest(&left));
            let zero = if plane > 0 {
                let is_part = area.width() * area.height() > size.width() * size.height();
                7 + usize::from(a > 0) + usize::from(b > 0) + if is_part { 3 } else { 0 }
            } else if (area.width(), area.height()) == (size.width(), size.height()) {
                0
            } else {
                match (a.min(b), a.max(b)) {
                    (0, 0) => 1,
                    (0, most) => 2 + usize::from(most > 3),
                    (_, ..=3) => 4,
                    (..=3, _) => 5,
                    _ => 6,
                }
            };
            let sum: i32 = above.iter().chain(&left).map(|&(_, first)| first.signum()).sum();
            let sign = match sum {
                0 => 0,
                ..0 => 1,
                _ => 2,
            };

            let values = |side: &[(u32, i32)]| -> Vec<u8> {
                side.iter().map(|&(total, first)| edge_value(total, first)).collect()
            };
            let result = contexts(area, plane, size, &values(&above), &values(&left));
            assert_eq!(result, (zero, sign), "{size:?} in {area:?}: {above:?} {left:?}");
            found[zero] += 1;
        }
        assert!(found.iter().all(|&count| count > 50), "{found:?}");
    }
}
