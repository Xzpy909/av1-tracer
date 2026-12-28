//! Reading transform coefficients.

use super::plan::Coefficient;
use super::{Block, Tile};
use crate::block::{flag, mode, BlockSize, TxSize};
use crate::simd::{dispatch, Simd};
use crate::symbol::SymbolDecoder;
use crate::tables::qmatrix;
use crate::transform::TxType;

/// How the coefficients of a block depend on each other.
#[derive(Clone, Copy, PartialEq, Eq)]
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

static SCAN_4X4: [u16; 16] = scan(4, 4, 0);
static SCAN_4X8: [u16; 32] = scan(4, 8, -1);
static SCAN_8X4: [u16; 32] = scan(8, 4, 1);
static SCAN_8X8: [u16; 64] = scan(8, 8, 0);
static SCAN_4X16: [u16; 64] = scan(4, 16, -1);
static SCAN_16X4: [u16; 64] = scan(16, 4, 1);
static SCAN_8X16: [u16; 128] = scan(8, 16, -1);
static SCAN_16X8: [u16; 128] = scan(16, 8, 1);
static SCAN_16X16: [u16; 256] = scan(16, 16, 0);
static SCAN_8X32: [u16; 256] = scan(8, 32, -1);
static SCAN_32X8: [u16; 256] = scan(32, 8, 1);
static SCAN_16X32: [u16; 512] = scan(16, 32, -1);
static SCAN_32X16: [u16; 512] = scan(32, 16, 1);
static SCAN_32X32: [u16; 1024] = scan(32, 32, 0);
static SCAN_32X64: [u16; 1024] = scan(32, 32, -1);
static SCAN_64X32: [u16; 1024] = scan(32, 32, 1);

pub(crate) fn scan_for(size: TxSize) -> &'static [u16] {
    match size {
        TxSize::T4x4 => &SCAN_4X4,
        TxSize::T4x8 => &SCAN_4X8,
        TxSize::T8x4 => &SCAN_8X4,
        TxSize::T8x8 => &SCAN_8X8,
        TxSize::T4x16 => &SCAN_4X16,
        TxSize::T16x4 => &SCAN_16X4,
        TxSize::T8x16 => &SCAN_8X16,
        TxSize::T16x8 => &SCAN_16X8,
        TxSize::T16x16 => &SCAN_16X16,
        TxSize::T8x32 => &SCAN_8X32,
        TxSize::T32x8 => &SCAN_32X8,
        TxSize::T16x32 | TxSize::T16x64 => &SCAN_16X32,
        TxSize::T32x16 | TxSize::T64x16 => &SCAN_32X16,
        TxSize::T32x32 | TxSize::T64x64 => &SCAN_32X32,
        TxSize::T32x64 => &SCAN_32X64,
        TxSize::T64x32 => &SCAN_64X32,
    }
}

/// Room for the levels of 32x32 coefficients, with a border so that neighbors can be looked up
/// without checks. It is larger than needed, because a power of two makes the access faster.
///
/// The lower byte of an entry is the level, up to 15. The upper byte is the level up to 3.
pub(crate) struct Levels([u16; 2048]);

impl Default for Levels {
    fn default() -> Self {
        Levels([0; 2048])
    }
}

/// Columns are this much further apart than they are high.
pub(crate) const BORDER: usize = 4;

impl Levels {
    #[inline(always)]
    pub fn get(&self, index: usize) -> u16 {
        self.0[index % 2048]
    }

    #[inline(always)]
    pub fn set(&mut self, index: usize, level: usize) {
        self.0[index % 2048] = (level | level.min(3) << 8) as u16;
    }

    /// Adds up the levels of the neighbors that select probabilities. The first sum is for the
    /// part of a level above 3, the second for the part up to 3.
    #[inline(always)]
    pub fn around(&self, index: usize, stride: usize, class: Class) -> (usize, usize) {
        let get = |down: usize, right: usize| usize::from(self.get(index + down + right * stride));
        let near = get(0, 1) + get(1, 0);
        let (near, far) = match class {
            Class::Both => (near + get(1, 1), get(0, 2) + get(2, 0)),
            Class::Rows => (near + get(0, 2), get(0, 3) + get(0, 4)),
            Class::Columns => (near + get(2, 0), get(3, 0) + get(4, 0)),
        };
        (near & 255, (near + far) >> 8)
    }
}

/// The coefficients of a block that are not zero, beginning with the last one.
pub(super) struct Found {
    /// The place in the scan order, the column, the row, and the level.
    list: [(u16, u8, u8, u16); 1024],
    count: usize,
}

impl Default for Found {
    fn default() -> Self {
        Found { list: [(0, 0, 0, 0); 1024], count: 0 }
    }
}

impl Found {
    /// Adds a coefficient. If the level is zero, the next one replaces it, which is faster than
    /// an `if`.
    #[inline(always)]
    fn add(&mut self, i: usize, x: usize, y: usize, level: usize) {
        self.list[self.count % 1024] = (i as u16, x as u8, y as u8, level as u16);
        self.count += usize::from(level > 0);
    }
}

/// What has to be known to read the levels of a block.
struct LevelReader<'a, 'b> {
    symbols: &'a mut SymbolDecoder<'b>,
    base: &'a mut [[u16; 5]; 42],
    range: &'a mut [[u16; 5]; 21],
    levels: &'a mut Levels,
    found: &'a mut Found,
    width_log2: usize,
    height_log2: usize,
}

dispatch! {
    /// Reads the levels of all coefficients before the last one.
    fn read_levels(
        reader: &mut LevelReader,
        class: Class,
        scan: &[u16],
        count: usize,
    ) = read_levels_with;
}

#[inline(always)]
fn read_levels_with<S: Simd>(
    _: S,
    reader: &mut LevelReader,
    class: Class,
    scan: &[u16],
    count: usize,
) {
    match class {
        Class::Both => reader.read(Class::Both, scan, count),
        Class::Rows => reader.read(Class::Rows, scan, count),
        Class::Columns => reader.read(Class::Columns, scan, count),
    }
}

impl LevelReader<'_, '_> {
    /// Reads the levels of all coefficients before the last one, from the end to the start.
    #[inline(always)]
    fn read(&mut self, class: Class, scan: &[u16], count: usize) {
        let stride = (1 << self.height_log2) + BORDER;
        // The compiler keeps a copy in registers.
        let mut symbols = self.symbols.clone();
        for i in (0..count).rev() {
            let (x, y, base_offset, range_offset);
            match class {
                Class::Both => {
                    let entry = usize::from(scan[i]);
                    x = (entry & 1023) >> self.height_log2;
                    y = entry & ((1 << self.height_log2) - 1);
                    base_offset = entry >> 10 & 31;
                    range_offset = if entry >> 15 == 0 { 7 } else { 14 };
                }
                Class::Rows => {
                    x = i >> self.height_log2;
                    y = i & ((1 << self.height_log2) - 1);
                    base_offset = 26 + 5 * x.min(2);
                    range_offset = if x == 0 { 7 } else { 14 };
                }
                Class::Columns => {
                    x = i & ((1 << self.width_log2) - 1);
                    y = i >> self.width_log2;
                    base_offset = 26 + 5 * y.min(2);
                    range_offset = if y == 0 { 7 } else { 14 };
                }
            }
            let index = x * stride + y;
            let (near, all) = self.levels.around(index, stride, class);
            let context = match class {
                Class::Both if i == 0 => 0,
                _ => ((all + 1) >> 1).min(4) + base_offset,
            };
            let mut level = symbols.symbol(&mut self.base[context]);
            if level == 3 {
                let context = ((near + 1) >> 1).min(6) + if i == 0 { 0 } else { range_offset };
                level += read_range(&mut symbols, &mut self.range[context]);
            }
            self.levels.set(index, level);
            self.found.add(i, x, y, level);
        }
        *self.symbols = symbols;
    }
}

/// Reads by how much a level is above 3, up to 12.
#[inline(always)]
fn read_range(symbols: &mut SymbolDecoder, cdf: &mut [u16; 5]) -> usize {
    let mut total = 0;
    for _ in 0..4 {
        let part = symbols.symbol(cdf);
        total += part;
        if part < 3 {
            break;
        }
    }
    total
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
        let above = &self.above.coefficients[plane][above][..width4];
        let left = &self.left.coefficients[plane][left][..height4];
        let area = if plane == 0 { block.info.size } else { block.uv_size };
        let context = zero_context(area, plane, size, above, left);
        let sign_context = sign_context(above, left);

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
        let scan = scan_for(size);
        let area = 1 << (width_log2 + height_log2);
        let position = |i: usize| match class {
            Class::Both => {
                let position = usize::from(scan[i] & 1023);
                (position >> height_log2, position & ((1 << height_log2) - 1))
            }
            Class::Rows => (i >> height_log2, i & ((1 << height_log2) - 1)),
            Class::Columns => (i & ((1 << width_log2) - 1), i >> width_log2),
        };
        let coeffs = &mut self.cdfs.coeffs;
        let mut reader = LevelReader {
            symbols: &mut self.symbols,
            base: &mut coeffs.coeff_base[size_context][is_chroma],
            range: &mut coeffs.coeff_br[size_context.min(3)][is_chroma],
            levels: &mut self.levels,
            found: &mut self.found,
            width_log2,
            height_log2,
        };
        let context = match last {
            0 => 0,
            _ if last <= area / 8 => 1,
            _ if last <= area / 4 => 2,
            _ => 3,
        };
        let cdf = &mut coeffs.coeff_base_eob[size_context][is_chroma][context];
        let mut level = reader.symbols.symbol(cdf) + 1;
        let (x, y) = position(last);
        if level == 3 {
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
            level += read_range(reader.symbols, &mut reader.range[context]);
        }
        let stride = (1 << height_log2) + BORDER;
        reader.levels.set(x * stride + y, level);
        reader.found.count = 0;
        reader.found.add(last, x, y, level);
        read_levels(&mut reader, class, scan, last);

        let (columns, rows) = match class {
            Class::Both => ((x + y + 1).min(1 << width_log2), (x + y + 1).min(1 << height_log2)),
            Class::Rows => (x + 1, if x == 0 { count } else { 1 << height_log2 }),
            Class::Columns => (if y == 0 { count } else { 1 << width_log2 }, y + 1),
        };

        // Signs and very large levels follow in the opposite order.
        let steps = block.steps[plane];
        let matrix = match block.matrix_levels[plane] {
            level if level < 15 && (kind as u8) < TxType::Identity as u8 => {
                Some(QuantizerMatrix::new(level, is_chroma, width_log2, height_log2))
            }
            _ => None,
        };
        let step_shift = match size.width_log2() + size.height_log2() {
            0..=8 => 0,
            9 | 10 => 1,
            _ => 2,
        };
        let limit = 1i32 << (7 + self.frame.sequence.info.bit_depth);
        let first = self.plan.coefficients.len();
        let mut total = 0;
        let mut dc_category = 0;
        for &(i, x, y, level) in self.found.list[..self.found.count].iter().rev() {
            let (x, y) = (usize::from(x), usize::from(y));
            let mut level = u32::from(level);
            let negative = if i == 0 {
                let negative = self.symbols.flag(&mut coeffs.dc_sign[is_chroma][sign_context]);
                dc_category = if negative { 1 } else { 2 };
                negative
            } else {
                self.symbols.bit()
            };
            if level == 15 {
                level = level.wrapping_add(self.symbols.golomb()) & 0xFFFFF;
            }
            total += level;
            let mut step = steps[usize::from(i > 0)];
            if let Some(matrix) = &matrix {
                step = (step * matrix.get(x, y) + 16) >> 5;
            }
            let value = (level.wrapping_mul(step) & 0xFFFFFF) >> step_shift;
            let value = if negative { -(value as i32) } else { value as i32 };
            let value = value.clamp(-limit, limit - 1);
            self.plan.coefficients.push(Coefficient::new((x << height_log2) + y, value));
        }
        for column in 0..columns {
            self.levels.0[column * stride..][..rows].fill(0);
        }
        let context = total.min(63) as u8 | dc_category << 6;
        self.set_coefficient_contexts(plane, (row, column), size, context);
        Some(Coded { kind, columns, rows, count: self.plan.coefficients.len() - first })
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
                self.tx_types[row % 32][column % 32]
            } else {
                type_for_mode(block.info.uv_mode())
            };
            return if set.contains(&kind) { kind } else { TxType::DctDct };
        }
        let mut kind = TxType::DctDct;
        if set.len() > 1 && block.has_quantizer {
            let modes = &mut self.cdfs.modes;
            let square = size.shorter();
            let mode = mode_for_type(block.info.mode, block.filter_intra);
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
        for types in &mut self.tx_types[row % 32..][..size.height4()] {
            types[column % 32..][..size.width4()].fill(kind);
        }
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
        let frame_size = &self.frame.header.size;
        let (shift_x, shift_y) = if plane > 0 { (self.shift_x, self.shift_y) } else { (0, 0) };
        let width = size.width4();
        let inside = ((frame_size.mi_cols >> shift_x) - column).min(width);
        let index = self.above.index(plane, column);
        let above = &mut self.above.coefficients[plane][index..][..width];
        above[..inside].fill(value);
        above[inside..].fill(0);
        let height = size.height4();
        let inside = ((frame_size.mi_rows >> shift_y) - row).min(height);
        let index = self.left.index(plane, row);
        let left = &mut self.left.coefficients[plane][index..][..height];
        left[..inside].fill(value);
        left[inside..].fill(0);
    }
}

/// Selects the probability that a transform block has no coefficients. `area` is the size of the
/// block in the plane.
pub(crate) fn zero_context(
    area: BlockSize,
    plane: usize,
    size: TxSize,
    above: &[u8],
    left: &[u8],
) -> usize {
    if plane > 0 {
        let is_part = area.width() * area.height() > size.width() * size.height();
        let any = |values: &[u8]| usize::from(values.iter().any(|&v| v != 0));
        return 7 + any(above) + any(left) + if is_part { 3 } else { 0 };
    }
    if area.width() == size.width() && area.height() == size.height() {
        return 0;
    }
    // 0 without coefficients, 1 with small ones, and 2 with larger ones
    let class = |values: &[u8]| {
        let max = values.iter().map(|v| v & 63).max().unwrap_or(0);
        usize::from(max > 0) + usize::from(max > 3)
    };
    let (above, left) = (class(above), class(left));
    [[1, 2, 3], [2, 4, 5], [3, 5, 6]][above][left]
}

/// Selects the probability that the first coefficient is negative: 1 if it was in most blocks
/// around, 2 if it was positive.
pub(crate) fn sign_context(above: &[u8], left: &[u8]) -> usize {
    let sum: i32 = above
        .iter()
        .chain(left)
        .map(|v| match v >> 6 {
            1 => -1,
            2 => 1,
            _ => 0,
        })
        .sum();
    match sum {
        0 => 0,
        ..0 => 1,
        _ => 2,
    }
}

/// Factors for the steps of each coefficient, in units of 1/32.
pub(crate) struct QuantizerMatrix {
    level: usize,
    plane: usize,
    /// A position in the block is shifted by the first number, and the second is added. The
    /// result is the position in the stored matrix.
    x: (usize, usize),
    y: (usize, usize),
    shape: std::cmp::Ordering,
}

impl QuantizerMatrix {
    /// The matrix for a block whose sides are at most 32. It has every second, fourth or eighth
    /// value of the stored matrix with the same shape.
    pub fn new(level: u8, plane: usize, width_log2: usize, height_log2: usize) -> Self {
        let shape = width_log2.cmp(&height_log2);
        let (full_width, full_height) = match shape {
            std::cmp::Ordering::Less => (4, 5),
            std::cmp::Ordering::Equal => (5, 5),
            std::cmp::Ordering::Greater => (5, 4),
        };
        let position = |shift: usize| (shift, ((1 << shift) >> 1usize).max(1) - 1);
        QuantizerMatrix {
            level: usize::from(level),
            plane,
            x: position(full_width - width_log2),
            y: position(full_height - height_log2),
            shape,
        }
    }

    #[inline]
    pub fn get(&self, x: usize, y: usize) -> u32 {
        let x = (x << self.x.0) + self.x.1;
        let y = (y << self.y.0) + self.y.1;
        let factor = match self.shape {
            std::cmp::Ordering::Less => qmatrix::WIDE[self.level][self.plane][x * 32 + y],
            std::cmp::Ordering::Equal => {
                let (small, large) = (x.min(y), x.max(y));
                qmatrix::SQUARE[self.level][self.plane][large * (large + 1) / 2 + small]
            }
            std::cmp::Ordering::Greater => qmatrix::WIDE[self.level][self.plane][y * 32 + x],
        };
        u32::from(factor)
    }
}
