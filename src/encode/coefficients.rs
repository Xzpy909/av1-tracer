//! Writing transform coefficients.

use super::symbol::SymbolEncoder;
use crate::block::{BlockSize, TxSize};
use crate::cdf::Cdfs;
use crate::tile::coefficients::{
    scan_for, sign_context, type_set, zero_context, Class, Levels, BORDER,
};
use crate::transform::TxType;

/// The quantized coefficients of a transform block.
pub(super) struct QuantizedBlock {
    pub size: TxSize,
    pub kind: TxType,
    /// Column after column, like the coefficients.
    pub levels: Box<[i32; 32 * 32]>,
    /// How many there are, counted to the last one that is not zero.
    pub count: usize,
}

impl Default for QuantizedBlock {
    fn default() -> Self {
        QuantizedBlock {
            size: TxSize::T4x4,
            kind: TxType::DctDct,
            levels: Box::new([0; 32 * 32]),
            count: 0,
        }
    }
}

/// The order of the coefficients in a block.
struct Order {
    class: Class,
    scan: &'static [u16],
    width_log2: usize,
    height_log2: usize,
}

/// Where a coefficient is.
struct Place {
    x: usize,
    y: usize,
    /// What the place adds to the context for the level up to 3.
    base: usize,
    /// The same for the part above it.
    range: usize,
}

impl Order {
    fn new(size: TxSize, kind: TxType) -> Self {
        Order {
            class: Class::new(kind),
            scan: scan_for(size),
            width_log2: size.width_log2().min(5),
            height_log2: size.height_log2().min(5),
        }
    }

    /// The number of coefficients that can be written.
    fn area_log2(&self) -> usize {
        self.width_log2 + self.height_log2
    }

    fn place(&self, i: usize) -> Place {
        let range = |is_near: bool| if is_near { 7 } else { 14 };
        match self.class {
            Class::Both => {
                let entry = usize::from(self.scan[i]);
                Place {
                    x: (entry & 1023) >> self.height_log2,
                    y: entry & ((1 << self.height_log2) - 1),
                    base: entry >> 10 & 31,
                    range: range(entry >> 15 == 0),
                }
            }
            Class::Rows => {
                let x = i >> self.height_log2;
                let y = i & ((1 << self.height_log2) - 1);
                Place { x, y, base: 26 + 5 * x.min(2), range: range(x == 0) }
            }
            Class::Columns => {
                let x = i & ((1 << self.width_log2) - 1);
                let y = i >> self.width_log2;
                Place { x, y, base: 26 + 5 * y.min(2), range: range(y == 0) }
            }
        }
    }
}

impl QuantizedBlock {
    /// Counts the coefficients after `levels` has changed. Gives the number of columns and rows
    /// that have some.
    pub fn count_levels(&mut self) -> (usize, usize) {
        let order = Order::new(self.size, self.kind);
        let (mut columns, mut rows) = (0, 0);
        self.count = 0;
        for i in 0..1 << order.area_log2() {
            let Place { x, y, .. } = order.place(i);
            if self.levels[(x << order.height_log2) + y] != 0 {
                self.count = i + 1;
                (columns, rows) = (columns.max(x + 1), rows.max(y + 1));
            }
        }
        (columns, rows)
    }
}

/// What the levels of a transform block are written with.
pub(super) struct CoefficientWriter<'a> {
    pub symbols: &'a mut SymbolEncoder,
    pub cdfs: &'a mut Cdfs,
    /// Room for levels. All are zero between two blocks.
    pub levels: &'a mut Levels,
}

impl CoefficientWriter<'_> {
    /// Writes the coefficients of a transform block that is a part of the area of a block.
    /// `above` and `left` are what the blocks there leave behind. Returns the same for this one.
    pub fn write(
        &mut self,
        block: &QuantizedBlock,
        area: BlockSize,
        plane: usize,
        luma_mode: u8,
        (above, left): (&[u8], &[u8]),
    ) -> u8 {
        let QuantizedBlock { size, kind, count, .. } = *block;
        let size_context = (size.shorter() + size.longer()).div_ceil(2);
        let is_chroma = usize::from(plane > 0);
        let context = zero_context(area, plane, size, above, left);
        let all_zero = &mut self.cdfs.coeffs.all_zero[size_context][context];
        self.symbols.flag(count == 0, all_zero);
        if count == 0 {
            return 0;
        }
        if plane == 0 {
            self.write_tx_type(size, kind, luma_mode);
        }
        let order = Order::new(size, kind);
        self.write_count(count, size_context, is_chroma, &order);

        let stride = (1 << order.height_log2) + BORDER;
        let level_at = |place: &Place| block.levels[(place.x << order.height_log2) + place.y];
        for i in 0..count {
            let place = order.place(i);
            let level = level_at(&place).unsigned_abs().min(15) as usize;
            self.levels.set(place.x * stride + place.y, level);
        }
        self.write_levels(count, size_context, is_chroma, &order);

        // Signs and very large levels follow in the opposite order.
        let mut total = 0;
        let mut dc_category = 0;
        for i in 0..count {
            let place = order.place(i);
            self.levels.set(place.x * stride + place.y, 0);
            let level = level_at(&place);
            if level == 0 {
                continue;
            }
            if i == 0 {
                let context = sign_context(above, left);
                self.symbols.flag(level < 0, &mut self.cdfs.coeffs.dc_sign[is_chroma][context]);
                dc_category = if level < 0 { 1 } else { 2 };
            } else {
                self.symbols.bit(level < 0);
            }
            let level = level.unsigned_abs();
            if level >= 15 {
                self.symbols.golomb(level - 15);
            }
            total += level;
        }
        total.min(63) as u8 | dc_category << 6
    }

    /// Writes which transform a luma block uses, if there is a choice.
    fn write_tx_type(&mut self, size: TxSize, kind: TxType, mode: u8) {
        let set = type_set(size, false, false);
        let modes = &mut self.cdfs.modes;
        let (square, mode) = (size.shorter(), usize::from(mode));
        let cdf: &mut [u16] = match set.len() {
            1 => return,
            7 => &mut modes.intra_tx_type_1[square][mode],
            _ => &mut modes.intra_tx_type_2[square][mode],
        };
        let number = set.iter().position(|&other| other == kind).unwrap_or(0);
        self.symbols.symbol(number, cdf);
    }

    /// Writes how many coefficients there are.
    fn write_count(&mut self, count: usize, size_context: usize, is_chroma: usize, order: &Order) {
        let coeffs = &mut self.cdfs.coeffs;
        let context = usize::from(order.class != Class::Both);
        let cdf: &mut [u16] = match order.area_log2() {
            4 => &mut coeffs.eob_pt_16[is_chroma][context],
            5 => &mut coeffs.eob_pt_32[is_chroma][context],
            6 => &mut coeffs.eob_pt_64[is_chroma][context],
            7 => &mut coeffs.eob_pt_128[is_chroma][context],
            8 => &mut coeffs.eob_pt_256[is_chroma][context],
            9 => &mut coeffs.eob_pt_512[is_chroma],
            _ => &mut coeffs.eob_pt_1024[is_chroma],
        };
        if count <= 2 {
            self.symbols.symbol(count - 1, cdf);
            return;
        }
        // The rest needs this many bits. The first of them has its own probabilities.
        let bits = (count - 1).ilog2();
        self.symbols.symbol(bits as usize + 1, cdf);
        let high = (count - 1) >> (bits - 1) & 1 == 1;
        let cdf = &mut coeffs.eob_extra[size_context][is_chroma][bits as usize - 1];
        self.symbols.flag(high, cdf);
        let low = (count - 1) & ((1 << (bits - 1)) - 1);
        self.symbols.bits(low as u32, bits - 1);
    }

    /// Writes the levels up to 15 from the last one to the first.
    fn write_levels(&mut self, count: usize, size_context: usize, is_chroma: usize, order: &Order) {
        let coeffs = &mut self.cdfs.coeffs;
        let range_cdfs = &mut coeffs.coeff_br[size_context.min(3)][is_chroma];
        let area = 1 << order.area_log2();
        let stride = (1 << order.height_log2) + BORDER;
        let last = count - 1;
        for i in (0..count).rev() {
            let place = order.place(i);
            let index = place.x * stride + place.y;
            let level = usize::from(self.levels.get(index) & 255);
            let (near, all) = self.levels.around(index, stride, order.class);
            let mut range_context = if i == 0 { 0 } else { place.range };
            if i == last {
                // The last coefficient cannot be zero, so it has its own probabilities.
                let context = match last {
                    0 => 0,
                    _ if last <= area / 8 => 1,
                    _ if last <= area / 4 => 2,
                    _ => 3,
                };
                let cdf = &mut coeffs.coeff_base_eob[size_context][is_chroma][context];
                self.symbols.symbol(level.min(3) - 1, cdf);
            } else {
                let context = match order.class {
                    Class::Both if i == 0 => 0,
                    _ => ((all + 1) >> 1).min(4) + place.base,
                };
                let cdf = &mut coeffs.coeff_base[size_context][is_chroma][context];
                self.symbols.symbol(level.min(3), cdf);
                range_context += ((near + 1) >> 1).min(6);
            }
            // Up to four steps of up to 3 for the part above 3
            let mut rest = level.saturating_sub(3);
            for _ in 0..if level >= 3 { 4 } else { 0 } {
                let part = rest.min(3);
                self.symbols.symbol(part, &mut range_cdfs[range_context]);
                rest -= part;
                if part < 3 {
                    break;
                }
            }
        }
    }
}
