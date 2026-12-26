//! Writing transform coefficients.

use super::costs::size_context;
use super::plan::PlannedBlock;
use super::symbol::SymbolSink;
use crate::block::TxSize;
use crate::cdf::Cdfs;
use crate::tile::coefficients::{mode_for_type, scan_for, type_set, Class, Levels, BORDER};
use crate::transform::TxType;
use std::cmp::Ordering;

/// The order of the coefficients of a transform.
#[derive(Clone, Copy)]
pub(super) struct Order {
    pub class: Class,
    scan: &'static [u16],
    /// The width compared to the height. Half of the coefficients of 64x32 samples are not written,
    /// so this can be different for the numbers below.
    pub shape: Ordering,
    width_log2: usize,
    height_log2: usize,
}

impl Place {
    /// A place of a transform of both rows and columns, without the context for the level up to 3.
    pub fn new(x: usize, y: usize) -> Self {
        Place { x, y, base: 0, range: if x < 2 && y < 2 { 7 } else { 14 } }
    }
}

/// Where a coefficient is.
#[derive(Clone, Copy)]
pub(super) struct Place {
    pub x: usize,
    pub y: usize,
    /// What the place adds to the context for the level up to 3.
    base: usize,
    /// The same for the part above it.
    range: usize,
}

impl Order {
    pub fn new(size: TxSize, kind: TxType) -> Self {
        Order {
            class: Class::new(kind),
            scan: scan_for(size),
            shape: size.width().cmp(&size.height()),
            width_log2: size.width_log2().min(5),
            height_log2: size.height_log2().min(5),
        }
    }

    /// The same order. If `class` is a constant, the compiler can make faster code for it.
    #[inline(always)]
    pub fn with_class(self, class: Class) -> Self {
        Order { class, ..self }
    }

    /// The number of coefficients that can be written.
    pub fn area_log2(&self) -> usize {
        self.width_log2 + self.height_log2
    }

    #[inline(always)]
    pub fn place(&self, i: usize) -> Place {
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

    /// The index of a place in a list of coefficients, which are stored column after column.
    #[inline(always)]
    pub fn index(&self, place: Place) -> usize {
        (place.x << self.height_log2) + place.y
    }

    /// The column and row of an index.
    #[inline(always)]
    pub fn position(&self, index: usize) -> (usize, usize) {
        (index >> self.height_log2, index & ((1 << self.height_log2) - 1))
    }

    /// The same for a number in the order of the scan.
    #[inline(always)]
    pub fn index_of(&self, i: usize) -> usize {
        match self.class {
            Class::Both => usize::from(self.scan[i]) & 1023,
            Class::Rows => i,
            Class::Columns => self.index(self.place(i)),
        }
    }

    /// The index of a place in `Levels`.
    #[inline(always)]
    pub fn level_index(&self, place: Place) -> usize {
        place.x * self.stride() + place.y
    }

    /// The number of columns and rows.
    pub fn size(&self) -> (usize, usize) {
        (1 << self.width_log2, 1 << self.height_log2)
    }

    /// Takes the first levels from a list that has 32 places for each diagonal, and gives them the
    /// signs of the coefficients.
    pub fn read_diagonals<'a>(
        &self,
        levels: &'a [i32],
        coefficients: &'a [f32],
        count: usize,
    ) -> impl Iterator<Item = i32> + 'a {
        let is_tall = self.shape.is_lt();
        let height_log2 = self.height_log2;
        self.scan[..count].iter().map(move |&entry| {
            let index = usize::from(entry) & 1023;
            let (x, y) = (index >> height_log2, index & ((1 << height_log2) - 1));
            let level = levels[(x + y) * 32 + if is_tall { x } else { y }];
            if coefficients[index] < 0.0 {
                -level
            } else {
                level
            }
        })
    }

    fn stride(&self) -> usize {
        (1 << self.height_log2) + BORDER
    }

    /// Selects probabilities for a level that is not the last one: for the part up to 3, and for
    /// the part above it.
    #[inline(always)]
    pub fn contexts(&self, i: usize, place: Place, levels: &Levels) -> (usize, usize) {
        let (near, all) = levels.around(self.level_index(place), self.stride(), self.class);
        let base = match self.class {
            Class::Both if i == 0 => 0,
            _ => ((all + 1) >> 1).min(4) + place.base,
        };
        (base, ((near + 1) >> 1).min(6) + if i == 0 { 0 } else { place.range })
    }

    /// The same for the last level. All others count as zero.
    #[inline(always)]
    pub fn last_contexts(&self, i: usize, place: Place) -> (usize, usize) {
        match i {
            0 => (0, 0),
            _ => (self.last_context(i), place.range),
        }
    }

    /// The context for the part of the last level up to 3. `i` is not 0.
    #[inline(always)]
    pub fn last_context(&self, i: usize) -> usize {
        let area = 1 << self.area_log2();
        1 + usize::from(i > area / 8) + usize::from(i > area / 4)
    }
}

/// What selects the probabilities for the type of a luma transform.
#[derive(Clone, Copy)]
pub(super) enum TypeContext {
    /// The mode of a block that is predicted from the samples around it.
    Intra(u8),
    Inter,
}

impl TypeContext {
    /// How many there are.
    pub const COUNT: usize = 14;

    pub fn new(block: &PlannedBlock) -> Self {
        match block.inter {
            Some(_) => TypeContext::Inter,
            None => TypeContext::Intra(mode_for_type(block.luma.mode, block.luma.filter)),
        }
    }

    /// All contexts, one after the other.
    pub fn all() -> impl Iterator<Item = Self> {
        (0..13).map(TypeContext::Intra).chain([TypeContext::Inter])
    }

    /// The position in this list.
    pub fn index(self) -> usize {
        match self {
            TypeContext::Intra(mode) => usize::from(mode),
            TypeContext::Inter => 13,
        }
    }

    /// The types that luma transforms of a size can have.
    pub fn types(self, size: TxSize) -> &'static [TxType] {
        type_set(size, matches!(self, TypeContext::Inter), false)
    }
}

/// What the levels of a transform are written with.
pub(super) struct CoefficientWriter<'a, S> {
    pub symbols: &'a mut S,
    pub cdfs: &'a mut Cdfs,
    /// Room for levels. All are zero between two transforms.
    pub levels: &'a mut Levels,
}

impl<S: SymbolSink> CoefficientWriter<'_, S> {
    /// Writes the levels of a transform, which are given up to the last one that is not zero.
    /// `types` is for the type of luma transforms. Returns what the transform leaves behind for the
    /// next ones.
    pub fn write(
        &mut self,
        size: TxSize,
        kind: TxType,
        levels: &[i32],
        types: Option<TypeContext>,
        (zero_context, sign_context): (usize, usize),
    ) -> u8 {
        let size_context = size_context(size);
        let is_chroma = usize::from(types.is_none());
        let all_zero = &mut self.cdfs.coeffs.all_zero[size_context][zero_context];
        self.symbols.flag(levels.is_empty(), all_zero);
        if levels.is_empty() {
            return 0;
        }
        if let Some(context) = types {
            write_tx_type(self.symbols, self.cdfs, size, kind, context);
        }
        let order = Order::new(size, kind);
        self.write_count(levels.len(), size_context, is_chroma, &order);
        self.write_sizes(levels, size_context, is_chroma, &order);

        // Signs and very large levels follow in the opposite order.
        for (i, &level) in levels.iter().enumerate() {
            self.levels.set(order.level_index(order.place(i)), 0);
            if level == 0 {
                continue;
            }
            if i == 0 {
                let cdf = &mut self.cdfs.coeffs.dc_sign[is_chroma][sign_context];
                self.symbols.flag(level < 0, cdf);
            } else {
                self.symbols.bit(level < 0);
            }
            if level.unsigned_abs() >= 15 {
                self.symbols.golomb(level.unsigned_abs() - 15);
            }
        }
        summary(levels)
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

    /// Writes the levels without their signs, up to 15 and from the last one to the first.
    fn write_sizes(
        &mut self,
        levels: &[i32],
        size_context: usize,
        is_chroma: usize,
        order: &Order,
    ) {
        let coeffs = &mut self.cdfs.coeffs;
        let ranges = &mut coeffs.coeff_br[size_context.min(3)][is_chroma];
        let last = levels.len() - 1;
        for (i, level) in levels.iter().enumerate().rev() {
            let level = level.unsigned_abs().min(15) as usize;
            let place = order.place(i);
            let range_context = if i == last {
                // The last coefficient cannot be zero, so it has its own probabilities.
                let (context, range_context) = order.last_contexts(i, place);
                let cdf = &mut coeffs.coeff_base_eob[size_context][is_chroma][context];
                self.symbols.symbol(level.min(3) - 1, cdf);
                range_context
            } else {
                let (context, range_context) = order.contexts(i, place, self.levels);
                let cdf = &mut coeffs.coeff_base[size_context][is_chroma][context];
                self.symbols.symbol(level.min(3), cdf);
                range_context
            };
            if level > 0 {
                self.levels.set(order.level_index(place), level);
            }
            // Up to four steps of up to 3 for the part above 3
            let mut rest = level.saturating_sub(3);
            for _ in 0..if level >= 3 { 4 } else { 0 } {
                let part = rest.min(3);
                self.symbols.symbol(part, &mut ranges[range_context]);
                rest -= part;
                if part < 3 {
                    break;
                }
            }
        }
    }
}

/// Writes which transform a luma block uses, if there is a choice.
fn write_tx_type(
    symbols: &mut impl SymbolSink,
    cdfs: &mut Cdfs,
    size: TxSize,
    kind: TxType,
    context: TypeContext,
) {
    if let Some(cdf) = tx_type_cdf(cdfs, size, context) {
        let types = context.types(size);
        let number = types.iter().position(|&other| other == kind).unwrap_or(0);
        symbols.symbol(number, cdf);
    }
}

/// The probabilities of all types of luma transforms with a certain size, if there is a choice.
pub(super) fn tx_type_cdf(
    cdfs: &mut Cdfs,
    size: TxSize,
    context: TypeContext,
) -> Option<&mut [u16]> {
    let square = size.shorter();
    let modes = &mut cdfs.modes;
    Some(match (context, context.types(size).len()) {
        (_, 1) => return None,
        (TypeContext::Intra(mode), 7) => &mut modes.intra_tx_type_1[square][usize::from(mode)],
        (TypeContext::Intra(mode), _) => &mut modes.intra_tx_type_2[square][usize::from(mode)],
        (TypeContext::Inter, 16) => &mut modes.inter_tx_type_1[square],
        (TypeContext::Inter, 12) => &mut modes.inter_tx_type_2,
        (TypeContext::Inter, _) => &mut modes.inter_tx_type_3[square],
    })
}

/// What a transform with some levels leaves behind for the next ones: the sum of the levels in
/// bits 0 to 5 (at most 63). Bits 6 and 7 are 1 if the first level is negative, and 2 if it is
/// positive.
pub(super) fn summary(levels: &[i32]) -> u8 {
    let total = levels.iter().fold(0u32, |sum, level| sum.saturating_add(level.unsigned_abs()));
    let sign = match levels.first() {
        Some(1..) => 2,
        Some(0) | None => 0,
        Some(_) => 1,
    };
    total.min(63) as u8 | sign << 6
}
