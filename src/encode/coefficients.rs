//! Writing transform coefficients.

use super::costs::size_context;
use super::places::{Places, Spot};
use super::plan::PlannedBlock;
use super::symbol::SymbolSink;
use crate::block::TxSize;
use crate::cdf::Cdfs;
use crate::simd::{dispatch, Shorts, Simd};
use crate::tile::coefficients::{edge_value, mode_for_type, type_set, Class};
use crate::transform::TxType;

/// Room for the levels of a transform, and for what is around each of them.
pub(super) struct LevelRoom {
    /// The levels at their places: up to 15 in the lower byte, and up to 3 in the upper one. Columns
    /// are further apart than they are high, see `BORDER`. All are zero between two transforms.
    levels: [u16; ROOM],
    /// What the levels around each place add to its contexts: to the one for the part above 3 in the
    /// lower byte, and to the one for the part up to 3 in the upper byte.
    around: [u16; ROOM],
    /// The places of the levels in these lists, in the order of the scan.
    places: [u16; 1024],
}

/// More than all places need together with those around them. A power of two makes the access faster.
const ROOM: usize = 2048;

/// Columns are this much further apart than they are high.
const BORDER: usize = 4;

impl Default for LevelRoom {
    fn default() -> Self {
        LevelRoom { levels: [0; ROOM], around: [0; ROOM], places: [0; 1024] }
    }
}

impl LevelRoom {
    /// Finds out what is around each level. Returns the largest one.
    fn fill(&mut self, levels: &[i32], spots: &[Spot], (size, class): (TxSize, Class)) -> u32 {
        let height_log2 = size.height_log2().min(5);
        let (mut largest, mut end) = (0, 0);
        for ((level, spot), place) in levels.iter().zip(spots).zip(&mut self.places) {
            let index = usize::from(spot.index);
            let index = index + (index >> height_log2) * BORDER;
            let level = level.unsigned_abs();
            (largest, end) = (largest.max(level), end.max(index));
            let level = level.min(15);
            self.levels[index % ROOM] = (level | level.min(3) << 8) as u16;
            *place = index as u16;
        }
        let distances = distances(class, (1 << height_log2) + BORDER);
        add_around(&mut self.levels, &mut self.around, end + 1, distances);
        largest
    }
}

/// How far away the levels are that select the probabilities for a place. The first three belong to
/// both contexts. `stride` is the distance between columns.
fn distances(class: Class, stride: usize) -> [usize; 5] {
    match class {
        Class::Both => [1, stride, stride + 1, 2, 2 * stride],
        Class::Rows => [1, stride, 2 * stride, 3 * stride, 4 * stride],
        Class::Columns => [1, stride, 2, 3, 4],
    }
}

dispatch! {
    /// Adds up the levels at some distances behind each of the first places, and removes all levels.
    fn add_around(
        levels: &mut [u16; ROOM],
        around: &mut [u16; ROOM],
        count: usize,
        distances: [usize; 5],
    ) = add_around_with;
}

#[inline(always)]
fn add_around_with<S: Simd>(
    simd: S,
    levels: &mut [u16; ROOM],
    around: &mut [u16; ROOM],
    count: usize,
    [a, b, c, d, e]: [usize; 5],
) {
    const N: usize = 16;
    let simd = simd.eight();
    let half = |sums: <S::Eight as Simd>::Shorts| (sums + simd.shorts(1)).shift_right_unsigned(1);
    for start in (0..count).step_by(N) {
        let load = |distance: usize| simd.load_shorts::<_, N>(&levels[start + distance..]);
        let near = load(a) + load(b) + load(c);
        let all = near + load(d) + load(e);
        let near = half(near.and(simd.shorts(255))).min(simd.shorts(6));
        let all = half(all.shift_right_unsigned(8)).min(simd.shorts(4));
        (near + all.multiply(simd.shorts(256))).store::<_, N>(&mut around[start..]);
        // The next places only need what is behind them.
        levels[start..start + N].fill(0);
    }
}

/// What selects the probabilities for the type of a luma transform.
#[derive(Clone, Copy)]
pub(super) enum TypeContext {
    /// The mode of a block that is predicted from the samples around it.
    Intra(u8),
    Inter,
    /// Without any loss, there is only one type.
    Lossless,
}

impl TypeContext {
    /// How many there are.
    pub const COUNT: usize = 14;

    pub fn new(block: &PlannedBlock) -> Self {
        match block.inter {
            _ if block.is_lossless => TypeContext::Lossless,
            Some(_) => TypeContext::Inter,
            None => TypeContext::Intra(mode_for_type(block.luma.mode, block.luma.filter)),
        }
    }

    /// A number for each context.
    pub fn index(self) -> usize {
        match self {
            TypeContext::Intra(mode) => usize::from(mode),
            TypeContext::Inter => 13,
            TypeContext::Lossless => unreachable!("there is nothing to choose"),
        }
    }

    /// The types that luma transforms of a size can have.
    pub fn types(self, size: TxSize) -> &'static [TxType] {
        match self {
            TypeContext::Lossless => &[TxType::DctDct],
            _ => type_set(size, matches!(self, TypeContext::Inter), false),
        }
    }
}

/// What the levels of a transform are written with.
pub(super) struct CoefficientWriter<'a, S> {
    pub symbols: &'a mut S,
    pub cdfs: &'a mut Cdfs,
    pub room: &'a mut LevelRoom,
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
        let class = Class::new(kind);
        self.write_count(levels.len(), (size, class), is_chroma);
        let largest = self.write_sizes(levels, (size, class), is_chroma);

        // Signs and very large levels follow in the opposite order.
        for (i, &level) in levels.iter().enumerate() {
            if i > 0 && largest < 15 {
                self.symbols.signs(&levels[i..]);
                break;
            }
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
    fn write_count(&mut self, count: usize, (size, class): (TxSize, Class), is_chroma: usize) {
        let coeffs = &mut self.cdfs.coeffs;
        let context = usize::from(class != Class::Both);
        // Only so many coefficients can be written.
        let area_log2 = size.width_log2().min(5) + size.height_log2().min(5);
        let cdf: &mut [u16] = match area_log2 {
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
        let cdf = &mut coeffs.eob_extra[size_context(size)][is_chroma][bits as usize - 1];
        self.symbols.flag(high, cdf);
        let low = (count - 1) & ((1 << (bits - 1)) - 1);
        self.symbols.bits(low as u32, bits - 1);
    }

    /// Writes the levels without their signs, up to 15 and from the last one to the first. Returns the
    /// largest one.
    fn write_sizes(
        &mut self,
        levels: &[i32],
        (size, class): (TxSize, Class),
        is_chroma: usize,
    ) -> u32 {
        let spots = Places::new(size, class).spots;
        let largest = self.room.fill(levels, spots, (size, class));
        let coeffs = &mut self.cdfs.coeffs;
        let size_context = size_context(size);
        let bases = &mut coeffs.coeff_base[size_context][is_chroma];
        let ranges = &mut coeffs.coeff_br[size_context.min(3)][is_chroma];
        let last = levels.len() - 1;
        for (i, (level, spot)) in levels.iter().zip(spots).enumerate().rev() {
            let level = level.unsigned_abs().min(15) as usize;
            let mut range = usize::from(spot.range);
            if i == last {
                // The last coefficient cannot be zero, so it has its own probabilities.
                let last = usize::from(spot.last);
                let cdf = &mut coeffs.coeff_base_eob[size_context][is_chroma][last];
                self.symbols.symbol(level.min(3) - 1, cdf);
            } else {
                let place = usize::from(self.room.places[i % 1024]);
                let [near, all] = self.room.around[place % ROOM].to_le_bytes().map(usize::from);
                self.symbols.symbol(level.min(3), &mut bases[spot.context(all)]);
                range += near;
            }
            // Up to four steps of up to 3 for the part above 3
            let mut rest = level.saturating_sub(3);
            for _ in 0..if level >= 3 { 4 } else { 0 } {
                let part = rest.min(3);
                self.symbols.symbol(part, &mut ranges[range]);
                rest -= part;
                if part < 3 {
                    break;
                }
            }
        }
        largest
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
        (_, 1) | (TypeContext::Lossless, _) => return None,
        (TypeContext::Intra(mode), 7) => &mut modes.intra_tx_type_1[square][usize::from(mode)],
        (TypeContext::Intra(mode), _) => &mut modes.intra_tx_type_2[square][usize::from(mode)],
        (TypeContext::Inter, 16) => &mut modes.inter_tx_type_1[square],
        (TypeContext::Inter, 12) => &mut modes.inter_tx_type_2,
        (TypeContext::Inter, _) => &mut modes.inter_tx_type_3[square],
    })
}

/// What a transform with some levels leaves behind for the next ones, see [`edge_value`].
pub(super) fn summary(levels: &[i32]) -> u8 {
    let total = levels.iter().map(|level| level.unsigned_abs().min(63)).sum();
    edge_value(total, levels.first().copied().unwrap_or(0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::tests::{Levels, Random};
    use crate::simd::with_all_vectors;

    /// The sums for all places are the same as those for one after the other.
    #[test]
    fn finds_what_is_around_levels() {
        /// `sums` are for the places of levels, in their order.
        fn check<S: Simd>(
            simd: S,
            levels: &[u16; ROOM],
            distances: [usize; 5],
            sums: &[(usize, u16)],
        ) {
            let (mut levels, mut around) = (*levels, [0; ROOM]);
            let count = sums.last().map_or(0, |&(index, _)| index + 1);
            add_around_with(simd, &mut levels, &mut around, count, distances);
            let are_same = sums.iter().all(|&(index, sum)| around[index] == sum);
            assert!(are_same, "{distances:?} with {} lanes", S::LANES);
            assert!(levels == [0; ROOM], "no levels are left");
        }

        let mut random = Random::new(1);
        for i in 0..60 {
            let class = [Class::Both, Class::Rows, Class::Columns][i % 3];
            let size = [4, 8, 16, if class == Class::Both { 32 } else { 16 }][i % 4];
            let (stride, share) = (size + BORDER, random.below(16));
            let (mut levels, mut others) = ([0; ROOM], Levels::default());
            let places = (0..size).flat_map(|x| (0..size).map(move |y| (x, y)));
            for (x, y) in places.clone() {
                let level = if random.below(16) < share { random.below(16) } else { 0 };
                others.set((x, y), level);
                levels[x * stride + y] = (level | level.min(3) << 8) as u16;
            }
            let sums: Vec<_> = places
                .map(|(x, y)| {
                    let (near, all) = others.around((x, y), class);
                    let sum = near.div_ceil(2).min(6) | all.div_ceil(2).min(4) << 8;
                    (x * stride + y, sum as u16)
                })
                .collect();
            with_all_vectors!(check(&levels, distances(class, stride), &sums));
        }
    }
}
