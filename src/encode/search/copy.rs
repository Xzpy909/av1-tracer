//! Copying blocks from other places in the same image.

use super::inter::Way;
use super::{Search, SUPERBLOCK, WHOLE};
use crate::block::{mode, BlockInfo, Mv};
use crate::encode::copies::end_of_known;
use crate::encode::plan::{InterMode, ModeContexts, PlannedBlock};
use crate::encode::quality::BIT_PRICE;
use crate::header::{INTRA_FRAME, NONE};
use crate::predict::inter::BILINEAR;
use crate::tile::candidates::Located;
use crate::tile::MotionMode;

/// If the estimate for a copy is so many times as high as the one for a prediction from the
/// samples around the block, the copy is not tried. The same holds the other way round.
const FACTOR: f32 = 1.5;

/// The width and height of the largest blocks for which small areas that are the same are used.
const MAX_SMALL: usize = 16;

impl Search<'_> {
    /// Finds the best way to encode a block that can be a copy. Returns the cost, or infinity if
    /// it is more than the limit.
    pub(super) fn search_with_copies(&mut self, block: PlannedBlock, limit: f32) -> f32 {
        self.inter.start_block();
        let intra = self.rank_luma_modes(&block, f32::INFINITY);
        let copy = self.find_copy(&block).filter(|copy| copy.estimate < FACTOR * intra);
        let area = self.block_area(&block, 0..self.planes.len());
        let mut comparison = self.compare(area, WHOLE, limit);
        if let Some(way) = copy {
            let block = PlannedBlock { inter: Some(way.mode), ..block };
            self.attempt(&mut comparison, (), |s, limit| s.encode_inter(block, way.bits, limit));
        }
        if copy.is_none_or(|copy| intra < FACTOR * copy.estimate) {
            self.attempt(&mut comparison, (), |s, limit| s.encode_intra(block, limit));
        }
        self.settle(&comparison)
    }

    /// Finds the best place to copy a block from.
    pub(super) fn find_copy(&mut self, block: &PlannedBlock) -> Option<Way> {
        let (predicted, vectors) = self.find_vectors(block);
        let ways = vectors.into_iter().map(|mv| self.estimate_copy(block, mv, predicted));
        ways.min_by(|a, b| a.estimate.total_cmp(&b.estimate))
    }

    /// Finds the best places to copy a block from if nothing gets lost, but not more than `count`.
    /// The best one comes first.
    pub(super) fn find_exact_copies(&mut self, block: &PlannedBlock, count: usize) -> Vec<Way> {
        let (predicted, vectors) = self.find_vectors(block);
        let mut ways: Vec<Way> = Vec::with_capacity(count + 1);
        for mv in vectors {
            let limit = if ways.len() < count { f32::INFINITY } else { ways[count - 1].estimate };
            if let Some(way) = self.estimate_exact_copy(block, mv, predicted, limit) {
                let place = ways.partition_point(|other| other.estimate <= way.estimate);
                ways.insert(place, way);
                ways.truncate(count);
            }
        }
        ways
    }

    /// Lists the vectors that could be good for a block, after the one that is predicted for it.
    fn find_vectors(&self, block: &PlannedBlock) -> (Mv, Vec<Mv>) {
        let repeats = &self.frame.copies.expect("blocks can be copied").repeats;
        let info = BlockInfo { size: block.size, ..BlockInfo::default() };
        let located = Located { row: block.row, column: block.column, info: &info };
        let surroundings = self.frame.surroundings(&self.tile_rows, &self.columns, &self.blocks);
        let predicted = surroundings.predict_copy(located);
        let candidates = surroundings.find_candidates(located);
        let known = (0..candidates.count).map(|i| candidates.vectors(i)[0]);
        let place = (block.row * 4, block.column * 4);
        let size = (block.size.width(), block.size.height());
        // Large blocks have too many small areas, and the squares are enough for them.
        let is_small = size.0.max(size.1) <= MAX_SMALL;
        let small = is_small.then(|| repeats.small_offsets(place, size)).into_iter().flatten();
        let found = repeats.offsets(place, size).chain(small);
        let found = found.map(|(row, column)| Mv::new(row * 8, column * 8));
        let mut vectors = Vec::new();
        for mv in [predicted].into_iter().chain(known).chain(found) {
            if !vectors.contains(&mv) && self.can_copy(block, mv, predicted) {
                vectors.push(mv);
            }
        }
        (predicted, vectors)
    }

    /// Whether a vector can be written, and the samples that it points to are known.
    fn can_copy(&self, block: &PlannedBlock, mv: Mv, predicted: Mv) -> bool {
        let info = BlockInfo { size: block.size, ..BlockInfo::default() };
        let located = Located { row: block.row, column: block.column, info: &info };
        let surroundings = self.frame.surroundings(&self.tile_rows, &self.columns, &self.blocks);
        let is_short = |a: i16, b: i16| (i32::from(a) - i32::from(b)).abs() < 1 << 14;
        if !is_short(mv.row, predicted.row)
            || !is_short(mv.col, predicted.col)
            || !surroundings.allows_copy(located, block.has_chroma, mv)
        {
            return false;
        }
        let superblock = |start: usize, length: usize, change: i16| {
            (start * 4 + length - 1).wrapping_add_signed(isize::from(change / 8)) / 64
        };
        let source_row = superblock(block.row, block.size.height(), mv.row);
        let source_column = superblock(block.column, block.size.width(), mv.col);
        let place = (block.row / SUPERBLOCK, block.column / SUPERBLOCK);
        source_column < end_of_known(place, source_row, self.columns.len().div_ceil(SUPERBLOCK))
    }

    /// Estimates what a block costs that is copied from a certain place.
    fn estimate_copy(&mut self, block: &PlannedBlock, mv: Mv, predicted: Mv) -> Way {
        let (mode, bits) = self.copy_mode(block, mv, predicted);
        self.predict_inter_apart(&PlannedBlock { inter: Some(mode), ..*block }, 0);
        let difference = self.estimate_apart(block);
        let estimate = bits + difference * self.quality.estimate_prices[0];
        Way { mode, bits, difference, estimate }
    }

    /// The same if nothing gets lost. Gives nothing if this is not less than the limit.
    fn estimate_exact_copy(
        &mut self,
        block: &PlannedBlock,
        mv: Mv,
        predicted: Mv,
        limit: f32,
    ) -> Option<Way> {
        /// About how many bits a sample needs if it is not the same, and how many more for a
        /// difference that is twice as large.
        const BITS: [u32; 2] = [4, 2];
        let (mode, mode_bits) = self.copy_mode(block, mv, predicted);
        let (y, x) = (block.row * 4, block.column * 4);
        let above = y.wrapping_add_signed(isize::from(mv.row / 8));
        let left = x.wrapping_add_signed(isize::from(mv.col / 8));
        let width = block.size.width();
        let mut sum = 0;
        for line in 0..block.size.height() {
            for source in self.frame.source {
                let own = source.row(y + line, x..x + width);
                let other = source.row(above + line, left..left + width);
                let differences = own.iter().zip(other).map(|(a, &b)| a.abs_diff(b));
                let bits = |difference: u16| BITS[0] + BITS[1] * difference.ilog2();
                sum += differences.filter(|&difference| difference > 0).map(bits).sum::<u32>();
            }
            if mode_bits + sum as f32 * BIT_PRICE >= limit {
                return None;
            }
        }
        let difference = sum as f32;
        let estimate = mode_bits + difference * BIT_PRICE;
        Some(Way { mode, bits: mode_bits, difference, estimate })
    }

    /// The mode for a copy, and what the bits for it cost.
    fn copy_mode(&mut self, block: &PlannedBlock, mv: Mv, predicted: Mv) -> (InterMode, f32) {
        let mode = InterMode {
            mode: mode::DC,
            references: [INTRA_FRAME, NONE],
            mv: [mv, Mv::ZERO],
            predicted: [predicted, Mv::ZERO],
            index: 0,
            filters: [BILINEAR; 2],
            motion_mode: MotionMode::Simple,
            motion_modes: 1,
            warp: None,
            contexts: ModeContexts::default(),
        };
        let block = PlannedBlock { inter: Some(mode), ..*block };
        let bits = self.count_bits(|writer| {
            writer.is_inter(&block);
            writer.inter_mode(&block, &mode);
        });
        (mode, bits)
    }
}
