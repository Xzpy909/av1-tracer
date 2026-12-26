//! Copying blocks from other places in the same image.

use super::inter::Way;
use super::{Search, SUPERBLOCK, WHOLE};
use crate::block::{mode, BlockInfo, Mv};
use crate::encode::copies::end_of_known;
use crate::encode::plan::{InterMode, ModeContexts, PlannedBlock};
use crate::header::{INTRA_FRAME, NONE};
use crate::predict::inter::BILINEAR;
use crate::tile::candidates::Located;
use crate::tile::MotionMode;

/// If the estimate for a copy is so many times as high as the one for a prediction from the
/// samples around the block, the copy is not tried. The same holds the other way round.
const FACTOR: f32 = 1.5;

impl Search<'_> {
    /// Finds the best way to encode a block that can be a copy. Returns the cost, or infinity if
    /// it is more than the limit.
    pub(super) fn search_with_copies(&mut self, block: PlannedBlock, limit: f32) -> f32 {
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
    fn find_copy(&mut self, block: &PlannedBlock) -> Option<Way> {
        let copies = self.frame.copies.expect("blocks can be copied");
        let info = BlockInfo { size: block.size, ..BlockInfo::default() };
        let located = Located { row: block.row, column: block.column, info: &info };
        let surroundings = self.frame.surroundings(&self.tile_rows, &self.columns, &self.blocks);
        let predicted = surroundings.predict_copy(located);
        let candidates = surroundings.find_candidates(located);
        let known = (0..candidates.count).map(|i| candidates.vectors(i)[0]);
        let place = (block.row * 4, block.column * 4);
        let offsets = copies.repeats.offsets(place, (block.size.width(), block.size.height()));
        let found = offsets.map(|(row, column)| Mv::new(row * 8, column * 8));
        let mut vectors = Vec::new();
        for mv in [predicted].into_iter().chain(known).chain(found) {
            if !vectors.contains(&mv) && self.can_copy(block, mv, predicted) {
                vectors.push(mv);
            }
        }
        let ways = vectors.into_iter().map(|mv| self.estimate_copy(block, mv, predicted));
        ways.min_by(|a, b| a.estimate.total_cmp(&b.estimate))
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
        self.predict_inter_apart(&block);
        let size = (block.size.width(), block.size.height());
        let difference = self.estimate_rest(0, (block.row, block.column), size);
        Way { mode, bits, difference, estimate: bits + difference }
    }
}
