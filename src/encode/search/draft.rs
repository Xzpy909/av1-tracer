//! A quick look at a superblock before the search.
//!
//! It tells roughly what each square costs as a single block, and what its parts would cost. This
//! is enough to see where large blocks are of no use, and it helps to guess where small ones are.

use super::{Search, Square, SUPERBLOCK, SUPERBLOCK_LOG2};
use crate::block::mode;
use crate::predict::intra::{IntraMode, IntraPredictor};

/// The base 2 logarithm of the size of the smallest squares, in samples.
const SMALLEST_LOG2: usize = 3;

/// What the luma samples of the squares cost if they are predicted from the source samples around
/// them, for squares of all sizes.
pub(super) struct Draft([[f32; 64]; SUPERBLOCK_LOG2 - SMALLEST_LOG2 + 1]);

impl Default for Draft {
    fn default() -> Self {
        Draft([[0.0; 64]; SUPERBLOCK_LOG2 - SMALLEST_LOG2 + 1])
    }
}

impl Draft {
    /// The number for a square with at least 8 samples on each side.
    fn place(square: Square) -> (usize, usize) {
        let length = square.length4();
        let (row, column) = (square.row % SUPERBLOCK / length, square.column % SUPERBLOCK / length);
        (square.log2 - SMALLEST_LOG2, row * (SUPERBLOCK / length) + column)
    }

    /// The lowest estimate for a square as a single block.
    pub fn whole(&self, square: Square) -> f32 {
        let (size, i) = Self::place(square);
        self.0[size][i]
    }

    /// The sum of the lowest estimates for the parts of a square after it has been split into
    /// quarters a few times. The smallest parts have 8x8 samples.
    pub fn parts(&self, square: Square, splits: usize) -> f32 {
        if splits == 0 || square.log2 == SMALLEST_LOG2 {
            return self.whole(square);
        }
        square.quarters().into_iter().map(|quarter| self.parts(quarter, splits - 1)).sum()
    }
}

impl Search<'_> {
    /// Looks at all squares of a superblock that are at least partly inside the frame.
    pub(super) fn draw_draft(&mut self, square: Square) {
        if !square.is_inside(&self.frame.header.size) {
            return;
        }
        let (size, i) = Draft::place(square);
        self.draft.0[size][i] = self.draw_square(square);
        if square.log2 > SMALLEST_LOG2 {
            for quarter in square.quarters() {
                self.draw_draft(quarter);
            }
        }
    }

    /// Predicts a square from the source samples around it in all usual ways, and gives the lowest
    /// estimate.
    fn draw_square(&mut self, square: Square) -> f32 {
        let place = (square.row, square.column);
        let size = (square.length4(), square.length4());
        self.quality.start_block(self.frame.quality.average_weight(place, size));
        let bit_depth = self.frame.sequence.info.bit_depth;
        let source = &self.frame.source[0];
        let (y, x) = (square.row * 4, square.column * 4);
        let length = 1 << square.log2;
        let mut predictor = IntraPredictor::new(square.log2, square.log2, bit_depth);
        let have_above = square.row > self.tile_rows.start;
        let have_left = square.column > self.columns.start;
        let above = if have_above { source.columns().end - x } else { 0 };
        let left = if have_left { source.rows().end - y } else { 0 };
        predictor.load_edges(source, (y, x), above, left);
        let mut lowest = f32::INFINITY;
        for mode in mode::DC..=mode::PAETH {
            let mode = IntraMode { mode, ..IntraMode::default() };
            predictor.run(mode, || None, &mut self.prediction[..], length);
            lowest = lowest.min(self.estimate_rest(0, place, (length, length)));
        }
        lowest
    }
}
