//! Rules for blocks that are copied from another place in the same frame.

use super::candidates::{Located, Surroundings};
use crate::block::Mv;

/// Copies can only come from places that are so many squares of 64x64 samples behind.
const DELAY: i32 = 4;

impl Surroundings<'_> {
    /// The vector that a copied block is likely to have. The real one is written as the
    /// difference from it.
    pub fn predict_copy(&self, block: Located) -> Mv {
        let candidates = self.find_candidates(block);
        let known = (0..2).map(|i| candidates.vectors(i)[0]).find(|&mv| mv != Mv::ZERO);
        let superblock = self.superblock();
        known.unwrap_or(match block.row < self.rows.start + superblock as usize / 4 {
            true => Mv::new(0, -(superblock + 64 * DELAY) * 8),
            false => Mv::new(-superblock * 8, 0),
        })
    }

    /// Whether a block can be copied from the place that a vector points to: this has to be in the
    /// same tile, and decoded long enough ago.
    pub fn allows_copy(&self, block: Located, has_chroma: bool, mv: Mv) -> bool {
        let size = block.info.size;
        let (width, height) = (size.width() as i32, size.height() as i32);
        if mv.row % 8 != 0 || mv.col % 8 != 0 {
            return false;
        }
        let top = block.row as i32 * 4 + i32::from(mv.row / 8);
        let left = block.column as i32 * 4 + i32::from(mv.col / 8);
        let (bottom, right) = (top + height, left + width);
        // Small blocks also stand for the color samples of their neighbors.
        let (shift_x, shift_y) = self.sequence.shifts(1);
        let extra_x = if has_chroma && width < 8 && shift_x > 0 { 4 } else { 0 };
        let extra_y = if has_chroma && height < 8 && shift_y > 0 { 4 } else { 0 };
        if top - extra_y < self.rows.start as i32 * 4
            || left - extra_x < self.columns.start as i32 * 4
            || bottom > self.rows.end as i32 * 4
            || right > self.columns.end as i32 * 4
        {
            return false;
        }
        let superblock = self.superblock();
        let row = block.row as i32 * 4 / superblock;
        let source_row = (bottom - 1) / superblock;
        let column = (block.column / 16) as i32;
        let source_column = (right - 1) >> 6;
        let per_row = (self.columns.len() as i32 - 1) / 16 + 1;
        if source_row * per_row + source_column >= row * per_row + column - DELAY {
            return false;
        }
        let gradient = 1 + DELAY + i32::from(superblock == 128);
        source_row <= row && source_column < column - DELAY + gradient * (row - source_row)
    }

    /// The size of the superblocks in samples.
    fn superblock(&self) -> i32 {
        if self.sequence.superblock_128 {
            128
        } else {
            64
        }
    }
}
