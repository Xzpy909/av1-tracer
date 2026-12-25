//! What blocks leave behind for those below and to the right of them.

use super::plan::PlannedBlock;
use crate::block::{mode, TxSize};
use crate::tile::coefficients::{sign_context, zero_context};
use crate::tile::modes::mode_context;

/// What the blocks along an edge of a superblock leave behind. There is one entry for every 4
/// samples of a plane. The values at the start stand for places outside of the tile.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Edge {
    /// For each plane, what `CoefficientWriter::write` returns.
    coefficients: [[u8; 16]; 3],
    /// The width of the transforms above, or the height of those to the left.
    tx_sizes: [u8; 16],
    /// The base 2 logarithm of the width of the blocks above, or of the height of those to the
    /// left.
    sizes: [u8; 16],
    luma_modes: [u8; 16],
    chroma_modes: [u8; 16],
    skips: [bool; 16],
}

impl Default for Edge {
    fn default() -> Self {
        Edge {
            coefficients: [[0; 16]; 3],
            tx_sizes: [0; 16],
            sizes: [u8::MAX; 16],
            luma_modes: [mode::DC; 16],
            chroma_modes: [mode::DC; 16],
            skips: [false; 16],
        }
    }
}

/// The edges above and to the left of the blocks that come next in a superblock.
///
/// Positions are in units of 4 luma samples, unless a comment says something else. They can be
/// those in the frame, because superblocks start at multiples of 16.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub(super) struct Edges {
    pub above: Edge,
    pub left: Edge,
}

impl Edges {
    /// Selects probabilities by whether the blocks above and to the left are smaller than a square
    /// of `1 << log2` samples.
    pub fn partition_context(&self, (row, column): (usize, usize), log2: usize) -> usize {
        let above = usize::from(self.above.sizes[column % 16]) < log2;
        let left = usize::from(self.left.sizes[row % 16]) < log2;
        usize::from(left) * 2 + usize::from(above)
    }

    pub fn skip_context(&self, (row, column): (usize, usize)) -> usize {
        usize::from(self.above.skips[column % 16]) + usize::from(self.left.skips[row % 16])
    }

    /// Selects probabilities for the luma mode, by the modes above and to the left.
    pub fn mode_contexts(&self, (row, column): (usize, usize)) -> [usize; 2] {
        [self.above.luma_modes[column % 16], self.left.luma_modes[row % 16]].map(mode_context)
    }

    /// Selects probabilities by how the largest transform of a block compares with those around.
    pub fn tx_size_context(&self, (row, column): (usize, usize), largest: TxSize) -> usize {
        let above = usize::from(self.above.tx_sizes[column % 16]) >= largest.width();
        let left = usize::from(self.left.tx_sizes[row % 16]) >= largest.height();
        usize::from(above) + usize::from(left)
    }

    /// Whether a block above or to the left uses a smooth mode in a plane. The position is in
    /// units of 4 samples of the plane.
    pub fn is_smooth(&self, plane: usize, (row, column): (usize, usize)) -> bool {
        let is_smooth = |edge: &Edge, position: usize| {
            let modes = if plane > 0 { &edge.chroma_modes } else { &edge.luma_modes };
            mode::is_smooth(modes[position % 16])
        };
        is_smooth(&self.above, column) || is_smooth(&self.left, row)
    }

    /// Selects probabilities for the coefficients of a transform: whether there are none, and
    /// whether the first one is negative. The position is in units of 4 samples of the plane.
    pub fn coefficient_contexts(
        &self,
        block: &PlannedBlock,
        plane: usize,
        (row, column): (usize, usize),
        size: TxSize,
    ) -> (usize, usize) {
        let above = &self.above.coefficients[plane][column % 16..][..size.width4()];
        let left = &self.left.coefficients[plane][row % 16..][..size.height4()];
        let zero_context = zero_context(block.plane_size(plane), plane, size, above, left);
        (zero_context, sign_context(above, left))
    }

    /// Keeps what a transform leaves behind. Its position and the end of the frame are in units of
    /// 4 samples of the plane. There is nothing behind the end of the frame.
    pub fn set_coefficients(
        &mut self,
        plane: usize,
        (row, column): (usize, usize),
        size: TxSize,
        end: (usize, usize),
        value: u8,
    ) {
        let set = |edge: &mut Edge, start: usize, length: usize, end: usize| {
            let entries = &mut edge.coefficients[plane][start % 16..][..length];
            let (inside, outside) = entries.split_at_mut(length.min(end - start));
            inside.fill(value);
            outside.fill(0);
        };
        set(&mut self.above, column, size.width4(), end.1);
        set(&mut self.left, row, size.height4(), end.0);
    }

    /// Keeps everything else about a block.
    pub fn finish_block(&mut self, block: &PlannedBlock, (shift_x, shift_y): (usize, usize)) {
        let (size, uv_size, tx_size) = (block.size, block.uv_size, block.tx_size);
        let set = |edge: &mut Edge, start: usize, length: usize, log2: usize, tx_size: usize| {
            let range = start % 16..start % 16 + length;
            edge.tx_sizes[range.clone()].fill(tx_size as u8);
            edge.sizes[range.clone()].fill(log2 as u8);
            edge.luma_modes[range.clone()].fill(block.luma.mode);
            edge.skips[range].fill(block.skip);
        };
        let (row, column) = (block.row, block.column);
        set(&mut self.above, column, size.width4(), size.width_log2(), tx_size.width());
        set(&mut self.left, row, size.height4(), size.height_log2(), tx_size.height());
        if block.has_chroma {
            let (row, column) = (row >> shift_y, column >> shift_x);
            let above = &mut self.above.chroma_modes[column % 16..][..uv_size.width4()];
            above.fill(block.chroma.mode);
            let left = &mut self.left.chroma_modes[row % 16..][..uv_size.height4()];
            left.fill(block.chroma.mode);
        }
    }
}
