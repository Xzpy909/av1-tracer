//! What blocks leave behind for those below and to the right of them.

use super::palette::Palette;
use super::plan::{PlannedBlock, Square};
use crate::block::{flag, mode, BlockSize, TxSize};
use crate::tile::coefficients::contexts;
use crate::tile::modes::{mode_context, predict_segment, split_context};
use crate::tile::palette::merge_colors;

/// What the blocks along an edge of a superblock leave behind. There is one entry for every 4
/// samples of a plane. The values at the start stand for places outside of the tile.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Edge {
    /// For each plane, what `CoefficientWriter::write` returns.
    coefficients: [[u8; 16]; 3],
    /// The width of the transforms above, or the height of those to the left. For inter blocks
    /// without coefficients it is the size of the block.
    tx_sizes: [u8; 16],
    /// The same, but it is the size of the block for all inter blocks.
    intra_tx_sizes: [u8; 16],
    /// The base 2 logarithm of the width of the blocks above, or of the height of those to the
    /// left.
    sizes: [u8; 16],
    luma_modes: [u8; 16],
    chroma_modes: [u8; 16],
    skips: [bool; 16],
    segments: [Option<u8>; 16],
    /// The number of colors in the palettes for luma and for the color planes.
    palette_sizes: [[u8; 16]; 2],
    /// The colors in luma and in the first color plane, for every 8 luma samples. Smaller blocks
    /// have no palettes.
    palettes: [[[u16; 8]; 8]; 2],
}

impl Default for Edge {
    fn default() -> Self {
        Edge {
            coefficients: [[0; 16]; 3],
            tx_sizes: [64; 16],
            intra_tx_sizes: [0; 16],
            sizes: [u8::MAX; 16],
            luma_modes: [mode::DC; 16],
            chroma_modes: [mode::DC; 16],
            skips: [false; 16],
            segments: [None; 16],
            palette_sizes: [[0; 16]; 2],
            palettes: [[[0; 8]; 8]; 2],
        }
    }
}

/// The edges around the parts of a superblock that have 64x64 samples each. There can be one or four
/// of them, and `Edges` is for one at a time.
#[derive(Clone, Copy, Default)]
pub(super) struct PartEdges {
    /// The lowest edge so far for each column of parts.
    above: [Edge; 2],
    /// The last edge for each row of parts, with the segments above it.
    left: [(Edge, [Option<u8>; 16]); 2],
}

impl PartEdges {
    /// The edge above the parts in a column. Positions are in units of 4 luma samples.
    pub fn above(&self, column: usize) -> &Edge {
        &self.above[column / 16 % 2]
    }

    /// There is nothing above the first row of a tile.
    pub fn clear_above(&mut self) {
        self.above = Default::default();
    }

    pub fn set_above(&mut self, column: usize, edge: Edge) {
        self.above[column / 16 % 2] = edge;
    }

    /// The edges around the part at a position.
    pub fn around(&self, (row, column): (usize, usize)) -> Edges {
        let (left, corner_segments) = self.left[row / 16 % 2];
        Edges { above: self.above[column / 16 % 2], left, corner_segments }
    }

    /// Keeps the edges behind a large block.
    pub fn finish_large(&mut self, block: &PlannedBlock, shifts: (usize, usize)) {
        for part in block.parts() {
            let place = (part.row, part.column);
            let mut edges = self.around(place);
            if block.skip {
                edges.clear_coefficients(&part, shifts);
            }
            // The positions inside of a part are the same for the whole block.
            edges.finish_block(block, shifts);
            self.keep(place, &edges);
        }
    }

    /// Keeps the edges behind the last block of a part.
    pub fn keep(&mut self, (row, column): (usize, usize), edges: &Edges) {
        self.above[column / 16 % 2] = edges.above;
        self.left[row / 16 % 2] = (edges.left, edges.corner_segments);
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
    /// The segments of the blocks that are both above and to the left of each place at the left
    /// edge.
    corner_segments: [Option<u8>; 16],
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

    /// How much of what is directly above and to the left of a square belongs to blocks without
    /// coefficients, from 0 to 1.
    pub fn share_of_skips(&self, square: Square) -> f32 {
        let length = square.length4();
        let above = &self.above.skips[square.column % 16..][..length];
        let left = &self.left.skips[square.row % 16..][..length];
        let count = above.iter().chain(left).filter(|&&skip| skip).count();
        count as f32 / (2 * length) as f32
    }

    /// How large the blocks directly above and to the left of a square are, compared with its own
    /// size. This is the average difference of the base 2 logarithms. Where there is no block, it
    /// is as if there was one of 128x128 samples.
    pub fn sizes_around(&self, square: Square) -> [f32; 2] {
        let length = square.length4();
        let above = &self.above.sizes[square.column % 16..][..length];
        let left = &self.left.sizes[square.row % 16..][..length];
        [above, left].map(|sizes| {
            let sum: f32 = sizes.iter().map(|&size| f32::from(size.min(7))).sum();
            sum / length as f32 - square.log2 as f32
        })
    }

    /// The segment that a block is likely to have, and the context for writing it.
    pub fn predict_segment(&self, (row, column): (usize, usize)) -> (u8, usize) {
        let [above, left] = [self.above.segments[column % 16], self.left.segments[row % 16]];
        predict_segment(above, left, self.corner_segments[row % 16])
    }

    /// Selects probabilities by whether the blocks above and to the left have luma palettes.
    pub fn palette_context(&self, (row, column): (usize, usize)) -> usize {
        let above = self.above.palette_sizes[0][column % 16] > 0;
        let left = self.left.palette_sizes[0][row % 16] > 0;
        usize::from(above) + usize::from(left)
    }

    /// The colors of the blocks above and to the left in luma or in the first color plane, and
    /// their number.
    pub fn known_colors(&self, (row, column): (usize, usize), plane: usize) -> ([u16; 16], usize) {
        let colors = |edge: &Edge, position: usize| {
            let count = usize::from(edge.palette_sizes[plane][position % 16]);
            (edge.palettes[plane][position % 16 / 2], count)
        };
        let (above, above_count) = colors(&self.above, column);
        let (left, left_count) = colors(&self.left, row);
        // Those above are not used across superblocks.
        let above_count = if row % 16 == 0 { 0 } else { above_count };
        merge_colors(&above[..above_count], &left[..left_count])
    }

    /// Keeps the colors of a block, for luma if `plane` is 0 and otherwise for the first color
    /// plane.
    pub fn keep_colors(&mut self, block: &PlannedBlock, plane: usize, palette: &Palette) {
        let mut colors = [0; 8];
        for (value, color) in colors.iter_mut().zip(&palette.colors) {
            *value = color[0];
        }
        let (rows, columns) = (block.size.height4() / 2, block.size.width4() / 2);
        self.above.palettes[plane][block.column % 16 / 2..][..columns].fill(colors);
        self.left.palettes[plane][block.row % 16 / 2..][..rows].fill(colors);
    }

    /// Selects probabilities for the luma mode, by the modes above and to the left.
    pub fn mode_contexts(&self, (row, column): (usize, usize)) -> [usize; 2] {
        [self.above.luma_modes[column % 16], self.left.luma_modes[row % 16]].map(mode_context)
    }

    /// Selects probabilities by how the largest transform of a block compares with those around.
    pub fn tx_size_context(&self, (row, column): (usize, usize), largest: TxSize) -> usize {
        let above = usize::from(self.above.intra_tx_sizes[column % 16]) >= largest.width();
        let left = usize::from(self.left.intra_tx_sizes[row % 16]) >= largest.height();
        usize::from(above) + usize::from(left)
    }

    /// Selects probabilities for whether a transform of an inter block is split.
    pub fn tx_split_context(
        &self,
        (row, column): (usize, usize),
        block: BlockSize,
        size: TxSize,
    ) -> usize {
        split_context(block, size, self.above.tx_sizes[column % 16], self.left.tx_sizes[row % 16])
    }

    /// Keeps the size of a luma transform of an inter block.
    pub fn set_tx_size(&mut self, (row, column): (usize, usize), size: TxSize) {
        self.above.tx_sizes[column % 16..][..size.width4()].fill(size.width() as u8);
        self.left.tx_sizes[row % 16..][..size.height4()].fill(size.height() as u8);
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
        contexts(block.whole_size(plane), plane, size, above, left)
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

    /// Forgets the coefficients around a block that has none.
    pub fn clear_coefficients(&mut self, block: &PlannedBlock, shifts: (usize, usize)) {
        for plane in 0..block.planes(self.above.coefficients.len()) {
            let (shift_x, shift_y) = if plane > 0 { shifts } else { (0, 0) };
            let (row, column) = (block.row >> shift_y, block.column >> shift_x);
            let size = block.plane_size(plane);
            self.above.coefficients[plane][column % 16..][..size.width4().min(16)].fill(0);
            self.left.coefficients[plane][row % 16..][..size.height4().min(16)].fill(0);
        }
    }

    /// Keeps everything else about a block.
    pub fn finish_block(&mut self, block: &PlannedBlock, (shift_x, shift_y): (usize, usize)) {
        let (size, uv_size, tx_size) = (block.size, block.uv_size, block.tx_size);
        let info = block.info();
        let set = |edge: &mut Edge, start: usize, length: usize, side: usize, tx_side: usize| {
            let range = start % 16..start % 16 + length.min(16);
            edge.sizes[range.clone()].fill(side.ilog2() as u8);
            edge.luma_modes[range.clone()].fill(info.mode);
            edge.skips[range.clone()].fill(info.has(flag::SKIP));
            edge.segments[range.clone()].fill(Some(block.segment));
            for (sizes, size) in edge.palette_sizes.iter_mut().zip(block.palette_sizes) {
                sizes[range.clone()].fill(size);
            }
            let intra_tx_side = if info.has(flag::INTER) { side } else { tx_side };
            edge.intra_tx_sizes[range.clone()].fill(intra_tx_side as u8);
            if !info.has(flag::INTER) || info.has(flag::SKIP) {
                edge.tx_sizes[range].fill(intra_tx_side as u8);
            } else if block.is_lossless {
                edge.tx_sizes[range].fill(4);
            }
        };
        let (row, column) = (block.row, block.column);
        self.corner_segments[row % 16..][..size.height4().min(16)].fill(Some(block.segment));
        self.corner_segments[row % 16] =
            self.above.segments[column % 16 + size.width4().min(16) - 1];
        set(&mut self.above, column, size.width4(), size.width(), tx_size.width());
        set(&mut self.left, row, size.height4(), size.height(), tx_size.height());
        if block.has_chroma {
            let (row, column) = (row >> shift_y, column >> shift_x);
            let above = &mut self.above.chroma_modes[column % 16..][..uv_size.width4().min(16)];
            above.fill(block.chroma.mode);
            let left = &mut self.left.chroma_modes[row % 16..][..uv_size.height4().min(16)];
            left.fill(block.chroma.mode);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::plan::tests::inter_block;

    #[test]
    fn counts_skipped_neighbors() {
        let mut edges = Edges::default();
        edges.above.skips[4..6].fill(true);
        edges.left.skips[8..12].fill(true);
        for (row, column, log2, share) in [
            (8, 4, 4, 0.75),
            (40, 20, 4, 0.75),
            (8, 4, 3, 1.0),
            (0, 0, 5, 0.125),
            (0, 0, 6, 0.1875),
        ] {
            let square = Square { row, column, log2 };
            assert_eq!(edges.share_of_skips(square), share, "{square:?}");
        }
    }

    /// A block at the right side of a superblock, next to one that is much smaller
    #[test]
    fn keeps_edges_of_large_blocks() {
        let shifts = (1, 1);
        let small = PlannedBlock { segment: 5, ..inter_block((32, 44), BlockSize::B16x16, shifts) };
        let large = PlannedBlock {
            segment: 3,
            skip: true,
            ..inter_block((32, 48), BlockSize::B64x128, shifts)
        };
        let mut edges = PartEdges::default();
        let mut first = edges.around((32, 32));
        first.finish_block(&small, shifts);
        edges.keep((32, 32), &first);
        edges.finish_large(&large, shifts);

        let [below_small, below] = [32, 48].map(|column| edges.around((64, column)).above);
        assert_eq!(below_small.sizes, [[255; 12].as_slice(), &[4; 4]].concat()[..]);
        assert_eq!((below.sizes, below.skips), ([6; 16], [true; 16]));
        for row in [32, 48] {
            let next = edges.around((row, 64));
            assert_eq!((next.left.sizes, next.left.segments), ([7; 16], [Some(3); 16]), "{row}");
        }
    }

    #[test]
    fn compares_sizes_with_neighbors() {
        let mut edges = Edges::default();
        edges.above.sizes = [3, 3, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5];
        for (row, column, log2, above, left) in [
            (0, 0, 3, 0.0, 4.0),
            (16, 2, 3, 1.0, 4.0),
            (0, 24, 5, 0.0, 2.0),
            (4, 0, 4, -0.5, 3.0),
            (0, 0, 6, -1.625, 1.0),
        ] {
            let square = Square { row, column, log2 };
            assert_eq!(edges.sizes_around(square), [above, left], "{square:?}");
        }
    }
}
