//! What is kept about the blocks of a tile until their samples are made.

use super::candidates::WarpSamples;
use super::inter_modes::{Compound, InterIntra, MotionMode};
use super::palette::Palettes;
use super::restoration::RestorationUnit;
use super::Block;
use crate::block::{BlockInfo, BlockSize, TxSize};
use crate::grid::Grid;
use crate::motion::SavedMotion;
use crate::transform::TxType;
use std::ops::Range;

/// The blocks in a row of superblocks of one tile, in the order in which they were read. Whatever
/// only some blocks have is in lists of its own, in the same order.
///
/// Another thread makes the samples. It takes time to bring all this from one processor core to
/// another, so there is only what is needed for that.
#[derive(Default)]
pub(crate) struct Plan {
    /// Where the tile is, in units of 4 luma samples.
    pub rows: Range<usize>,
    pub columns: Range<usize>,
    /// Where the superblocks start.
    pub row: usize,
    pub blocks: Vec<PlannedBlock>,
    /// The luma transforms of blocks that are divided into different ones.
    pub parts: Vec<TransformPart>,
    /// The neighbors of blocks that are mixed with predictions by their vectors.
    pub overlaps: Vec<Overlap>,
    pub transforms: Vec<PlannedTransform>,
    pub coefficients: Vec<Coefficient>,
    /// The colors of blocks with palettes. Those of a plane without one do not matter.
    pub colors: Vec<[[u16; 8]; 3]>,
    /// The color of each sample, for luma and once for both color planes.
    pub color_indices: Vec<u8>,
    /// The motion around each block that is warped.
    pub warp_samples: Vec<WarpSamples>,
    /// The directional filter chosen for each 64x64 samples, or -1 if all blocks there are skipped.
    pub cdef: Grid<i8>,
    /// For each superblock the changes of the levels for smoothing edges, if the frame has them.
    pub level_changes: Vec<[i8; 4]>,
    /// The filters of all units for loop restoration that start here.
    pub restoration: Vec<RestorationUnit>,
    /// The motion for later frames, for each 8x8 luma samples. This is empty if there is none.
    pub motion: Grid<SavedMotion>,
}

/// How to make the samples of a block.
#[derive(Clone, Copy)]
pub(crate) struct PlannedBlock {
    row: u16,
    column: u16,
    pub info: BlockInfo,
    /// Whether the color planes are decoded with this block. Of several very small blocks, only
    /// the last one has them.
    pub has_chroma: bool,
    /// The size of the block in the color planes.
    pub uv_size: BlockSize,
    /// The size of the luma transforms, or of the last one if they are different.
    pub tx_size: TxSize,
    pub lossless: bool,
    /// Changes of the prediction angle for luma and color, in steps of 3 degrees.
    pub angle_delta: [i8; 2],
    /// Whether a block next to this one uses a smooth mode, for luma and for color. Only directional
    /// modes need this.
    pub has_smooth_neighbors: [bool; 2],
    pub filter_intra: Option<u8>,
    /// How strongly the color planes follow luma.
    pub cfl_alpha: [i8; 2],
    /// Whether the block is copied from an earlier part of the same frame.
    pub use_intrabc: bool,
    pub inter_intra: Option<InterIntra>,
    pub motion_mode: MotionMode,
    pub compound: Compound,
    /// How many of the overlaps belong to the block.
    pub overlaps: u8,
    /// How many parts have a luma transform of their own, if these are different.
    pub parts: u8,
    /// How many transforms are listed for the block: all of an intra block, because each one is
    /// predicted on its own, and otherwise those with coefficients.
    pub transforms: u16,
}

impl PlannedBlock {
    /// The row and column in units of 4 luma samples.
    pub fn place(&self) -> (usize, usize) {
        (usize::from(self.row), usize::from(self.column))
    }
}

/// A part of a block with a luma transform of its own.
#[derive(Clone, Copy)]
pub(crate) struct TransformPart {
    /// The position in the block, in units of 4 samples.
    pub row: u8,
    pub column: u8,
    pub size: TxSize,
}

/// A neighbor of a block whose vector is used for a part along the edge.
#[derive(Clone, Copy)]
pub(crate) struct Overlap {
    /// Whether the neighbor is above the block, and not to the left of it.
    pub is_above: bool,
    /// Where the part of the edge starts and how long it is, in units of 4 luma samples.
    pub start: u8,
    pub length: u8,
    pub info: BlockInfo,
}

/// A transform of a block.
#[derive(Clone, Copy)]
pub(crate) struct PlannedTransform {
    pub plane: u8,
    pub size: TxSize,
    pub kind: TxType,
    /// Only the first columns and rows can have coefficients.
    pub columns: u8,
    pub rows: u8,
    /// The position in units of 4 samples of the plane.
    pub row: u16,
    pub column: u16,
    /// How many coefficients are not zero.
    pub count: u16,
}

/// A coefficient that is not zero, with its position in the transform: the column times the coded
/// height, plus the row. The position takes the lower 10 bits.
#[derive(Clone, Copy)]
pub(crate) struct Coefficient(i32);

impl Coefficient {
    #[inline(always)]
    pub fn new(position: usize, value: i32) -> Self {
        Coefficient(value << 10 | position as i32)
    }

    #[inline(always)]
    pub fn position(self) -> usize {
        (self.0 & 1023) as usize
    }

    #[inline(always)]
    pub fn value(self) -> i32 {
        self.0 >> 10
    }
}

impl Plan {
    /// Prepares an empty plan for superblocks with `size` rows, which start at `row` in a tile. They
    /// will need about as much room as those with the given `counts`.
    pub(super) fn start(
        &mut self,
        (row, size): (usize, usize),
        (rows, columns): (Range<usize>, Range<usize>),
        has_motion: bool,
        counts: [usize; 3],
    ) {
        // Blocks may reach behind the edge of the frame.
        let large = columns.start / 16..columns.end.next_multiple_of(size) / 16;
        self.cdef.reuse(row / 16..(row + size) / 16, large, -1);
        self.cdef.data_mut().fill(-1);
        if has_motion {
            let (rows, columns) = (row / 2..(row + size) / 2, columns.start / 2..columns.end / 2);
            self.motion.reuse(rows, columns, SavedMotion::default());
        } else {
            self.motion = Grid::default();
        }
        let [blocks, transforms, coefficients] = counts.map(|count| count + count / 4);
        self.blocks.reserve(blocks);
        self.transforms.reserve(transforms);
        self.coefficients.reserve(coefficients);
        (self.row, self.rows, self.columns) = (row, rows, columns);
    }

    /// The numbers of blocks, transforms and coefficients.
    pub(super) fn counts(&self) -> [usize; 3] {
        [self.blocks.len(), self.transforms.len(), self.coefficients.len()]
    }

    /// Removes everything, but keeps the memory.
    pub fn clear(&mut self) {
        self.blocks.clear();
        self.parts.clear();
        self.overlaps.clear();
        self.transforms.clear();
        self.coefficients.clear();
        self.colors.clear();
        self.color_indices.clear();
        self.warp_samples.clear();
        self.level_changes.clear();
        self.restoration.clear();
    }

    /// Adds a block, whose luma transforms are known. Everything else about it follows.
    pub(super) fn add_block(&mut self, block: &Block) {
        if block.motion_mode == MotionMode::Warped {
            self.warp_samples.push(block.warp_samples);
        }
        self.blocks.push(PlannedBlock {
            row: block.row as u16,
            column: block.column as u16,
            info: block.info,
            has_chroma: block.has_chroma,
            uv_size: block.uv_size,
            tx_size: block.tx_size,
            lossless: block.lossless,
            angle_delta: block.angle_delta,
            has_smooth_neighbors: block.has_smooth_neighbors,
            filter_intra: block.filter_intra,
            cfl_alpha: block.cfl_alpha,
            use_intrabc: block.use_intrabc,
            inter_intra: block.inter_intra,
            motion_mode: block.motion_mode,
            compound: block.compound,
            overlaps: 0,
            parts: block.parts.len() as u8,
            transforms: 0,
        });
    }

    /// Adds a neighbor of the last block.
    pub(super) fn add_overlap(&mut self, overlap: Overlap) {
        self.overlaps.push(overlap);
        if let Some(block) = self.blocks.last_mut() {
            block.overlaps += 1;
        }
    }

    /// Adds a transform of the last block.
    pub(super) fn add_transform(&mut self, transform: PlannedTransform) {
        self.transforms.push(transform);
        if let Some(block) = self.blocks.last_mut() {
            block.transforms += 1;
        }
    }

    /// Keeps the palettes of a block.
    pub(super) fn add_palettes(&mut self, block: &Block, palettes: &Palettes) {
        if block.info.palette_sizes() == [0; 2] {
            return;
        }
        self.colors.push(palettes.colors);
        for (indices, (width, height)) in
            palettes.indices.iter().zip(palette_areas(&block.info, block.uv_size))
        {
            for row in indices.chunks_exact(64).take(height) {
                self.color_indices.extend_from_slice(&row[..width]);
            }
        }
    }
}

/// The width and height of the areas with palette colors, for luma and for the color planes. They
/// are empty without a palette.
pub(crate) fn palette_areas(info: &BlockInfo, uv_size: BlockSize) -> [(usize, usize); 2] {
    let area = |size: BlockSize, colors: u8| match colors {
        0 => (0, 0),
        _ => (size.width(), size.height()),
    };
    [area(info.size, info.palette_sizes()[0]), area(uv_size, info.palette_sizes()[1])]
}
