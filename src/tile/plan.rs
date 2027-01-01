//! What is kept about the blocks of a tile until their samples are made.

use super::candidates::WarpSamples;
use super::inter_modes::{Compound, InterIntra, MotionMode};
use super::palette::Palettes;
use super::Block;
use crate::block::{BlockInfo, BlockSize, TxSize};
use crate::transform::TxType;
use std::ops::Range;

/// The blocks in a row of superblocks of one tile, in the order in which they were read. Whatever
/// only some blocks have is in lists of its own, in the same order.
#[derive(Default)]
pub(crate) struct Plan {
    /// Where the tile is, in units of 4 luma samples.
    pub rows: Range<usize>,
    pub columns: Range<usize>,
    pub blocks: Vec<PlannedBlock>,
    pub transforms: Vec<PlannedTransform>,
    pub coefficients: Vec<Coefficient>,
    /// The colors of blocks with palettes. Those of a plane without one do not matter.
    pub colors: Vec<[[u16; 8]; 3]>,
    /// The color of each sample, for luma and once for both color planes.
    pub color_indices: Vec<u8>,
    /// The motion around each block that is warped.
    pub warp_samples: Vec<WarpSamples>,
}

/// How to make the samples of a block.
#[derive(Clone, Copy)]
pub(crate) struct PlannedBlock {
    /// The position in units of 4 luma samples.
    pub row: usize,
    pub column: usize,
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
    pub filter_intra: Option<usize>,
    /// How strongly the color planes follow luma.
    pub cfl_alpha: [i8; 2],
    /// Whether the block is copied from an earlier part of the same frame.
    pub use_intrabc: bool,
    pub inter_intra: Option<InterIntra>,
    pub motion_mode: MotionMode,
    pub compound: Compound,
    /// How many transforms are listed for the block: all of an intra block, because each one is
    /// predicted on its own, and otherwise those with coefficients.
    pub transforms: usize,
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
    /// Removes everything, but keeps the memory.
    pub fn clear(&mut self) {
        self.blocks.clear();
        self.transforms.clear();
        self.coefficients.clear();
        self.colors.clear();
        self.color_indices.clear();
        self.warp_samples.clear();
    }

    /// Makes room for a bit more than another plan has.
    pub fn reserve_like(&mut self, other: &Plan) {
        let enough = |count: usize| count + count / 4;
        self.blocks.reserve(enough(other.blocks.len()));
        self.transforms.reserve(enough(other.transforms.len()));
        self.coefficients.reserve(enough(other.coefficients.len()));
    }

    /// Adds a block. Its transforms follow.
    pub(super) fn add_block(&mut self, block: &Block) {
        if block.motion_mode == MotionMode::Warped {
            self.warp_samples.push(block.warp_samples);
        }
        self.blocks.push(PlannedBlock {
            row: block.row,
            column: block.column,
            info: block.info,
            has_chroma: block.has_chroma,
            uv_size: block.uv_size,
            tx_size: block.tx_size,
            lossless: block.lossless,
            angle_delta: block.angle_delta,
            filter_intra: block.filter_intra,
            cfl_alpha: block.cfl_alpha,
            use_intrabc: block.use_intrabc,
            inter_intra: block.inter_intra,
            motion_mode: block.motion_mode,
            compound: block.compound,
            transforms: 0,
        });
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
