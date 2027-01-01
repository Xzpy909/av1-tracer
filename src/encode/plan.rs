//! What the encoder has decided about the blocks of a tile, until it is written.

use super::palette::Palette;
use crate::block::{flag, mode, BlockInfo, BlockSize, Mv, TxSize};
use crate::header::FrameSize;
use crate::predict::intra::IntraMode;
use crate::predict::warp::Warp;
use crate::tile::{MotionMode, Partition};
use crate::transform::TxType;
use std::ops::Range;

/// The blocks of a part of a tile, in the order in which they are written.
#[derive(Default)]
pub(super) struct Plan {
    /// How each square is split. The ones inside of a square follow directly after it.
    pub partitions: Vec<Partition>,
    pub blocks: Vec<PlannedBlock>,
    /// The palettes of all blocks. If a block has two, that for luma is the first.
    pub palettes: Vec<Palette>,
    /// The transforms of all blocks. Those that start outside of the frame are left out.
    pub transforms: Vec<PlannedTransform>,
    /// The levels of all transforms, in the order of the scan.
    pub levels: Vec<i32>,
}

impl Plan {
    /// Removes everything. The memory can be used again, because it takes long to get so much new
    /// one.
    pub fn clear(&mut self) {
        self.partitions.clear();
        self.blocks.clear();
        self.palettes.clear();
        self.transforms.clear();
        self.levels.clear();
    }
}

/// A block and how it is predicted.
#[derive(Clone, Copy)]
pub(super) struct PlannedBlock {
    /// The position in units of 4 luma samples.
    pub row: usize,
    pub column: usize,
    pub size: BlockSize,
    /// Whether the color planes are encoded with this block. Of several very small blocks, only
    /// the last one has them.
    pub has_chroma: bool,
    /// The size of the block in the color planes.
    pub uv_size: BlockSize,
    /// The size of the luma transforms, if the block is predicted from samples around it.
    pub tx_size: TxSize,
    /// Whether nothing gets lost. Then all transforms have 4x4 samples.
    pub is_lossless: bool,
    pub luma: IntraMode,
    pub chroma: IntraMode,
    /// How strongly the color planes follow luma, in units of 1/8.
    pub cfl_alpha: [i8; 2],
    /// The number of colors in the palettes for luma and for the color planes, or zero.
    pub palette_sizes: [u8; 2],
    /// Whether there are no coefficients at all.
    pub skip: bool,
    /// Whether the block is the average of the two closest frames, without any further details.
    pub skip_mode: bool,
    /// The segment, which says how large the steps between levels are.
    pub segment: u8,
    /// How the block is predicted from other frames, if it is.
    pub inter: Option<InterMode>,
    /// Which luma transforms of such a block are split: the largest one in bit 0, and the parts of
    /// it in the next bits. A large block has 8 bits for each of its parts.
    pub tx_splits: u32,
    /// Whether this is only a part of a large block.
    pub is_part: bool,
}

/// How a block is predicted from other frames.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct InterMode {
    pub mode: u8,
    pub references: [i8; 2],
    pub mv: [Mv; 2],
    /// The candidates that new vectors are compared with.
    pub predicted: [Mv; 2],
    /// Which candidate it is, if there are several.
    pub index: u8,
    /// Interpolation filters in the vertical and horizontal direction.
    pub filters: [u8; 2],
    pub motion_mode: MotionMode,
    /// How many motion modes there are to choose from.
    pub motion_modes: u8,
    /// How a warped block is distorted.
    pub warp: Option<Warp>,
    pub contexts: ModeContexts,
}

impl InterMode {
    /// Whether the interpolation filters can be chosen. Warped blocks and those that move with the
    /// whole frame always have the same.
    pub fn has_filters(&self, size: BlockSize) -> bool {
        let is_large = size.width().min(size.height()) >= 8;
        let is_global = is_large && matches!(self.mode, mode::GLOBAL_MV | mode::GLOBAL_GLOBAL_MV);
        !is_global && self.motion_mode != MotionMode::Warped
    }
}

/// Selects the probabilities for the mode of an inter block. This comes from the search for
/// candidates, which would take too long to do it again when the block is written.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct ModeContexts {
    pub new_mv: u8,
    pub zero_mv: u8,
    pub ref_mv: u8,
    /// For whether to go on after each of the first candidates.
    pub drl: [u8; 3],
    /// The number of candidates.
    pub count: u8,
}

/// A transform of a block.
#[derive(Clone, Copy)]
pub(super) struct PlannedTransform {
    pub kind: TxType,
    /// How many levels there are, up to the last one that is not zero.
    pub count: u16,
}

/// A place between two parts of a plan: the length of each list before it.
#[derive(Clone, Copy)]
pub(super) struct Mark {
    partitions: usize,
    blocks: usize,
    palettes: usize,
    transforms: usize,
    levels: usize,
}

impl PlannedBlock {
    /// What the filters and other blocks need to know.
    pub fn info(&self) -> BlockInfo {
        let mut info = BlockInfo {
            size: self.size,
            mode: self.luma.mode,
            segment_id: self.segment,
            flags: flag::DECODED,
            ..BlockInfo::default()
        };
        info.set(flag::SKIP, self.skip);
        info.set(flag::SKIP_MODE, self.skip_mode);
        info.set_uv_mode(self.chroma.mode);
        info.set_palette_sizes(self.palette_sizes);
        if let Some(inter) = self.inter {
            info.set(flag::INTER | flag::SAME_WEIGHT, true);
            info.set_filters(inter.filters);
            (info.mode, info.references, info.mv) = (inter.mode, inter.references, inter.mv);
        }
        info
    }

    /// The rows and columns of the block.
    pub fn places(&self) -> (Range<usize>, Range<usize>) {
        let rows = self.row..self.row + self.size.height4();
        (rows, self.column..self.column + self.size.width4())
    }

    /// The parts of the block that have at most 64x64 luma samples. Their transforms come one after
    /// the other.
    pub fn parts(&self) -> impl Iterator<Item = PlannedBlock> {
        let block = *self;
        let (rows, columns) = self.places();
        let places = rows
            .step_by(16)
            .flat_map(move |row| columns.clone().step_by(16).map(move |column| (row, column)));
        let is_large = self.is_large();
        places.enumerate().map(move |(i, (row, column))| {
            if !is_large {
                return block;
            }
            let [x, y] = [
                block.size.width_log2() - block.uv_size.width_log2(),
                block.size.height_log2() - block.uv_size.height_log2(),
            ];
            let uv_size = BlockSize::from_log2(6 - x, 6 - y).expect("the parts have valid sizes");
            let tx_splits = block.tx_splits >> (8 * i) & 255;
            let size = BlockSize::B64x64;
            PlannedBlock { row, column, size, uv_size, tx_splits, is_part: true, ..block }
        })
    }

    /// Whether the block has more than 64 samples on one side.
    pub fn is_large(&self) -> bool {
        self.size.width_log2().max(self.size.height_log2()) > 6
    }

    /// The size of the block in a plane, for selecting probabilities.
    pub fn whole_size(&self, plane: usize) -> BlockSize {
        match self.is_part {
            true => BlockSize::B128x128,
            false => self.plane_size(plane),
        }
    }

    /// The size of the block in a plane.
    pub fn plane_size(&self, plane: usize) -> BlockSize {
        if plane > 0 {
            self.uv_size
        } else {
            self.size
        }
    }

    /// The width and height of the part of a plane that is inside of the frame.
    pub fn visible_size(
        &self,
        plane: usize,
        (shift_x, shift_y): (usize, usize),
        frame_size: &FrameSize,
    ) -> (usize, usize) {
        let size = self.plane_size(plane);
        let columns = (frame_size.mi_cols - self.column) * 4;
        let rows = (frame_size.mi_rows - self.row) * 4;
        (size.width().min(columns >> shift_x), size.height().min(rows >> shift_y))
    }

    /// The same block with a palette for luma, or for the color planes if `plane` is not 0.
    pub fn with_palette(&self, plane: usize, palette: &Palette) -> Self {
        let mut block = *self;
        block.palette_sizes[plane.min(1)] = palette.colors.len() as u8;
        *if plane == 0 { &mut block.luma } else { &mut block.chroma } = IntraMode::default();
        block
    }

    /// The number of planes that belong to the block, given how many there are.
    pub fn planes(&self, all: usize) -> usize {
        if self.has_chroma {
            all
        } else {
            1
        }
    }

    /// The transforms in a plane, with their positions in units of 4 samples of that plane. Those
    /// that start outside of the frame are left out.
    pub fn transforms(
        &self,
        plane: usize,
        (shift_x, shift_y): (usize, usize),
        frame_size: &FrameSize,
    ) -> impl Iterator<Item = ((usize, usize), TxSize)> {
        let mut areas = Areas::default();
        let is_luma = plane == 0;
        match self.inter {
            _ if self.is_lossless => {}
            Some(_) if is_luma => areas.add_tree((0, 0), self.size.max_tx_size(), self.tx_splits),
            _ => {
                let size = self.plane_size(plane);
                areas.add_all(size, if is_luma { self.tx_size } else { size.uv_tx_size() });
            }
        }
        let (first_row, first_column) = (self.row >> shift_y, self.column >> shift_x);
        let end = (frame_size.mi_rows >> shift_y, frame_size.mi_cols >> shift_x);
        // There can be too many small ones for a list.
        let size = self.plane_size(plane);
        let rows = 0..if self.is_lossless { size.height4() } else { 0 };
        let small = rows.flat_map(move |row| (0..size.width4()).map(move |column| (row, column)));
        let small = small.map(|(row, column)| (row as u8, column as u8, TxSize::T4x4));
        let list = areas.list.into_iter().take(areas.count);
        list.chain(small).filter_map(move |(row, column, size)| {
            let place = (first_row + usize::from(row), first_column + usize::from(column));
            (place.0 < end.0 && place.1 < end.1).then_some((place, size))
        })
    }
}

/// The transforms of a plane of a block, in their order. Each has a row and a column in units of 4
/// samples.
#[derive(Default)]
struct Areas {
    list: [(u8, u8, TxSize); 16],
    count: usize,
}

impl Areas {
    fn add(&mut self, (row, column): (usize, usize), size: TxSize) {
        self.list[self.count] = (row as u8, column as u8, size);
        self.count += 1;
    }

    /// Fills a block with transforms of the same size.
    fn add_all(&mut self, block: BlockSize, size: TxSize) {
        for row in (0..block.height4()).step_by(size.height4()) {
            for column in (0..block.width4()).step_by(size.width4()) {
                self.add((row, column), size);
            }
        }
    }

    /// Adds a transform, or its parts if it is split. This is the case if the lowest bit of
    /// `splits` is set, and the next bits are for the parts.
    fn add_tree(&mut self, place: (usize, usize), size: TxSize, splits: u32) {
        if splits & 1 == 0 {
            return self.add(place, size);
        }
        for (i, (place, part)) in parts(place, size).enumerate() {
            self.add_tree(place, part, splits >> (i + 1) & 1);
        }
    }
}

/// The parts of a transform that is split, with their positions in units of 4 samples.
pub(super) fn parts(
    (row, column): (usize, usize),
    size: TxSize,
) -> impl Iterator<Item = ((usize, usize), TxSize)> {
    let part = size.split();
    let rows = (row..row + size.height4()).step_by(part.height4());
    let columns = (column..column + size.width4()).step_by(part.width4());
    rows.flat_map(move |row| columns.clone().map(move |column| ((row, column), part)))
}

impl Plan {
    /// The number of palettes before a mark.
    pub fn palettes_before(&self, mark: Mark) -> usize {
        mark.palettes
    }

    /// The end of the plan as it is now.
    pub fn mark(&self) -> Mark {
        Mark {
            partitions: self.partitions.len(),
            blocks: self.blocks.len(),
            palettes: self.palettes.len(),
            transforms: self.transforms.len(),
            levels: self.levels.len(),
        }
    }

    /// Adds the transforms between two marks of another plan.
    pub fn add_transforms(&mut self, other: &Plan, start: Mark, end: Mark) {
        self.transforms.extend_from_slice(&other.transforms[start.transforms..end.transforms]);
        self.levels.extend_from_slice(&other.levels[start.levels..end.levels]);
    }

    /// Removes everything behind a mark.
    pub fn truncate(&mut self, mark: Mark) {
        self.partitions.truncate(mark.partitions);
        self.blocks.truncate(mark.blocks);
        self.palettes.truncate(mark.palettes);
        self.transforms.truncate(mark.transforms);
        self.levels.truncate(mark.levels);
    }

    /// Removes everything between two marks.
    pub fn remove(&mut self, start: Mark, end: Mark) {
        self.partitions.drain(start.partitions..end.partitions);
        self.blocks.drain(start.blocks..end.blocks);
        self.palettes.drain(start.palettes..end.palettes);
        self.transforms.drain(start.transforms..end.transforms);
        self.levels.drain(start.levels..end.levels);
    }

    /// The blocks behind a mark.
    pub fn blocks_from(&self, mark: Mark) -> &[PlannedBlock] {
        &self.blocks[mark.blocks..]
    }

    /// The numbers of the blocks behind a mark.
    pub fn block_numbers_from(&self, mark: Mark) -> Range<usize> {
        mark.blocks..self.blocks.len()
    }

    /// Goes through the plan, from a mark on.
    pub fn read_from(&self, mark: Mark) -> PlanReader<'_> {
        PlanReader {
            partitions: &self.partitions[mark.partitions..],
            blocks: &self.blocks[mark.blocks..],
            palettes: &self.palettes[mark.palettes..],
            transforms: &self.transforms[mark.transforms..],
            levels: &self.levels[mark.levels..],
        }
    }

    pub fn read(&self) -> PlanReader<'_> {
        PlanReader {
            partitions: &self.partitions,
            blocks: &self.blocks,
            palettes: &self.palettes,
            transforms: &self.transforms,
            levels: &self.levels,
        }
    }
}

/// The rest of a plan.
pub(super) struct PlanReader<'a> {
    partitions: &'a [Partition],
    blocks: &'a [PlannedBlock],
    palettes: &'a [Palette],
    transforms: &'a [PlannedTransform],
    levels: &'a [i32],
}

/// Takes the first item from a list.
fn take<'a, T>(list: &mut &'a [T]) -> &'a T {
    let (first, rest) = list.split_first().expect("the plan describes everything");
    *list = rest;
    first
}

impl<'a> PlanReader<'a> {
    pub fn partition(&mut self) -> Partition {
        *take(&mut self.partitions)
    }

    pub fn block(&mut self) -> &'a PlannedBlock {
        take(&mut self.blocks)
    }

    /// The palettes of a block for luma and for the color planes.
    pub fn palettes(&mut self, block: &PlannedBlock) -> [Option<&'a Palette>; 2] {
        block.palette_sizes.map(|size| (size > 0).then(|| take(&mut self.palettes)))
    }

    /// The type of the next transform, and its levels.
    pub fn transform(&mut self) -> (TxType, &'a [i32]) {
        let transform = take(&mut self.transforms);
        let (levels, rest) = self.levels.split_at(usize::from(transform.count));
        self.levels = rest;
        (transform.kind, levels)
    }
}

/// A square part of a superblock with `1 << log2` samples on each side. The position is in units
/// of 4 luma samples.
#[derive(Clone, Copy, Debug)]
pub(super) struct Square {
    pub row: usize,
    pub column: usize,
    pub log2: usize,
}

impl Square {
    /// The length of the sides in units of 4 samples.
    pub fn length4(self) -> usize {
        1 << (self.log2 - 2)
    }

    pub fn is_inside(self, frame_size: &FrameSize) -> bool {
        self.row < frame_size.mi_rows && self.column < frame_size.mi_cols
    }

    /// Whether the lower half and the right half start inside of the frame.
    pub fn has_halves(self, frame_size: &FrameSize) -> (bool, bool) {
        let half = self.length4() / 2;
        (self.row + half < frame_size.mi_rows, self.column + half < frame_size.mi_cols)
    }

    pub fn quarters(self) -> [Square; 4] {
        let half = self.length4() / 2;
        [(0, 0), (0, half), (half, 0), (half, half)].map(|(row, column)| Square {
            row: self.row + row,
            column: self.column + column,
            log2: self.log2 - 1,
        })
    }

    /// The positions and sizes of the blocks of a partition that start inside of the frame.
    pub fn blocks(
        self,
        partition: Partition,
        frame_size: &FrameSize,
    ) -> impl Iterator<Item = (usize, usize, BlockSize)> {
        let end = (frame_size.mi_rows, frame_size.mi_cols);
        partition.parts().iter().filter_map(move |part| {
            let position = |start: usize, quarters: usize| start + quarters * self.length4() / 4;
            let (row, column) = (position(self.row, part.row), position(self.column, part.column));
            let size = BlockSize::from_log2(self.log2 - part.width, self.log2 - part.height)?;
            (row < end.0 && column < end.1).then_some((row, column, size))
        })
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    /// A block that is the same as in another frame, except for its coefficients.
    pub fn inter_block(
        (row, column): (usize, usize),
        size: BlockSize,
        (shift_x, shift_y): (usize, usize),
    ) -> PlannedBlock {
        let global = InterMode {
            mode: mode::GLOBAL_MV,
            references: [1, -1],
            mv: [Mv::ZERO; 2],
            predicted: [Mv::ZERO; 2],
            index: 0,
            filters: [0; 2],
            motion_mode: MotionMode::Simple,
            motion_modes: 1,
            warp: None,
            contexts: ModeContexts::default(),
        };
        PlannedBlock {
            row,
            column,
            size,
            has_chroma: true,
            uv_size: size.subsampled(shift_x, shift_y).expect("a valid size"),
            tx_size: size.max_tx_size(),
            is_lossless: false,
            luma: IntraMode::default(),
            chroma: IntraMode::default(),
            cfl_alpha: [0; 2],
            palette_sizes: [0; 2],
            skip: false,
            skip_mode: false,
            segment: 0,
            inter: Some(global),
            tx_splits: 0,
            is_part: false,
        }
    }

    #[test]
    fn only_large_blocks_have_parts() {
        for (shifts, uv_size) in
            [((0, 0), BlockSize::B64x64), ((1, 0), BlockSize::B32x64), ((1, 1), BlockSize::B32x32)]
        {
            let block = inter_block((32, 48), BlockSize::B128x64, shifts);
            let parts: Vec<PlannedBlock> =
                PlannedBlock { tx_splits: 0x1d01, ..block }.parts().collect();
            let places = parts.iter().map(|part| (part.row, part.column, part.tx_splits));
            assert!(places.eq([(32, 48, 0x01), (32, 64, 0x1d)]), "{shifts:?}");
            for part in parts {
                assert!(part.is_part && !part.is_large() && part.size == BlockSize::B64x64);
                assert_eq!((part.uv_size, part.whole_size(1)), (uv_size, BlockSize::B128x128));
            }
            let usual = inter_block((32, 48), BlockSize::B64x32, (0, 0));
            let parts: Vec<PlannedBlock> = usual.parts().collect();
            assert!(parts.len() == 1 && !parts[0].is_part && parts[0].size == usual.size);
        }
        let places = inter_block((0, 32), BlockSize::B128x128, (1, 1)).parts();
        assert!(places.map(|part| (part.row, part.column)).eq([
            (0, 32),
            (0, 48),
            (16, 32),
            (16, 48)
        ]));
    }
}
