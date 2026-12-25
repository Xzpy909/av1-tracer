//! What the encoder has decided about the blocks of a tile, until it is written.

use crate::block::{BlockInfo, BlockSize, TxSize};
use crate::header::FrameSize;
use crate::predict::intra::IntraMode;
use crate::tile::Partition;
use crate::transform::TxType;

/// The blocks of a part of a tile, in the order in which they are written.
#[derive(Default)]
pub(super) struct Plan {
    /// How each square is split. The ones inside of a square follow directly after it.
    pub partitions: Vec<Partition>,
    pub blocks: Vec<PlannedBlock>,
    /// The transforms of all blocks. Those that start outside of the frame are left out.
    pub transforms: Vec<PlannedTransform>,
    /// The levels of all transforms, in the order of the scan.
    pub levels: Vec<i32>,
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
    /// The size of the luma transforms.
    pub tx_size: TxSize,
    pub luma: IntraMode,
    pub chroma: IntraMode,
    /// How strongly the color planes follow luma, in units of 1/8.
    pub cfl_alpha: [i8; 2],
    /// Whether there are no coefficients at all.
    pub skip: bool,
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
    transforms: usize,
    levels: usize,
}

impl PlannedBlock {
    /// What the filters and other blocks need to know.
    pub fn info(&self) -> BlockInfo {
        BlockInfo {
            size: self.size,
            mode: self.luma.mode,
            uv_mode: self.chroma.mode,
            skip: self.skip,
            is_decoded: true,
            ..BlockInfo::default()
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

    /// The size of the transforms in a plane.
    pub fn plane_tx_size(&self, plane: usize) -> TxSize {
        if plane > 0 {
            self.uv_size.uv_tx_size()
        } else {
            self.tx_size
        }
    }

    /// The number of planes that belong to the block, given how many there are.
    pub fn planes(&self, all: usize) -> usize {
        if self.has_chroma {
            all
        } else {
            1
        }
    }

    /// The rows and columns of the transforms in a plane, in units of 4 samples of that plane.
    /// Transforms that start outside of the frame are left out.
    pub fn transforms(
        &self,
        plane: usize,
        (shift_x, shift_y): (usize, usize),
        frame_size: &FrameSize,
    ) -> impl Iterator<Item = (usize, usize)> {
        let (size, tx_size) = (self.plane_size(plane), self.plane_tx_size(plane));
        let (row, column) = (self.row >> shift_y, self.column >> shift_x);
        let end_row = (row + size.height4()).min(frame_size.mi_rows >> shift_y);
        let end_column = (column + size.width4()).min(frame_size.mi_cols >> shift_x);
        let columns = (column..end_column).step_by(tx_size.width4());
        let rows = (row..end_row).step_by(tx_size.height4());
        rows.flat_map(move |row| columns.clone().map(move |column| (row, column)))
    }
}

impl Plan {
    /// The end of the plan as it is now.
    pub fn mark(&self) -> Mark {
        Mark {
            partitions: self.partitions.len(),
            blocks: self.blocks.len(),
            transforms: self.transforms.len(),
            levels: self.levels.len(),
        }
    }

    /// Removes everything behind a mark.
    pub fn truncate(&mut self, mark: Mark) {
        self.partitions.truncate(mark.partitions);
        self.blocks.truncate(mark.blocks);
        self.transforms.truncate(mark.transforms);
        self.levels.truncate(mark.levels);
    }

    /// Removes everything between two marks.
    pub fn remove(&mut self, start: Mark, end: Mark) {
        self.partitions.drain(start.partitions..end.partitions);
        self.blocks.drain(start.blocks..end.blocks);
        self.transforms.drain(start.transforms..end.transforms);
        self.levels.drain(start.levels..end.levels);
    }

    /// The number of blocks behind a mark.
    pub fn blocks_from(&self, mark: Mark) -> usize {
        self.blocks.len() - mark.blocks
    }

    /// The sum of the sizes of all levels behind a mark.
    pub fn sum_from(&self, mark: Mark) -> u64 {
        self.levels[mark.levels..].iter().map(|level| u64::from(level.unsigned_abs())).sum()
    }

    /// Goes through the plan, from a mark on.
    pub fn read_from(&self, mark: Mark) -> PlanReader<'_> {
        PlanReader {
            partitions: &self.partitions[mark.partitions..],
            blocks: &self.blocks[mark.blocks..],
            transforms: &self.transforms[mark.transforms..],
            levels: &self.levels[mark.levels..],
        }
    }

    pub fn read(&self) -> PlanReader<'_> {
        PlanReader {
            partitions: &self.partitions,
            blocks: &self.blocks,
            transforms: &self.transforms,
            levels: &self.levels,
        }
    }
}

/// The rest of a plan.
pub(super) struct PlanReader<'a> {
    partitions: &'a [Partition],
    blocks: &'a [PlannedBlock],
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
