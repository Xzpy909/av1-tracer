//! Reading tiles, the parts of a frame that do not depend on each other.
//!
//! This finds out everything about the blocks. Their samples are made later, by `draw`.
//!
//! All positions called `row` and `column` are in units of 4 luma samples and start at the corner
//! of the frame, unless a comment says something else.

pub(crate) mod candidates;
pub(crate) mod coefficients;
mod copies;
mod inter_modes;
mod levels;
pub(crate) mod modes;
pub(crate) mod neighbors;
pub(crate) mod palette;
mod plan;
pub(crate) mod restoration;
pub(crate) mod scaling;

use crate::block::{flag, mode, neighbors, BlockInfo, BlockSize, TxSize};
use crate::cdf::Cdfs;
use crate::error::{DecodeError, Result};
use crate::grid::Grid;
use crate::header::{FrameHeader, SequenceHeader};
use crate::motion::{MotionField, SavingRules};
use crate::predict::inter::Scale;
use crate::symbol::SymbolDecoder;
use crate::transform::{Transform, TxType};
pub(crate) use candidates::WarpSamples;
use candidates::{Located, Surroundings};
pub(crate) use inter_modes::{Compound, InterIntra, MotionMode};
use levels::{AllLevelRows, Levels};
use neighbors::Neighbors;
use palette::Palettes;
pub(crate) use plan::{
    palette_areas, Coefficient, Overlap, Plan, PlannedBlock, PlannedTransform, TransformPart,
};
pub(crate) use restoration::{RestorationFilter, RestorationUnit};
use scaling::Factors;
use std::mem::take;
use std::ops::Range;

/// What all tiles of a frame have in common.
pub(crate) struct FrameContext<'a> {
    pub sequence: &'a SequenceHeader,
    pub header: &'a FrameHeader,
    /// The probabilities at the start of each tile.
    pub cdfs: &'a Cdfs,
    /// The segments of the blocks in an earlier frame.
    pub previous_segments: Option<&'a Grid<u8>>,
    /// How much larger the reference frames are, by their numbers. The first is not used.
    pub scales: [Scale; 8],
    /// Motion that is expected from earlier frames.
    pub motion_field: Option<&'a MotionField>,
    /// Which motion later frames can use.
    pub saving_rules: &'a SavingRules,
}

/// How many rows and columns away from a block its neighbors can lie that are looked at. This is for
/// finding motion vectors.
const BLOCKS_AWAY: usize = 5;

/// What the blocks along an edge leave behind for the next ones. There is one entry for every 4
/// samples of a plane.
#[derive(Default)]
struct Edge {
    /// For each plane, what the transforms leave behind, see `coefficients::edge_value`.
    coefficients: [Vec<u8>; 3],
    /// The width of the transforms above, or the height of those to the left. For skipped inter
    /// blocks it is the size of the block.
    tx_sizes: Vec<u8>,
    /// Whether the segment was the predicted one.
    segment_predicted: Vec<bool>,
    /// Palettes for luma and for the first color plane.
    palettes: [Vec<[u16; 8]>; 2],
    /// Where the edge starts, for each plane.
    start: [usize; 3],
}

impl Edge {
    fn new(length: usize, start: usize, shift: usize) -> Self {
        Edge {
            coefficients: [0; 3].map(|_| vec![0; length]),
            tx_sizes: vec![64; length],
            segment_predicted: vec![false; length],
            palettes: [0; 2].map(|_| vec![[0; 8]; length]),
            start: [start, start >> shift, start >> shift],
        }
    }

    /// Starts again at another place.
    fn restart(&mut self, start: usize, shift: usize) {
        self.coefficients.iter_mut().for_each(|c| c.fill(0));
        self.tx_sizes.fill(64);
        self.segment_predicted.fill(false);
        self.start = [start, start >> shift, start >> shift];
    }

    /// Where to find the entry for a position in a plane.
    fn index(&self, plane: usize, position: usize) -> usize {
        position - self.start[plane]
    }
}

/// Sets some values in a row. Their number is a power of two, and the first one lies at a multiple
/// of it. The same is true for the end of `values`, for 8 at a time.
///
/// Most often there are only a few, but how many is hard to predict. So up to 8 are changed without
/// any decision.
#[inline(always)]
fn set_few(values: &mut [u8], start: usize, count: usize, value: u8) {
    if count > 8 {
        values[start..start + count].as_chunks_mut().0.fill([value; 8]);
        return;
    }
    let first = start & !7;
    let all: &mut [u8; 8] = (&mut values[first..first + 8]).try_into().expect("there are 8");
    let changed = (u64::MAX >> (64 - 8 * count)) << (8 * (start - first));
    let new = u64::from_le_bytes([value; 8]);
    *all = (u64::from_le_bytes(*all) & !changed | new & changed).to_le_bytes();
}

/// A tile that is being read. After each row of superblocks, another thread can go on with it.
pub(crate) struct Tile {
    rows: Range<usize>,
    columns: Range<usize>,
    /// Where the next row starts.
    next: usize,
    /// How many blocks, transforms and coefficients the last one had.
    counts: [usize; 3],
    /// Without the data.
    symbols: SymbolDecoder<'static>,
    cdfs: Box<Cdfs>,
    /// The probabilities of levels, which are not up to date in `cdfs`.
    level_rows: Box<AllLevelRows>,
    /// The block at each place of the current row of superblocks, and of some rows above.
    blocks: Grid<BlockInfo>,
    above: Edge,
    left: Edge,
    /// How many rows of the current superblocks have been decoded, for each column.
    decoded_rows: Vec<u8>,
    quantizer_index: u8,
    delta_lf: [i8; 4],
    /// The filters of the last restoration units in each plane.
    restoration: [restoration::Previous; 3],
    /// The transform types in the current superblock.
    tx_types: Grid<TxType>,
    palettes: Box<Palettes>,
    levels: Box<Levels>,
    factors: Box<Factors>,
}

/// The state while reading a row of superblocks in a tile, most of which is in [`Tile`].
struct Reader<'a> {
    frame: &'a FrameContext<'a>,
    rows: Range<usize>,
    columns: Range<usize>,
    /// How much smaller the color planes are, as powers of two.
    shift_x: usize,
    shift_y: usize,
    /// The number of planes.
    planes: usize,
    /// Whether blocks tell which directional filter they need.
    has_cdef: bool,

    symbols: SymbolDecoder<'a>,
    cdfs: &'a mut Cdfs,
    level_rows: &'a mut AllLevelRows,
    /// What is needed to make the samples of the row.
    plan: Plan,
    blocks: Grid<BlockInfo>,
    above: Edge,
    left: Edge,
    decoded_rows: Vec<u8>,
    /// Whether the next block may change the quantizer and the loop filter.
    read_deltas: bool,
    quantizer_index: u8,
    delta_lf: [i8; 4],
    restoration: &'a mut [restoration::Previous; 3],
    tx_types: Grid<TxType>,
    palettes: &'a mut Palettes,
    levels: &'a mut Levels,
    factors: &'a mut Factors,
}

/// The block that is being read.
struct Block {
    row: usize,
    column: usize,
    /// What will be kept about the block.
    info: BlockInfo,
    neighbors: Neighbors,
    /// Whether the color planes are decoded with this block. Of several very small blocks, only
    /// the last one has them.
    has_chroma: bool,
    /// The size of the block in the color planes.
    uv_size: BlockSize,
    lossless: bool,
    /// Whether the segment has a quantizer index above zero.
    has_quantizer: bool,
    /// The size of the last transform that was read.
    tx_size: TxSize,
    /// Where the plan has the luma transforms, if they are different.
    parts: Range<usize>,
    /// Changes of the prediction angle for luma and color, in steps of 3 degrees.
    angle_delta: [i8; 2],
    /// Whether a block next to this one uses a smooth mode, for luma and for color.
    has_smooth_neighbors: [bool; 2],
    filter_intra: Option<u8>,
    /// How strongly the color planes follow luma.
    cfl_alpha: [i8; 2],
    /// Whether the block is copied from an earlier part of the same frame.
    use_intrabc: bool,
    inter_intra: Option<InterIntra>,
    motion_mode: MotionMode,
    compound: Compound,
    /// Step sizes for each plane: for the first coefficient, and for all others.
    steps: [[u32; 2]; 3],
    /// Quantizer matrices for each plane, or 15 for none.
    matrix_levels: [u8; 3],
}

impl Block {
    fn located(&self) -> Located<'_> {
        Located { row: self.row, column: self.column, info: &self.info }
    }
}

impl Tile {
    /// Prepares to read a tile from its bytes.
    pub fn new(
        frame: &FrameContext,
        rows: Range<usize>,
        columns: Range<usize>,
        data: &[u8],
    ) -> Self {
        let (shift_x, shift_y) = frame.sequence.info.layout.shifts();
        let cdfs = Box::new(frame.cdfs.clone());
        Tile {
            next: rows.start,
            counts: [0; 3],
            symbols: SymbolDecoder::new(data, !frame.header.disable_cdf_update).with_data(&[]),
            level_rows: Box::new(AllLevelRows::new(&cdfs.coeffs)),
            cdfs,
            // Blocks may reach behind the edge of the frame.
            blocks: Grid::new(
                0..BLOCKS_AWAY + frame.sequence.superblock_size() / 4,
                columns.clone(),
                BlockInfo::default(),
            ),
            above: Edge::new(columns.len().next_multiple_of(32), columns.start, shift_x),
            left: Edge::new(32, rows.start, shift_y),
            decoded_rows: vec![0; columns.len().next_multiple_of(32)],
            quantizer_index: frame.header.quantization.base_index,
            delta_lf: [0; 4],
            restoration: Default::default(),
            tx_types: Grid::new(0..32, 0..32, TxType::DctDct),
            palettes: Default::default(),
            levels: Default::default(),
            factors: Default::default(),
            rows,
            columns,
        }
    }

    /// The part of the rows that was read, from 0 to 1.
    pub fn progress(&self) -> f32 {
        (self.next - self.rows.start) as f32 / self.rows.len() as f32
    }

    /// Reads the next row of superblocks. Its parts go to `plan`, which is empty. There must be one,
    /// which is so as long as the progress is below 1.
    pub fn read_row(&mut self, frame: &FrameContext, data: &[u8], mut plan: Plan) -> Result<Plan> {
        let (shift_x, shift_y) = frame.sequence.info.layout.shifts();
        let log2 = frame.sequence.superblock_size().ilog2() as usize;
        let (row, size) = (self.next, 1 << (log2 - 2));
        let has_motion = frame.header.frame_type.has_references();
        plan.start((row, size), (self.rows.clone(), self.columns.clone()), has_motion, self.counts);
        self.left.restart(row, shift_y);
        self.decoded_rows.fill(0);
        self.move_blocks(row);
        let mut reader = Reader {
            frame,
            rows: self.rows.clone(),
            columns: self.columns.clone(),
            shift_x,
            shift_y,
            planes: frame.sequence.planes(),
            has_cdef: frame.sequence.cdef && !frame.header.coded_lossless && !frame.header.intrabc,
            symbols: self.symbols.with_data(data),
            cdfs: &mut self.cdfs,
            level_rows: &mut self.level_rows,
            plan,
            blocks: take(&mut self.blocks),
            above: take(&mut self.above),
            left: take(&mut self.left),
            decoded_rows: take(&mut self.decoded_rows),
            read_deltas: false,
            quantizer_index: self.quantizer_index,
            delta_lf: self.delta_lf,
            restoration: &mut self.restoration,
            tx_types: take(&mut self.tx_types),
            palettes: &mut self.palettes,
            levels: &mut self.levels,
            factors: &mut self.factors,
        };
        for column in self.columns.clone().step_by(size) {
            reader.read_deltas = frame.header.deltas.quantizer;
            reader.read_restoration_units(row, column, size);
            reader.decode_partition(row, column, log2)?;
        }
        let Reader { symbols, plan, blocks, above, left, decoded_rows, tx_types, .. } = reader;
        (self.quantizer_index, self.delta_lf) = (reader.quantizer_index, reader.delta_lf);
        (self.blocks, self.above, self.left) = (blocks, above, left);
        (self.decoded_rows, self.tx_types) = (decoded_rows, tx_types);
        self.symbols = symbols.with_data(&[]);
        self.counts = plan.counts();
        self.next = (row + size).min(self.rows.end);
        Ok(plan)
    }

    /// The probabilities after the last row.
    pub fn into_cdfs(mut self) -> Box<Cdfs> {
        self.level_rows.store(&mut self.cdfs.coeffs);
        self.cdfs
    }

    /// Uses the array of blocks for the superblocks that start at a row. Keeps some rows above.
    fn move_blocks(&mut self, row: usize) {
        let count = BLOCKS_AWAY * self.blocks.stride();
        let blocks = self.blocks.data_mut();
        blocks.copy_within(blocks.len() - count.., 0);
        self.blocks.move_to(row, BLOCKS_AWAY);
    }
}

impl Reader<'_> {
    /// How much smaller a plane is than luma, as powers of two.
    fn shifts(&self, plane: usize) -> (usize, usize) {
        if plane > 0 {
            (self.shift_x, self.shift_y)
        } else {
            (0, 0)
        }
    }

    /// What is known for the vectors of the next block.
    fn surroundings(&self) -> Surroundings<'_> {
        Surroundings {
            sequence: self.frame.sequence,
            header: self.frame.header,
            motion_field: self.frame.motion_field,
            rows: &self.rows,
            columns: &self.columns,
            blocks: &self.blocks,
            decoded_rows: Some(&self.decoded_rows),
        }
    }

    /// The block at a position, if it is in this tile.
    fn block_at(&self, row: Option<usize>, column: Option<usize>) -> Option<BlockInfo> {
        self.surroundings().block_at(row, column).copied()
    }

    /// Decodes a square of `1 << log2` samples, which may be split into smaller blocks.
    fn decode_partition(&mut self, row: usize, column: usize, log2: usize) -> Result<()> {
        let size = &self.frame.header.size;
        if row >= size.mi_rows || column >= size.mi_cols {
            return Ok(());
        }
        let half = (1 << (log2 - 2)) >> 1;
        let has_rows = row + half < size.mi_rows;
        let has_columns = column + half < size.mi_cols;
        let end = (size.mi_rows, size.mi_cols);
        let partition = if log2 < 3 {
            Partition::None
        } else {
            self.read_partition(row, column, log2, has_rows, has_columns)
        };
        if partition == Partition::Split {
            self.decode_partition(row, column, log2 - 1)?;
            self.decode_partition(row, column + half, log2 - 1)?;
            self.decode_partition(row + half, column, log2 - 1)?;
            return self.decode_partition(row + half, column + half, log2 - 1);
        }
        for part in partition.parts() {
            let (row, column) = (row + part.row * half / 2, column + part.column * half / 2);
            if row < end.0 && column < end.1 {
                let size = BlockSize::from_log2(log2 - part.width, log2 - part.height);
                let size = size.ok_or(DecodeError::Invalid("block with impossible size"))?;
                self.decode_block(row, column, size)?;
            }
        }
        Ok(())
    }

    fn read_partition(
        &mut self,
        row: usize,
        column: usize,
        log2: usize,
        has_rows: bool,
        has_columns: bool,
    ) -> Partition {
        use Partition::*;
        if !has_rows && !has_columns {
            return Split;
        }
        let around = self.surroundings();
        let above = around.block_at(row.checked_sub(1), Some(column));
        let above = above.is_some_and(|b| b.size.width_log2() < log2);
        let left = around.block_at(Some(row), column.checked_sub(1));
        let left = left.is_some_and(|b| b.size.height_log2() < log2);
        let context = usize::from(left) * 2 + usize::from(above);
        let modes = &mut self.cdfs.modes;
        if has_rows && has_columns {
            const ALL: [Partition; 10] = [
                None,
                Horizontal,
                Vertical,
                Split,
                HorizontalA,
                HorizontalB,
                VerticalA,
                VerticalB,
                Horizontal4,
                Vertical4,
            ];
            return ALL[match log2 {
                3 => self.symbols.symbol(&mut modes.partition_8[context]),
                7 => self.symbols.symbol(&mut modes.partition_128[context]),
                _ => self.symbols.symbol(&mut modes.partition_16_to_64[log2 - 4][context]),
            }];
        }
        let cdf: &[u16] = match log2 {
            3 => &modes.partition_8[context],
            7 => &modes.partition_128[context],
            _ => &modes.partition_16_to_64[log2 - 4][context],
        };
        let probability = split_probability(cdf, has_columns);
        match (self.symbols.flag_with(probability), has_columns) {
            (true, _) => Split,
            (false, true) => Horizontal,
            (false, false) => Vertical,
        }
    }

    fn decode_block(&mut self, row: usize, column: usize, size: BlockSize) -> Result<()> {
        let (width, height) = (size.width4(), size.height4());
        let (shift_x, shift_y) = (self.shift_x, self.shift_y);
        // Very small blocks share their color samples with the ones to the left and above.
        let shares_x = width == 1 && shift_x > 0;
        let shares_y = height == 1 && shift_y > 0;
        let has_chroma =
            self.planes > 1 && !(shares_x && column % 2 == 0) && !(shares_y && row % 2 == 0);
        let uv_size = size
            .subsampled(shift_x, shift_y)
            .ok_or(DecodeError::Invalid("block size does not fit the chroma format"))?;
        let mut block = Block {
            row,
            column,
            info: BlockInfo::default(),
            neighbors: self.surroundings().neighbors(row, column),
            has_chroma,
            uv_size,
            lossless: false,
            has_quantizer: false,
            tx_size: TxSize::T4x4,
            parts: 0..0,
            angle_delta: [0; 2],
            has_smooth_neighbors: [false; 2],
            filter_intra: None,
            cfl_alpha: [0; 2],
            use_intrabc: false,
            inter_intra: None,
            motion_mode: MotionMode::default(),
            compound: Compound::default(),
            steps: [[0; 2]; 3],
            matrix_levels: [15; 3],
        };
        // `info` is copied from somewhere else as a whole, which would have to wait for this.
        block.info.size = size;
        self.read_mode_info(&mut block)?;
        if block.info.palette_sizes() != [0; 2] {
            self.read_palette_colors(&block);
        }
        self.read_tx_sizes(&mut block);
        block.has_smooth_neighbors = self.has_smooth_neighbors(&block);
        if block.info.has(flag::SKIP) {
            self.reset_coefficient_contexts(&block);
        }
        let frame_size = &self.frame.header.size;
        let rows = row..(row + height).min(frame_size.mi_rows);
        let columns = column..(column + width).min(frame_size.mi_cols);
        self.keep_block(rows.clone(), columns.clone(), block.info);
        if self.frame.header.frame_type.has_references() {
            // Of very small blocks, only the last one of four counts.
            let rows = rows.start / 2..rows.end / 2;
            let columns = columns.start / 2..columns.end / 2;
            let motion = self.frame.saving_rules.motion(&block.info);
            self.plan.motion.fill(rows, columns, motion);
        }
        let end = row % (self.frame.sequence.superblock_size() / 4) + height;
        set_few(&mut self.decoded_rows, column - self.columns.start, width, end as u8);
        self.plan.add_block(&block);
        self.plan.add_palettes(&block, self.palettes);
        if block.motion_mode == MotionMode::Overlapped {
            self.add_overlaps(&block);
        }
        if !block.info.has(flag::SKIP) {
            self.set_quantizer(&mut block);
        }
        if !(block.info.has(flag::SKIP) && block.info.has(flag::INTER)) {
            self.read_transforms(&block);
        }
        Ok(())
    }

    /// Keeps a block for the next ones. They only look at its last rows and columns, so the middle of
    /// large blocks is left out.
    fn keep_block(&mut self, rows: Range<usize>, columns: Range<usize>, info: BlockInfo) {
        let middle = rows.end.saturating_sub(BLOCKS_AWAY).max(rows.start);
        if columns.len() <= 8 || middle == rows.start {
            self.blocks.fill(rows, columns, info);
            return;
        }
        self.blocks.fill(rows.start..middle, columns.end - 8..columns.end, info);
        self.blocks.fill(middle..rows.end, columns, info);
    }

    /// Whether a block next to this one uses a smooth mode, for luma and for color. Most modes do not
    /// depend on this.
    fn has_smooth_neighbors(&self, block: &Block) -> [bool; 2] {
        let (info, place) = (&block.info, (block.row, block.column));
        if !self.frame.sequence.intra_edge_filter || info.has(flag::INTER) {
            return [false; 2];
        }
        let modes = [info.mode, info.uv_mode()];
        [0, 1].map(|plane| {
            mode::is_directional(modes[plane])
                && neighbors(place, self.shifts(plane))
                    .into_iter()
                    .filter_map(|(row, column)| self.block_at(row, column))
                    .any(|other| other.is_smooth(plane))
        })
    }

    /// Adds the neighbors whose vectors are used along the edges of a block.
    fn add_overlaps(&mut self, block: &Block) {
        let size = block.info.size;
        let frame_size = &self.frame.header.size;
        for (is_above, length, rest) in [
            (true, size.width4(), frame_size.mi_cols - block.column),
            (false, size.height4(), frame_size.mi_rows - block.row),
        ] {
            let (mut start, mut count) = (0, 0);
            while count < length.ilog2().min(4) && start < length.min(rest) {
                let place = match is_above {
                    true => (block.row.checked_sub(1), Some((block.column + start) | 1)),
                    false => (Some((block.row + start) | 1), block.column.checked_sub(1)),
                };
                let Some(info) = self.block_at(place.0, place.1) else { break };
                let side = if is_above { info.size.width4() } else { info.size.height4() };
                let length = side.clamp(2, 16);
                if !info.is_intra() {
                    count += 1;
                    let (start, length) = (start as u8, length as u8);
                    self.plan.add_overlap(Overlap { is_above, start, length, info });
                }
                start += length;
            }
        }
    }

    /// Skipped blocks have no coefficients.
    fn reset_coefficient_contexts(&mut self, block: &Block) {
        let size = block.info.size;
        for plane in 0..if block.has_chroma { 3 } else { 1 } {
            let (shift_x, shift_y) = self.shifts(plane);
            let size = if plane > 0 { block.uv_size } else { size };
            let start = self.above.index(plane, block.column >> shift_x);
            set_few(&mut self.above.coefficients[plane], start, size.width4(), 0);
            let start = self.left.index(plane, block.row >> shift_y);
            set_few(&mut self.left.coefficients[plane], start, size.height4(), 0);
        }
    }

    /// Goes through the transforms of a block and reads their coefficients.
    fn read_transforms(&mut self, block: &Block) {
        let size = block.info.size;
        let planes = if block.has_chroma { 3 } else { 1 };
        let mut parts = block.parts.clone();
        // Large blocks are divided into parts of 64x64 samples.
        for chunk_row in (0..size.height4()).step_by(16) {
            for chunk_column in (0..size.width4()).step_by(16) {
                let chunk = (chunk_row, chunk_column);
                if block.parts.is_empty() {
                    self.read_chunk(block, 0, chunk);
                } else {
                    self.read_parts(block, &mut parts, chunk);
                }
                for plane in 1..planes {
                    self.read_chunk(block, plane, chunk);
                }
            }
        }
    }

    /// Reads the transforms of one plane in up to 64x64 luma samples. The position is the one
    /// inside the block.
    fn read_chunk(
        &mut self,
        block: &Block,
        plane: usize,
        (chunk_row, chunk_column): (usize, usize),
    ) {
        let (shift_x, shift_y) = self.shifts(plane);
        let block_size = if plane > 0 { block.uv_size } else { block.info.size };
        let row = (block.row + chunk_row) >> shift_y;
        let column = (block.column + chunk_column) >> shift_x;
        let rows = row..row + block_size.height4().min(16 >> shift_y);
        let columns = column..column + block_size.width4().min(16 >> shift_x);
        let tx_size = match plane {
            0 => block.tx_size,
            _ if block.lossless => TxSize::T4x4,
            _ => block_size.uv_tx_size(),
        };
        for y in rows.step_by(tx_size.height4()) {
            for x in columns.clone().step_by(tx_size.width4()) {
                self.read_transform(block, plane, (y, x), tx_size);
            }
        }
    }

    /// Reads the luma transforms of a block that is divided into different ones, in the same area.
    /// Takes them from `parts`.
    fn read_parts(
        &mut self,
        block: &Block,
        parts: &mut Range<usize>,
        (chunk_row, chunk_column): (usize, usize),
    ) {
        while let Some(&TransformPart { row, column, size }) =
            self.plan.parts[parts.clone()].first()
        {
            let (row, column) = (usize::from(row), usize::from(column));
            if row & !15 != chunk_row || column & !15 != chunk_column {
                return;
            }
            parts.next();
            self.read_transform(block, 0, (block.row + row, block.column + column), size);
        }
    }

    /// Reads a transform. The position is in units of 4 samples of the plane.
    fn read_transform(
        &mut self,
        block: &Block,
        plane: usize,
        (row, column): (usize, usize),
        size: TxSize,
    ) {
        let (shift_x, shift_y) = self.shifts(plane);
        let frame_size = &self.frame.header.size;
        if row >= frame_size.mi_rows >> shift_y || column >= frame_size.mi_cols >> shift_x {
            return;
        }
        let coded = match block.info.has(flag::SKIP) {
            true => None,
            false => self.read_coefficients(block, plane, (row, column), size),
        };
        if coded.is_none() && block.info.has(flag::INTER) {
            return;
        }
        let coded = coded.unwrap_or_default();
        self.plan.add_transform(PlannedTransform {
            plane: plane as u8,
            transform: Transform {
                size,
                kind: coded.kind,
                columns: coded.columns as u8,
                rows: coded.rows as u8,
            },
            row: row as u16,
            column: column as u16,
            count: coded.count as u16,
        });
    }

    /// Finds the step sizes for the coefficients of a block.
    fn set_quantizer(&self, block: &mut Block) {
        use crate::tables::quantizer::{AC, DC};
        let header = self.frame.header;
        let quantization = &header.quantization;
        let segment = block.info.segment_id;
        let base = header.segmentation.quantizer_index(segment, quantization.base_index);
        block.has_quantizer = base > 0;
        let index = header.segmentation.quantizer_index(segment, self.quantizer_index);
        let depth = usize::from(self.frame.sequence.info.bit_depth - 8) / 2;
        for plane in 0..self.planes {
            let find = |table: &[[u16; 256]; 3], delta: i8| {
                let index = (i32::from(index) + i32::from(delta)).clamp(0, 255);
                u32::from(table[depth][index as usize])
            };
            block.steps[plane] =
                [find(&DC, quantization.dc_delta[plane]), find(&AC, quantization.ac_delta[plane])];
            block.matrix_levels[plane] = match quantization.matrix_levels {
                Some(levels) if !block.lossless => levels[plane],
                _ => 15,
            };
        }
    }
}

/// At the edge of the frame the choice is only whether to split further. The probability for that
/// comes from those of the partitions that divide the block in this direction.
pub(crate) fn split_probability(cdf: &[u16], has_columns: bool) -> u32 {
    use Partition::*;
    let parts: [Partition; 6] = if has_columns {
        [Vertical, Split, HorizontalA, VerticalA, VerticalB, Vertical4]
    } else {
        [Horizontal, Split, HorizontalA, HorizontalB, VerticalA, Horizontal4]
    };
    let symbols = cdf.len() - 1;
    let parts = parts.into_iter().map(|p| p as usize).filter(|&p| p < symbols);
    parts.map(|p| u32::from(cdf[p - 1]) - u32::from(cdf[p])).sum()
}

/// How a square is split into blocks. The variants with `A` and `B` split one of the halves again.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Partition {
    None,
    Horizontal,
    Vertical,
    Split,
    HorizontalA,
    HorizontalB,
    VerticalA,
    VerticalB,
    Horizontal4,
    Vertical4,
}

/// A block that is a part of a square.
#[derive(Clone, Copy)]
pub(crate) struct Part {
    /// The position in units of 1/4 of the square.
    pub row: usize,
    pub column: usize,
    /// How often the width and height of the square are halved.
    pub width: usize,
    pub height: usize,
}

impl Partition {
    /// The blocks of a square in their order. Those that start behind the end of the frame do not
    /// exist.
    pub fn parts(self) -> &'static [Part] {
        const fn part(row: usize, column: usize, width: usize, height: usize) -> Part {
            Part { row, column, width, height }
        }
        /// The halves of the square, and its quarters
        const UPPER: Part = part(0, 0, 0, 1);
        const LOWER: Part = part(2, 0, 0, 1);
        const LEFT: Part = part(0, 0, 1, 0);
        const RIGHT: Part = part(0, 2, 1, 0);
        const QUARTERS: [Part; 4] =
            [part(0, 0, 1, 1), part(0, 2, 1, 1), part(2, 0, 1, 1), part(2, 2, 1, 1)];
        const PARTS: [&[Part]; 10] = [
            &[part(0, 0, 0, 0)],
            &[UPPER, LOWER],
            &[LEFT, RIGHT],
            &QUARTERS,
            &[QUARTERS[0], QUARTERS[1], LOWER],
            &[UPPER, QUARTERS[2], QUARTERS[3]],
            &[QUARTERS[0], QUARTERS[2], RIGHT],
            &[LEFT, QUARTERS[1], QUARTERS[3]],
            &[part(0, 0, 0, 2), part(1, 0, 0, 2), part(2, 0, 0, 2), part(3, 0, 0, 2)],
            &[part(0, 0, 2, 0), part(0, 1, 2, 0), part(0, 2, 2, 0), part(0, 3, 2, 0)],
        ];
        PARTS[self as usize]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sets_a_few_values() {
        for count in [1, 2, 4, 8, 16, 32] {
            for start in (0..32).step_by(count) {
                let mut values: [u8; 32] = std::array::from_fn(|i| i as u8);
                set_few(&mut values, start, count, 77);
                for (i, &value) in values.iter().enumerate() {
                    let is_inside = (start..start + count).contains(&i);
                    assert_eq!(value, if is_inside { 77 } else { i as u8 }, "{count} at {start}");
                }
            }
        }
    }
}
