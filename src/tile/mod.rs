//! Decoding tiles, the parts of a frame that do not depend on each other.
//!
//! All positions called `row` and `column` are in units of 4 luma samples and start at the corner
//! of the frame, unless a comment says something else.

mod candidates;
pub(crate) mod coefficients;
mod compensation;
mod inter_modes;
pub(crate) mod modes;
mod palette;
mod residual;
mod restoration;

use crate::block::{BlockInfo, BlockSize, TxSize};
use crate::cdf::Cdfs;
use crate::error::{DecodeError, Result};
use crate::frame::Reference;
use crate::grid::Grid;
use crate::header::{FrameHeader, SequenceHeader};
use crate::motion::SavedMotion;
use crate::predict::inter::Scale;
use crate::predict::warp::Warp;
use crate::symbol::SymbolDecoder;
use crate::transform::{Coefficients, TxType};
use candidates::WarpSamples;
use coefficients::Levels;
use compensation::Predictions;
use inter_modes::{Compound, InterIntra, MotionMode};
use palette::Palettes;
pub(crate) use restoration::{RestorationFilter, RestorationUnit};
use std::ops::Range;

/// What all tiles of a frame have in common.
pub(crate) struct FrameContext<'a> {
    pub sequence: &'a SequenceHeader,
    pub header: &'a FrameHeader,
    /// The probabilities at the start of each tile.
    pub cdfs: &'a Cdfs,
    /// The segments of the blocks in an earlier frame.
    pub previous_segments: Option<&'a Grid<u8>>,
    /// The reference frames by their numbers. The first is not used.
    pub references: [Option<&'a Reference>; 8],
    pub scales: [Scale; 8],
    /// Motion of the whole frame that is more than a translation.
    pub global_warps: [Option<Warp>; 8],
    /// Motion that is expected from earlier frames, for each 8x8 luma samples.
    pub motion_field: Option<&'a Grid<SavedMotion>>,
}

/// What comes out of a tile, or of a whole frame.
pub(crate) struct Decoded {
    /// The samples of each plane.
    pub planes: Vec<Grid<u16>>,
    /// The block at each place.
    pub blocks: Grid<BlockInfo>,
    /// The luma transform at each place.
    pub tx_sizes: Grid<TxSize>,
    /// The filter chosen for each 64x64 samples, or -1 if all blocks there are skipped.
    pub cdef: Grid<i8>,
    pub restoration: Vec<RestorationUnit>,
}

impl Decoded {
    /// Makes room for a part of a frame. The sizes in samples are rounded up to whole
    /// superblocks, so blocks may reach behind the edge of the frame.
    pub fn new(sequence: &SequenceHeader, rows: Range<usize>, columns: Range<usize>) -> Self {
        let round_up = |range: &Range<usize>| range.start..range.end.next_multiple_of(32);
        let (all_rows, all_columns) = (round_up(&rows), round_up(&columns));
        let planes = (0..sequence.planes())
            .map(|plane| {
                let (x, y) = if plane > 0 { sequence.info.layout.shifts() } else { (0, 0) };
                let samples = |range: &Range<usize>, shift| {
                    (range.start * 4) >> shift..(range.end * 4) >> shift
                };
                Grid::new(samples(&all_rows, y), samples(&all_columns, x), 0)
            })
            .collect();
        let cdef_size = |range: &Range<usize>| range.start / 16..range.end / 16;
        Decoded {
            planes,
            blocks: Grid::new(rows.clone(), columns.clone(), BlockInfo::default()),
            tx_sizes: Grid::new(rows, columns, TxSize::T4x4),
            cdef: Grid::new(cdef_size(&all_rows), cdef_size(&all_columns), -1),
            restoration: Vec::new(),
        }
    }

    /// Copies a tile to its place in the frame.
    pub fn insert(&mut self, tile: Decoded) {
        for (plane, part) in self.planes.iter_mut().zip(&tile.planes) {
            plane.copy_from(part);
        }
        self.blocks.copy_from(&tile.blocks);
        self.tx_sizes.copy_from(&tile.tx_sizes);
        self.cdef.copy_from(&tile.cdef);
        self.restoration.extend(tile.restoration);
    }
}

/// What the blocks along an edge leave behind for the next ones. There is one entry for every 4
/// samples of a plane.
struct Edge {
    /// For each plane, the sum of the coefficients in bits 0 to 5 (at most 63). Bits 6 and 7 are
    /// 1 if the first coefficient is negative, and 2 if it is positive.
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

/// Which parts of the superblock can be used to predict others, for one plane. Each bit stands for
/// 4x4 samples. The first bit and the first row are for the samples around the superblock.
type DecodedParts = [u64; 34];

/// The state while decoding a tile.
pub(crate) struct Tile<'a> {
    frame: &'a FrameContext<'a>,
    rows: Range<usize>,
    columns: Range<usize>,
    /// How much smaller the color planes are, as powers of two.
    shift_x: usize,
    shift_y: usize,
    /// The number of planes.
    planes: usize,

    symbols: SymbolDecoder<'a>,
    cdfs: Box<Cdfs>,
    output: Decoded,
    above: Edge,
    left: Edge,

    /// Where the current superblock is.
    superblock: (usize, usize),
    decoded_parts: [DecodedParts; 3],
    /// Whether the next block may change the quantizer and the loop filter.
    read_deltas: bool,
    quantizer_index: u8,
    delta_lf: [i8; 4],
    /// The filters of the last restoration units in each plane.
    restoration: [restoration::Previous; 3],
    /// The transform types in the current superblock.
    tx_types: [[TxType; 32]; 32],

    palettes: Box<Palettes>,
    levels: Box<Levels>,
    coefficients: Coefficients,
    predictions: Predictions,
}

/// The block that is being decoded.
struct Block {
    row: usize,
    column: usize,
    /// What will be kept about the block.
    info: BlockInfo,
    /// The blocks next to the upper left corner, if they are in the same tile.
    above: Option<BlockInfo>,
    left: Option<BlockInfo>,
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
    /// Changes of the prediction angle for luma and color, in steps of 3 degrees.
    angle_delta: [i8; 2],
    filter_intra: Option<usize>,
    /// How strongly the color planes follow luma.
    cfl_alpha: [i8; 2],
    /// Whether the block is copied from an earlier part of the same frame.
    use_intrabc: bool,
    inter_intra: Option<InterIntra>,
    motion_mode: MotionMode,
    warp_samples: WarpSamples,
    compound: Compound,
    /// Step sizes for each plane: for the first coefficient, and for all others.
    steps: [[u32; 2]; 3],
    /// Quantizer matrices for each plane, or 15 for none.
    matrix_levels: [u8; 3],
}

impl<'a> Tile<'a> {
    /// Prepares to decode a tile from its bytes.
    pub fn new(
        frame: &'a FrameContext<'a>,
        rows: Range<usize>,
        columns: Range<usize>,
        data: &'a [u8],
    ) -> Self {
        let (shift_x, shift_y) = frame.sequence.info.layout.shifts();
        Tile {
            frame,
            shift_x,
            shift_y,
            planes: frame.sequence.planes(),
            symbols: SymbolDecoder::new(data, !frame.header.disable_cdf_update),
            cdfs: Box::new(frame.cdfs.clone()),
            output: Decoded::new(frame.sequence, rows.clone(), columns.clone()),
            above: Edge::new(columns.len().next_multiple_of(32), columns.start, shift_x),
            left: Edge::new(32, rows.start, shift_y),
            superblock: (rows.start, columns.start),
            decoded_parts: [[0; 34]; 3],
            read_deltas: false,
            quantizer_index: frame.header.quantization.base_index,
            delta_lf: [0; 4],
            restoration: Default::default(),
            tx_types: [[TxType::DctDct; 32]; 32],
            palettes: Default::default(),
            levels: Default::default(),
            coefficients: Coefficients::default(),
            predictions: Predictions::default(),
            rows,
            columns,
        }
    }

    /// Decodes the whole tile. Returns the result and the probabilities at the end.
    pub fn decode(mut self) -> Result<(Decoded, Box<Cdfs>)> {
        let log2 = if self.frame.sequence.superblock_128 { 7 } else { 6 };
        let size = 1 << (log2 - 2);
        for row in self.rows.clone().step_by(size) {
            self.left.restart(row, self.shift_y);
            for column in self.columns.clone().step_by(size) {
                self.superblock = (row, column);
                self.read_deltas = self.frame.header.deltas.quantizer;
                self.reset_decoded_parts(size);
                self.read_restoration_units(row, column, size);
                self.decode_partition(row, column, log2)?;
            }
        }
        Ok((self.output, self.cdfs))
    }

    /// At the start of a superblock, the parts above and to the left of it are known if they are
    /// in the same tile. The ones below on the left are not.
    fn reset_decoded_parts(&mut self, size: usize) {
        let (row, column) = self.superblock;
        for plane in 0..self.planes {
            let (shift_x, shift_y) = self.shifts(plane);
            let width = (self.columns.end - column) >> shift_x;
            let height = (self.rows.end - row) >> shift_y;
            let parts = &mut self.decoded_parts[plane];
            parts.fill(0);
            // The bit for the corner, and `width` bits after it
            parts[0] = (1 << (width.min((size >> shift_x) + 1) + 1)) - 1;
            parts[1..=height.min(size >> shift_y)].fill(1);
        }
    }

    /// How much smaller a plane is than luma, as powers of two.
    fn shifts(&self, plane: usize) -> (usize, usize) {
        if plane > 0 {
            (self.shift_x, self.shift_y)
        } else {
            (0, 0)
        }
    }

    /// The block at a position, if it is in this tile.
    fn block_at(&self, row: Option<usize>, column: Option<usize>) -> Option<BlockInfo> {
        let (row, column) = (row?, column?);
        let inside = self.rows.contains(&row) && self.columns.contains(&column);
        inside.then(|| self.output.blocks[(row, column)])
    }

    /// Decodes a square of `1 << log2` samples, which may be split into smaller blocks.
    fn decode_partition(&mut self, row: usize, column: usize, log2: usize) -> Result<()> {
        let size = &self.frame.header.size;
        if row >= size.mi_rows || column >= size.mi_cols {
            return Ok(());
        }
        let half = (1 << (log2 - 2)) >> 1;
        let quarter = half / 2;
        let has_rows = row + half < size.mi_rows;
        let has_columns = column + half < size.mi_cols;
        let end = (size.mi_rows, size.mi_cols);

        // Sizes with the sides halved once or twice
        let block = |width: usize, height: usize| {
            BlockSize::from_log2(log2 - width, log2 - height)
                .ok_or(DecodeError::Invalid("block with impossible size"))
        };
        let partition = if log2 < 3 {
            Partition::None
        } else {
            self.read_partition(row, column, log2, has_rows, has_columns)
        };
        match partition {
            Partition::None => self.decode_block(row, column, block(0, 0)?),
            Partition::Horizontal => {
                self.decode_block(row, column, block(0, 1)?)?;
                if has_rows {
                    self.decode_block(row + half, column, block(0, 1)?)?;
                }
                Ok(())
            }
            Partition::Vertical => {
                self.decode_block(row, column, block(1, 0)?)?;
                if has_columns {
                    self.decode_block(row, column + half, block(1, 0)?)?;
                }
                Ok(())
            }
            Partition::Split => {
                self.decode_partition(row, column, log2 - 1)?;
                self.decode_partition(row, column + half, log2 - 1)?;
                self.decode_partition(row + half, column, log2 - 1)?;
                self.decode_partition(row + half, column + half, log2 - 1)
            }
            Partition::HorizontalA => {
                self.decode_block(row, column, block(1, 1)?)?;
                self.decode_block(row, column + half, block(1, 1)?)?;
                self.decode_block(row + half, column, block(0, 1)?)
            }
            Partition::HorizontalB => {
                self.decode_block(row, column, block(0, 1)?)?;
                self.decode_block(row + half, column, block(1, 1)?)?;
                self.decode_block(row + half, column + half, block(1, 1)?)
            }
            Partition::VerticalA => {
                self.decode_block(row, column, block(1, 1)?)?;
                self.decode_block(row + half, column, block(1, 1)?)?;
                self.decode_block(row, column + half, block(1, 0)?)
            }
            Partition::VerticalB => {
                self.decode_block(row, column, block(1, 0)?)?;
                self.decode_block(row, column + half, block(1, 1)?)?;
                self.decode_block(row + half, column + half, block(1, 1)?)
            }
            Partition::Horizontal4 => {
                for i in 0..4 {
                    if i < 3 || row + quarter * i < end.0 {
                        self.decode_block(row + quarter * i, column, block(0, 2)?)?;
                    }
                }
                Ok(())
            }
            Partition::Vertical4 => {
                for i in 0..4 {
                    if i < 3 || column + quarter * i < end.1 {
                        self.decode_block(row, column + quarter * i, block(2, 0)?)?;
                    }
                }
                Ok(())
            }
        }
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
        let above = self.block_at(row.checked_sub(1), Some(column));
        let left = self.block_at(Some(row), column.checked_sub(1));
        let above = above.is_some_and(|b| b.size.width_log2() < log2);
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
            info: BlockInfo { size, is_decoded: true, ..BlockInfo::default() },
            above: self.block_at(row.checked_sub(1), Some(column)),
            left: self.block_at(Some(row), column.checked_sub(1)),
            has_chroma,
            uv_size,
            lossless: false,
            has_quantizer: false,
            tx_size: TxSize::T4x4,
            angle_delta: [0; 2],
            filter_intra: None,
            cfl_alpha: [0; 2],
            use_intrabc: false,
            inter_intra: None,
            motion_mode: MotionMode::default(),
            warp_samples: WarpSamples::default(),
            compound: Compound::default(),
            steps: [[0; 2]; 3],
            matrix_levels: [15; 3],
        };
        self.read_mode_info(&mut block)?;
        self.read_palette_colors(&block);
        self.read_tx_sizes(&mut block);
        if block.info.skip {
            self.reset_coefficient_contexts(&block);
        }
        let frame_size = &self.frame.header.size;
        let rows = row..(row + height).min(frame_size.mi_rows);
        let columns = column..(column + width).min(frame_size.mi_cols);
        self.output.blocks.fill(rows, columns, block.info);
        self.set_quantizer(&mut block);
        self.predict_and_add_residual(&block);
        Ok(())
    }

    /// Skipped blocks have no coefficients.
    fn reset_coefficient_contexts(&mut self, block: &Block) {
        let size = block.info.size;
        for plane in 0..if block.has_chroma { 3 } else { 1 } {
            let (shift_x, shift_y) = self.shifts(plane);
            let size = if plane > 0 { block.uv_size } else { size };
            let start = self.above.index(plane, block.column >> shift_x);
            self.above.coefficients[plane][start..][..size.width4()].fill(0);
            let start = self.left.index(plane, block.row >> shift_y);
            self.left.coefficients[plane][start..][..size.height4()].fill(0);
        }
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
#[derive(Clone, Copy, PartialEq, Eq)]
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
