//! Encoding tiles, the parts of a frame that do not depend on each other.
//!
//! All positions called `row` and `column` are in units of 4 luma samples and start at the corner
//! of the frame, unless a comment says something else.

use super::coefficients::{CoefficientWriter, QuantizedBlock};
use super::quantizer::Quantizer;
use super::symbol::SymbolEncoder;
use super::transform::ForwardTransform;
use crate::block::{mode, BlockInfo, BlockSize};
use crate::cdf::Cdfs;
use crate::grid::Grid;
use crate::header::{FrameHeader, SequenceHeader};
use crate::predict::intra::IntraPredictor;
use crate::tile::coefficients::{type_for_mode, type_set, Levels};
use crate::tile::modes::mode_context;
use crate::tile::{split_probability, Partition};
use crate::transform::{Coefficients, Transform, TxType};
use std::ops::Range;

/// The base 2 logarithm of the size of superblocks.
const SUPERBLOCK_LOG2: usize = 6;
/// The same for blocks. At the edges of the frame they are split until they fit.
const BLOCK_LOG2: usize = 4;

/// The prediction modes to choose from.
const MODES: [u8; 7] =
    [mode::DC, mode::V, mode::H, mode::SMOOTH, mode::SMOOTH_V, mode::SMOOTH_H, mode::PAETH];

/// What all tiles of a frame have in common.
pub(super) struct FrameContext<'a> {
    pub sequence: &'a SequenceHeader,
    pub header: &'a FrameHeader,
    /// The samples to encode. The planes are filled up to whole superblocks.
    pub source: &'a [Grid<u16>],
    /// The probabilities at the start of each tile.
    pub cdfs: &'a Cdfs,
    /// One for each plane.
    pub quantizers: &'a [Quantizer],
}

/// The frame as the decoder will see it.
pub(super) struct Rebuilt {
    /// The samples of each plane, filled up to whole superblocks.
    pub planes: Vec<Grid<u16>>,
    /// The block at each place.
    pub blocks: Grid<BlockInfo>,
}

/// The state while encoding a tile.
pub(super) struct TileEncoder<'a> {
    frame: &'a FrameContext<'a>,
    rows: Range<usize>,
    columns: Range<usize>,
    rebuilt: &'a mut Rebuilt,

    symbols: SymbolEncoder,
    cdfs: Box<Cdfs>,
    /// What the blocks leave behind for those below and to the right, for every 4 samples of each
    /// plane. See `CoefficientWriter::write`. The one to the left starts again with each
    /// superblock row, so the numbers of the rows wrap around.
    above: [Vec<u8>; 3],
    left: [[u8; 16]; 3],

    transform: ForwardTransform,
    /// The current block in each plane.
    quantized: [QuantizedBlock; 3],
    coefficients: Coefficients,
    levels: Box<Levels>,
}

/// The block that is being encoded.
struct Block {
    row: usize,
    column: usize,
    /// What will be kept about the block.
    info: BlockInfo,
    /// The size of the block in the color planes.
    uv_size: BlockSize,
    /// The blocks above and to the left, if they are in the same tile.
    above: Option<BlockInfo>,
    left: Option<BlockInfo>,
}

impl<'a> TileEncoder<'a> {
    pub fn new(
        frame: &'a FrameContext<'a>,
        rows: Range<usize>,
        columns: Range<usize>,
        rebuilt: &'a mut Rebuilt,
    ) -> Self {
        let length = frame.header.size.mi_cols.next_multiple_of(16);
        TileEncoder {
            frame,
            rows,
            columns,
            rebuilt,
            symbols: SymbolEncoder::new(),
            cdfs: Box::new(frame.cdfs.clone()),
            above: [0; 3].map(|_| vec![0; length]),
            left: [[0; 16]; 3],
            transform: ForwardTransform::default(),
            quantized: Default::default(),
            coefficients: Coefficients::default(),
            levels: Default::default(),
        }
    }

    /// Encodes the whole tile and gives its bytes.
    pub fn encode(mut self) -> Vec<u8> {
        let size = 1 << (SUPERBLOCK_LOG2 - 2);
        for row in self.rows.clone().step_by(size) {
            self.left = [[0; 16]; 3];
            for column in self.columns.clone().step_by(size) {
                self.encode_square(row, column, SUPERBLOCK_LOG2);
            }
        }
        self.symbols.finish()
    }

    /// How much smaller a plane is than luma, as powers of two.
    fn shifts(&self, plane: usize) -> (usize, usize) {
        if plane > 0 {
            self.frame.sequence.info.layout.shifts()
        } else {
            (0, 0)
        }
    }

    /// The block at a position, if it is in this tile.
    fn block_at(&self, row: Option<usize>, column: Option<usize>) -> Option<BlockInfo> {
        let (row, column) = (row?, column?);
        let inside = self.rows.contains(&row) && self.columns.contains(&column);
        inside.then(|| self.rebuilt.blocks[(row, column)])
    }

    /// Encodes a square of `1 << log2` samples.
    fn encode_square(&mut self, row: usize, column: usize, log2: usize) {
        let size = &self.frame.header.size;
        if row >= size.mi_rows || column >= size.mi_cols {
            return;
        }
        let half = 1 << (log2 - 3);
        let has_rows = row + half < size.mi_rows;
        let has_columns = column + half < size.mi_cols;
        let is_split = log2 > BLOCK_LOG2 || !has_rows || !has_columns;
        self.write_partition(row, column, log2, is_split, (has_rows, has_columns));
        if !is_split {
            if let Some(size) = BlockSize::from_log2(log2, log2) {
                self.encode_block(row, column, size);
            }
            return;
        }
        for (y, x) in [(0, 0), (0, half), (half, 0), (half, half)] {
            self.encode_square(row + y, column + x, log2 - 1);
        }
    }

    /// Writes whether a square is split into four.
    fn write_partition(
        &mut self,
        row: usize,
        column: usize,
        log2: usize,
        is_split: bool,
        (has_rows, has_columns): (bool, bool),
    ) {
        if !has_rows && !has_columns {
            return;
        }
        let above = self.block_at(row.checked_sub(1), Some(column));
        let left = self.block_at(Some(row), column.checked_sub(1));
        let above = above.is_some_and(|b| b.size.width_log2() < log2);
        let left = left.is_some_and(|b| b.size.height_log2() < log2);
        let context = usize::from(left) * 2 + usize::from(above);
        let modes = &mut self.cdfs.modes;
        let cdf: &mut [u16] = match log2 {
            3 => &mut modes.partition_8[context],
            7 => &mut modes.partition_128[context],
            _ => &mut modes.partition_16_to_64[log2 - 4][context],
        };
        if has_rows && has_columns {
            let partition = if is_split { Partition::Split } else { Partition::None };
            self.symbols.symbol(partition as usize, cdf);
        } else {
            self.symbols.flag_with(is_split, split_probability(cdf, has_columns));
        }
    }

    fn encode_block(&mut self, row: usize, column: usize, size: BlockSize) {
        let (shift_x, shift_y) = self.shifts(1);
        let mut block = Block {
            row,
            column,
            info: BlockInfo { size, is_decoded: true, ..BlockInfo::default() },
            uv_size: size.subsampled(shift_x, shift_y).unwrap_or(size),
            above: self.block_at(row.checked_sub(1), Some(column)),
            left: self.block_at(Some(row), column.checked_sub(1)),
        };
        let planes = self.frame.sequence.planes();
        block.info.mode = self.choose_mode(&block, 0..1);
        if planes > 1 {
            block.info.uv_mode = self.choose_mode(&block, 1..3);
        }
        for plane in 0..planes {
            self.encode_plane(&block, plane);
        }
        block.info.skip = self.quantized[..planes].iter().all(|q| q.count == 0);
        self.write_modes(&block);
        for plane in 0..planes {
            self.write_coefficients(&block, plane);
        }
        let rows = row..row + size.height4();
        let columns = column..column + size.width4();
        self.rebuilt.blocks.fill(rows, columns, block.info);
    }

    /// The size and the position of a block in a plane, both in samples.
    fn place(&self, block: &Block, plane: usize) -> (BlockSize, (usize, usize)) {
        let (shift_x, shift_y) = self.shifts(plane);
        let size = if plane > 0 { block.uv_size } else { block.info.size };
        (size, ((block.row * 4) >> shift_y, (block.column * 4) >> shift_x))
    }

    /// Prepares to predict a block from the samples around it.
    fn predictor(&self, block: &Block, plane: usize) -> IntraPredictor {
        let (size, place) = self.place(block, plane);
        let bit_depth = self.frame.sequence.info.bit_depth;
        let mut predictor = IntraPredictor::new(size.width_log2(), size.height_log2(), bit_depth);
        let above = if block.above.is_some() { size.width() } else { 0 };
        let left = if block.left.is_some() { size.height() } else { 0 };
        predictor.load_edges(&self.rebuilt.planes[plane], place, above, left);
        predictor
    }

    /// Finds the mode whose prediction has the smallest squared error in some planes.
    fn choose_mode(&self, block: &Block, planes: Range<usize>) -> u8 {
        let mut errors = [0; MODES.len()];
        let mut prediction = [0; 16 * 16];
        for plane in planes {
            let (size, (y, x)) = self.place(block, plane);
            let width = size.width();
            let source = &self.frame.source[plane];
            let mut predictor = self.predictor(block, plane);
            for (mode, error) in MODES.into_iter().zip(&mut errors) {
                predict(&mut predictor, mode, &mut prediction, width);
                for (i, predicted) in prediction.chunks_exact(width).take(size.height()).enumerate()
                {
                    let samples = source.row(y + i, x..x + width);
                    *error += samples
                        .iter()
                        .zip(predicted)
                        .map(|(&a, &b)| u64::from(a.abs_diff(b)).pow(2))
                        .sum::<u64>();
                }
            }
        }
        let best = (0..MODES.len()).min_by_key(|&i| errors[i]).unwrap_or(0);
        MODES[best]
    }

    /// Finds the levels for one plane of a block, and rebuilds its samples from them.
    fn encode_plane(&mut self, block: &Block, plane: usize) {
        let (area, (y, x)) = self.place(block, plane);
        let (size, mode) = match plane {
            0 => (area.max_tx_size(), block.info.mode),
            _ => (area.uv_tx_size(), block.info.uv_mode),
        };
        let mut predictor = self.predictor(block, plane);
        let samples = &mut self.rebuilt.planes[plane];
        let stride = samples.stride();
        let output = samples.tail_mut(y, x);
        predict(&mut predictor, mode, output, stride);

        let (width, height) = (size.width(), size.height());
        let mut differences = [0i16; 16 * 16];
        let source = self.frame.source[plane].tail(y, x).chunks(stride);
        let rows = differences.chunks_exact_mut(width).zip(source.zip(output.chunks(stride)));
        for (row, (source, predicted)) in rows.take(height) {
            for (difference, (&a, &b)) in row.iter_mut().zip(source.iter().zip(predicted)) {
                *difference = a as i16 - b as i16;
            }
        }

        // The decoder knows the transform of the color planes from their mode. For luma, take the
        // one with the smallest coefficients.
        let types = type_set(size, false, false);
        let mut kind = type_for_mode(mode);
        if !types.contains(&kind) {
            kind = TxType::DctDct;
        }
        if plane == 0 && types.len() > 1 {
            let mut smallest = f32::INFINITY;
            for &other in types {
                let coefficients = self.transform.run(size, other, &differences);
                let sum = coefficients.iter().map(|c| c.abs()).sum();
                if sum < smallest {
                    (kind, smallest) = (other, sum);
                }
            }
        }

        let quantizer = &self.frame.quantizers[plane];
        let coefficients = self.transform.run(size, kind, &differences);
        let quantized = &mut self.quantized[plane];
        (quantized.size, quantized.kind) = (size, kind);
        quantizer.quantize(coefficients, &mut quantized.levels[..]);
        let (columns, rows) = quantized.count_levels();
        if quantized.count == 0 {
            return;
        }
        let values = self.coefficients.values.iter_mut().zip(&quantized.levels[..]);
        for (i, (value, &level)) in values.take(coefficients.len()).enumerate() {
            *value = quantizer.dequantize(level, i == 0, size);
        }
        let bit_depth = self.frame.sequence.info.bit_depth;
        let transform = Transform { size, kind, lossless: false, columns, rows, bit_depth };
        transform.add(&mut self.coefficients, output, stride);
    }

    /// Writes everything about a block except for its coefficients.
    fn write_modes(&mut self, block: &Block) {
        let modes = &mut self.cdfs.modes;
        let is_skipped = |b: Option<BlockInfo>| usize::from(b.is_some_and(|b| b.skip));
        let context = is_skipped(block.above) + is_skipped(block.left);
        self.symbols.flag(block.info.skip, &mut modes.skip[context]);

        let BlockInfo { mode, uv_mode, .. } = block.info;
        let (above, left) = (mode_context(block.above), mode_context(block.left));
        let cdf = &mut modes.intra_frame_y_mode[above][left];
        self.symbols.symbol(usize::from(mode), cdf);
        // Directions can be changed in steps of 3 degrees, from -3 to 3.
        let mut write_no_change = |symbols: &mut SymbolEncoder, mode: u8| {
            if mode::is_directional(mode) {
                symbols.symbol(3, &mut modes.angle_delta[usize::from(mode - mode::V)]);
            }
        };
        write_no_change(&mut self.symbols, mode);
        if self.frame.sequence.planes() > 1 {
            let cdf = &mut modes.uv_mode_with_cfl[usize::from(mode)];
            self.symbols.symbol(usize::from(uv_mode), cdf);
            write_no_change(&mut self.symbols, uv_mode);
        }
    }

    /// Writes the coefficients of one plane of a block, if it is not skipped.
    fn write_coefficients(&mut self, block: &Block, plane: usize) {
        let (shift_x, shift_y) = self.shifts(plane);
        let (area, _) = self.place(block, plane);
        let above = &mut self.above[plane][block.column >> shift_x..][..area.width4()];
        let left = &mut self.left[plane][(block.row >> shift_y) % 16..][..area.height4()];
        let mut context = 0;
        if !block.info.skip {
            let mut writer = CoefficientWriter {
                symbols: &mut self.symbols,
                cdfs: &mut self.cdfs,
                levels: &mut self.levels,
            };
            let quantized = &self.quantized[plane];
            context = writer.write(quantized, area, plane, block.info.mode, (above, left));
        }
        above.fill(context);
        left.fill(context);
    }
}

fn predict(predictor: &mut IntraPredictor, mode: u8, output: &mut [u16], stride: usize) {
    match mode {
        mode::V => predictor.predict_directional(90, None, output, stride),
        mode::H => predictor.predict_directional(180, None, output, stride),
        _ => predictor.predict(mode, output, stride),
    }
}
