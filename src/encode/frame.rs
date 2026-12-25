//! Encoding a single frame.

use super::bits::{write_obu, BitWriter};
use super::edges::{Edge, Edges};
use super::filters::{BlockGrids, ChosenFilters, Filters};
use super::group::References;
use super::headers;
use super::motion::{guess_motion, Guesses};
use super::plan::{Plan, Square};
use super::pyramid::Pyramid;
use super::quantizer::Quantizer;
use super::search::{RowEnd, Search, SearchedRow, SUPERBLOCK_LOG2};
use super::symbol::SymbolEncoder;
use super::writer::BlockWriter;
use crate::block::{BlockInfo, BlockSize};
use crate::cdf::Cdfs;
use crate::frame::{Frame, Picture, Reference};
use crate::grid::Grid;
use crate::header::{
    FrameHeader, FrameSize, SequenceHeader, StreamInfo, ALTREF_FRAME, BWDREF_FRAME, LAST_FRAME,
};
use crate::motion::{project_motion, save_motion, SavedMotion};
use crate::obu::ObuKind;
use crate::pool::{in_parallel, Shared};
use crate::tile::candidates::Surroundings;
use crate::tile::restoration::Previous;
use std::ops::Range;
use std::sync::Arc;

/// By how much the squared error has to go down for each bit, if the steps between two levels have
/// the size 1.
const BIT_PRICE: f32 = 0.086;
/// The same for each unit of `estimate`.
const ESTIMATE_PRICE: f32 = 0.4;

/// What all parts of a frame have in common.
#[derive(Clone, Copy)]
pub(super) struct FrameContext<'a> {
    pub sequence: &'a SequenceHeader,
    pub header: &'a FrameHeader,
    /// The samples to encode. The planes are filled up to whole superblocks.
    pub source: &'a [Grid<u16>],
    /// The probabilities at the start of each tile.
    pub cdfs: &'a Cdfs,
    /// One for each plane.
    pub quantizers: &'a [Quantizer],
    /// By how much the squared error of luma samples has to go down for each bit.
    pub bit_price: f32,
    /// The same for each unit of `estimate`, which is about how much a prediction is off. For
    /// luma and color.
    pub estimate_prices: [f32; 2],
    /// How much a squared error counts, for luma and color.
    pub weights: [f32; 2],
    /// What is known about other frames, if blocks can be predicted from them.
    pub inter: Option<&'a InterContext<'a>>,
}

/// The frames that blocks can be predicted from.
pub(super) struct InterContext<'a> {
    /// All of them by their names.
    pub references: &'a References,
    /// The names of those that are different.
    pub names: Vec<i8>,
    /// Those that can be combined.
    pub pairs: Vec<[i8; 2]>,
    /// The motion that is expected from earlier frames.
    motion_field: Option<Grid<SavedMotion>>,
    /// The luma samples of the frame to encode.
    pub luma: Pyramid,
    /// How things have moved, for each name.
    pub guesses: [Option<Guesses>; 8],
}

impl FrameContext<'_> {
    /// How much smaller a plane is than luma, as powers of two.
    pub fn shifts(&self, plane: usize) -> (usize, usize) {
        self.sequence.shifts(plane)
    }

    /// The last row and column of a plane plus one, in units of 4 samples of the plane.
    pub fn plane_end4(&self, plane: usize) -> (usize, usize) {
        let (shift_x, shift_y) = self.shifts(plane);
        (self.header.size.mi_rows >> shift_y, self.header.size.mi_cols >> shift_x)
    }

    /// Whether luma blocks of a size can predict samples from others in the same block.
    pub fn allows_filter_intra(&self, size: BlockSize) -> bool {
        self.sequence.filter_intra && size.width().max(size.height()) <= 32
    }

    /// What the blocks of a tile know about others.
    pub fn surroundings<'b>(
        &'b self,
        rows: &'b Range<usize>,
        columns: &'b Range<usize>,
        blocks: &'b Grid<BlockInfo>,
    ) -> Surroundings<'b> {
        Surroundings {
            sequence: self.sequence,
            header: self.header,
            motion_field: self.inter.and_then(|inter| inter.motion_field.as_ref()),
            rows,
            columns,
            blocks,
        }
    }
}

impl<'a> InterContext<'a> {
    /// Compares a frame with its reference frames.
    fn new(
        sequence: &SequenceHeader,
        header: &FrameHeader,
        references: &'a References,
        luma: &Grid<u16>,
        threads: usize,
    ) -> Self {
        let luma = Pyramid::new(luma, &header.size, sequence.info.bit_depth);
        let mut names: Vec<i8> = Vec::new();
        let number = |name: i8| references[name as usize].as_ref().map(|frame| frame.number);
        for name in LAST_FRAME..=ALTREF_FRAME {
            if names.iter().all(|&other| number(other) != number(name)) {
                names.push(name);
            }
        }
        let found = in_parallel(threads, names.clone(), |name| {
            let reference = references[name as usize].as_ref()?;
            Some(guess_motion(&luma, &reference.luma))
        });
        let mut guesses = [const { None }; 8];
        for (&name, found) in names.iter().zip(found) {
            guesses[name as usize] = found;
        }
        let mut pairs = Vec::new();
        for &first in names.iter().filter(|&&name| name < BWDREF_FRAME) {
            for &second in names.iter().filter(|&&name| name >= BWDREF_FRAME) {
                pairs.push([first, second]);
            }
        }
        let motion_field = header.ref_frame_mvs.then(|| {
            let references =
                references.each_ref().map(|frame| frame.as_ref().map(|frame| &frame.reference));
            project_motion(sequence, header, &references)
        });
        InterContext { references, names, pairs, motion_field, luma, guesses }
    }
}

/// Encodes a frame, and adds it to the data. If there are reference frames, blocks can be
/// predicted from them. Returns what the decoder gets.
pub(super) fn encode_frame(
    frame: &Frame,
    sequence: &SequenceHeader,
    mut header: FrameHeader,
    references: Option<&References>,
    threads: usize,
    data: &mut Vec<u8>,
) -> Reference {
    let size = header.size;
    let source = fill_up(frame, &size);
    let bit_depth = sequence.info.bit_depth;
    let quantizers: Vec<Quantizer> = (0..sequence.planes())
        .map(|plane| Quantizer::new(&header.quantization, plane, bit_depth))
        .collect();
    let steps = [0, sequence.planes() - 1].map(|plane| quantizers[plane].step());
    let bit_price = BIT_PRICE * steps[0].powi(2);
    let primary = header.primary_ref.and_then(|i| references?[i + 1].as_ref());
    let mut cdfs = match primary {
        Some(primary) => primary.reference.cdfs.clone(),
        None => Cdfs::new(header.quantization.base_index),
    };
    let inter = references
        .map(|references| InterContext::new(sequence, &header, references, &source[0], threads));
    let context = FrameContext {
        sequence,
        header: &header,
        source: &source,
        cdfs: &cdfs,
        quantizers: &quantizers,
        bit_price,
        estimate_prices: steps.map(|step| ESTIMATE_PRICE * steps[0].powi(2) / step),
        // A bit has to bring as much for the color planes, whose steps can be smaller.
        weights: [1.0, (steps[0] / steps[1]).powi(2)],
        inter: inter.as_ref(),
    };
    let mut planes = source.clone();
    let mut tiles = Vec::new();
    let mut grids = BlockGrids::new(&size);
    for rows in header.tiles.row_starts.windows(2) {
        for columns in header.tiles.column_starts.windows(2) {
            let (rows, columns) = (rows[0]..rows[1], columns[0]..columns[1]);
            let plans = search_tile(&context, &rows, &columns, threads, &mut planes);
            plans.iter().for_each(|plan| grids.add(plan, &size));
            tiles.push((rows, columns, plans));
        }
    }
    let weights = context.weights;
    let filters = Filters { sequence, source: &source, grids, bit_price, weights, threads };
    let mut filtered_header = header.clone();
    let chosen = filters.run(&mut filtered_header, context.cdfs, &mut planes);
    let blocks = filters.grids.blocks;
    let context = FrameContext { header: &filtered_header, ..context };
    let written: Vec<(Vec<u8>, Box<Cdfs>)> = tiles
        .iter()
        .map(|(rows, columns, plans)| write_tile(&context, rows, columns, plans, &chosen, &blocks))
        .collect();
    header = filtered_header;
    let (tiles, tile_cdfs): (Vec<_>, Vec<_>) = written.into_iter().unzip();
    if !header.disable_frame_end_update_cdf {
        cdfs.clone_from(&tile_cdfs[header.tiles.context_update_tile]);
    }
    cdfs.reset_counters();

    write_obu(ObuKind::Frame, &join_tiles(sequence, &mut header, &tiles), data);
    let motion = save_motion(sequence, &header, &blocks);
    let StreamInfo { bit_depth, layout, color, .. } = sequence.info;
    let picture = Arc::new(Picture::from_planes(size, bit_depth, layout, color, planes));
    Reference { header: Arc::new(header), picture, cdfs, segments: None, motion }
}

/// Lets the next row know if a thread panics, so that it does not wait forever.
struct FailureGuard<'a>(&'a Shared<RowEnd>);

impl Drop for FailureGuard<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.fail();
        }
    }
}

/// Decides how to encode the blocks of a tile, and copies the result to the planes of the frame.
/// Returns a plan for each row of superblocks.
fn search_tile(
    frame: &FrameContext,
    rows: &Range<usize>,
    columns: &Range<usize>,
    threads: usize,
    planes: &mut [Grid<u16>],
) -> Vec<Plan> {
    let starts: Vec<usize> = rows.clone().step_by(1 << (SUPERBLOCK_LOG2 - 2)).collect();
    let ends: Vec<Shared<RowEnd>> = starts.iter().map(|_| Shared::default()).collect();
    // Each row stays two superblocks behind the one above.
    let results = in_parallel(threads, starts.iter().enumerate().collect(), |(i, &row)| {
        let _guard = FailureGuard(&ends[i]);
        let above = i.checked_sub(1).map(|i| &ends[i]);
        Search::new(frame, row, rows.clone(), columns.clone()).run(above, &ends[i])
    });
    let copy = |(&row, result): (&usize, SearchedRow)| {
        for (plane, (output, samples)) in planes.iter_mut().zip(&result.planes).enumerate() {
            let start = (row * 4) >> frame.shifts(plane).1;
            for y in start..samples.rows().end {
                output
                    .row_mut(y, samples.columns())
                    .copy_from_slice(samples.row(y, samples.columns()));
            }
        }
        result.plan
    };
    starts.iter().zip(results).map(copy).collect()
}

/// Writes the blocks of a tile. Gives its bytes, and the probabilities at the end. `blocks` are
/// all blocks of the frame.
fn write_tile(
    frame: &FrameContext,
    rows: &Range<usize>,
    columns: &Range<usize>,
    plans: &[Plan],
    filters: &ChosenFilters,
    blocks: &Grid<BlockInfo>,
) -> (Vec<u8>, Box<Cdfs>) {
    let size = 1 << (SUPERBLOCK_LOG2 - 2);
    let mut symbols = SymbolEncoder::new();
    let mut cdfs = Box::new(frame.cdfs.clone());
    let mut levels = Default::default();
    let mut above = vec![Edge::default(); columns.len().div_ceil(size)];
    let mut previous = [Previous::default(); 3];
    for (row, plan) in rows.clone().step_by(size).zip(plans) {
        let mut edges = Edges::default();
        let mut plan = plan.read();
        for (column, above) in columns.clone().step_by(size).zip(&mut above) {
            edges.above = *above;
            let place = (row, column);
            let units = &filters.restoration;
            frame.write_restoration_units(place, units, &mut previous, &mut symbols, &mut cdfs);
            let mut writer = BlockWriter {
                frame,
                symbols: &mut symbols,
                cdfs: &mut cdfs,
                edges: &mut edges,
                surroundings: frame.surroundings(rows, columns, blocks),
                levels: &mut levels,
                cdef: u32::try_from(filters.cdef[(row / size, column / size)]).ok(),
            };
            writer.square(Square { row, column, log2: SUPERBLOCK_LOG2 }, &mut plan);
            *above = edges.above;
        }
    }
    (symbols.finish(), cdfs)
}

/// Copies the samples of a frame. The planes are filled up to whole superblocks with the samples
/// at the edges.
fn fill_up(frame: &Frame, size: &FrameSize) -> Vec<Grid<u16>> {
    let planes = frame.planes().enumerate().map(|(i, plane)| {
        let (shift_x, shift_y) = if i > 0 { frame.layout().shifts() } else { (0, 0) };
        let height = (size.mi_rows * 4).next_multiple_of(64) >> shift_y;
        let width = (size.mi_cols * 4).next_multiple_of(64) >> shift_x;
        let mut output = Grid::new(0..height, 0..width, 0);
        for y in 0..height {
            let samples = plane.row(y.min(plane.height() - 1));
            let (inside, outside) = output.row_mut(y, 0..width).split_at_mut(samples.len());
            inside.copy_from_slice(samples);
            outside.fill(samples[samples.len() - 1]);
        }
        output
    });
    planes.collect()
}

/// Puts the header and the tiles of a frame together.
fn join_tiles(sequence: &SequenceHeader, header: &mut FrameHeader, tiles: &[Vec<u8>]) -> Vec<u8> {
    let (last, others) = tiles.split_last().expect("a frame has tiles");
    let largest = others.iter().map(Vec::len).max();
    if let Some(largest) = largest {
        header.tiles.size_bytes = (largest - 1).max(1).ilog2() as usize / 8 + 1;
    }
    let mut writer = BitWriter::default();
    headers::write_frame(&mut writer, header, sequence);
    let mut data = writer.finish();
    if largest.is_some() {
        // tile_start_and_end_present_flag, which is not set
        data.push(0);
    }
    for tile in others {
        data.extend_from_slice(&(tile.len() - 1).to_le_bytes()[..header.tiles.size_bytes]);
        data.extend_from_slice(tile);
    }
    data.extend_from_slice(last);
    data
}
