//! Choosing the filters that improve a frame after its blocks are encoded, and running them.

mod cdef;
mod deblock;
mod restoration;

pub(super) use restoration::UnitFilters;

use super::effort::Effort;
use super::plan::Plan;
use super::quality::FrameQuality;
use crate::block::{BlockInfo, TxSize};
use crate::cdf::Cdfs;
use crate::filter::cdef::filter_directions;
use crate::filter::CodedFrame;
use crate::grid::{split_into_bands, Grid};
use crate::header::{FrameHeader, FrameSize, SequenceHeader};
use crate::threads::Threads;
use std::ops::Range;

/// What the filters need to know about the blocks of a frame.
pub(super) struct BlockGrids {
    pub blocks: Grid<BlockInfo>,
    tx_sizes: Grid<TxSize>,
}

impl BlockGrids {
    /// Makes room for the blocks of a tile.
    pub fn new(rows: &Range<usize>, columns: &Range<usize>) -> Self {
        // Blocks can reach behind the end of the frame.
        let [rows, columns] = [rows, columns].map(|tile| tile.start..tile.end.next_multiple_of(16));
        BlockGrids {
            blocks: Grid::new(rows.clone(), columns.clone(), BlockInfo::default()),
            tx_sizes: Grid::new(rows, columns, TxSize::T4x4),
        }
    }

    /// Puts all tiles of a frame together.
    pub fn join(mut tiles: Vec<Self>, size: &FrameSize, threads: &Threads) -> Self {
        if tiles.len() == 1 {
            return tiles.remove(0);
        }
        let mut frame = Self::new(&(0..size.mi_rows), &(0..size.mi_cols));
        fill_from_parts(&mut frame.blocks, tiles.iter().map(|tile| &tile.blocks), threads);
        fill_from_parts(&mut frame.tx_sizes, tiles.iter().map(|tile| &tile.tx_sizes), threads);
        frame
    }

    /// Adds the blocks of a plan.
    pub fn add(&mut self, plan: &Plan, size: &FrameSize) {
        for block in &plan.blocks {
            let (rows, columns) = block.places();
            self.blocks.fill(rows.clone(), columns.clone(), block.info());
            self.tx_sizes.fill(rows, columns, block.tx_size);
            if block.tx_splits != 0 {
                for ((row, column), size) in block.transforms(0, (0, 0), size) {
                    let rows = row..row + size.height4();
                    self.tx_sizes.fill(rows, column..column + size.width4(), size);
                }
            }
        }
    }
}

/// Fills an array from others that have a part of it each.
fn fill_from_parts<'a, T: Copy + Send + Sync + 'a>(
    output: &mut Grid<T>,
    parts: impl Iterator<Item = &'a Grid<T>> + Clone + Sync,
    threads: &Threads,
) {
    let width = output.stride();
    threads.fill_rows(output.data_mut(), width, BAND, |row, line| {
        for part in parts.clone().filter(|part| part.rows().contains(&row)) {
            line[part.columns()].copy_from_slice(part.row(row, part.columns()));
        }
    });
}

/// The filters of a frame that are written with its blocks.
pub(super) struct ChosenFilters {
    /// The directional filter for each area of 64x64 samples, or -1 if there is none.
    pub cdef: Grid<i8>,
    /// The restoration filters of each plane.
    pub restoration: Vec<UnitFilters>,
}

impl ChosenFilters {
    /// Leaves all samples as they are.
    pub fn none(size: &FrameSize) -> Self {
        let (rows, columns) = (size.mi_rows.div_ceil(16), size.mi_cols.div_ceil(16));
        ChosenFilters { cdef: Grid::new(0..rows, 0..columns, -1), restoration: Vec::new() }
    }
}

/// A frame whose blocks are encoded.
pub(super) struct Filters<'a> {
    pub sequence: &'a SequenceHeader,
    /// The samples to encode.
    pub source: &'a [Grid<u16>],
    pub grids: BlockGrids,
    /// How much squared errors count in each plane, compared with bits.
    pub weights: [f32; 3],
    pub quality: &'a FrameQuality,
    pub effort: &'a Effort,
    pub threads: &'a Threads,
}

/// The number of rows that a thread filters at once, in units of 4 luma samples.
const BAND: usize = 16;

impl Filters<'_> {
    /// Chooses the filters, puts their settings into the header, and runs them.
    pub fn run(
        &self,
        header: &mut FrameHeader,
        cdfs: &Cdfs,
        planes: &mut [Grid<u16>],
    ) -> ChosenFilters {
        self.choose_levels(header, planes);
        let mut deblocked: Vec<Grid<u16>> = planes.iter().map(with_border).collect();
        self.smooth_edges(header, planes, &mut deblocked);
        let cdef = self.choose_directions(header, &mut deblocked);
        self.filter_directions(header, &cdef, &deblocked, planes);
        let restoration = self.restore(header, cdfs, &deblocked, planes);
        ChosenFilters { cdef, restoration }
    }

    /// Runs the directional filter.
    fn filter_directions(
        &self,
        header: &FrameHeader,
        cdef: &Grid<i8>,
        inputs: &[Grid<u16>],
        outputs: &mut [Grid<u16>],
    ) {
        let frame = self.frame(header, cdef);
        self.fill_in_bands(outputs, |rows| {
            let copy = |(plane, input): (usize, &Grid<u16>)| self.copy_rows(plane, input, &rows);
            let mut samples: Vec<Grid<u16>> = inputs.iter().enumerate().map(copy).collect();
            let rows = rows.start * 4..rows.end.min(header.size.mi_rows) * 4;
            filter_directions(&frame, rows, inputs, &mut samples);
            samples
        });
    }

    /// Fills all planes with new samples, which several threads make at once. `work` gets the rows
    /// of a band in units of 4 luma samples. It returns at least these rows of each plane.
    fn fill_in_bands(
        &self,
        outputs: &mut [Grid<u16>],
        work: impl Fn(Range<usize>) -> Vec<Grid<u16>> + Sync,
    ) {
        let shift = |plane: usize| self.sequence.shifts(plane).1;
        let end = self.grids.blocks.rows().end * 4;
        let bands = split_into_bands(outputs, 0..end, BAND * 4, shift);
        self.threads.in_parallel(bands.into_iter().enumerate().collect(), |(i, outputs)| {
            let results = work(i * BAND..(i + 1) * BAND);
            for (plane, (samples, output)) in results.iter().zip(outputs).enumerate() {
                for (y, line) in ((i * BAND * 4) >> shift(plane)..).zip(output) {
                    let samples = samples.row(y, samples.columns());
                    line[..samples.len()].copy_from_slice(samples);
                }
            }
        });
    }

    /// Copies some rows of a plane, given in units of 4 luma samples.
    fn copy_rows(&self, plane: usize, samples: &Grid<u16>, rows: &Range<usize>) -> Grid<u16> {
        let (shift_x, shift_y) = self.sequence.shifts(plane);
        let rows = (rows.start * 4) >> shift_y..(rows.end * 4) >> shift_y;
        let columns = 0..(self.grids.blocks.columns().end * 4) >> shift_x;
        let mut data = Vec::with_capacity(rows.len() * columns.len());
        rows.clone().for_each(|row| data.extend_from_slice(samples.row(row, columns.clone())));
        Grid::from_data(rows, columns, data)
    }

    fn frame<'a>(&'a self, header: &'a FrameHeader, cdef: &'a Grid<i8>) -> CodedFrame<'a> {
        let BlockGrids { blocks, tx_sizes } = &self.grids;
        CodedFrame { sequence: self.sequence, header, blocks, tx_sizes, cdef }
    }

    /// The sum of the squared differences between an area of a plane and the source. Each one counts
    /// as much as its weight says. The area starts at a multiple of 8 luma samples.
    fn area_error(
        &self,
        plane: usize,
        rows: Range<usize>,
        columns: Range<usize>,
        samples: &Grid<u16>,
    ) -> f32 {
        let (place, size) = ((rows.start, columns.start), (columns.len(), rows.len()));
        let [source, samples] = [&self.source[plane], samples]
            .map(|samples| (samples.tail(place.0, place.1), samples.stride()));
        self.quality.error(self.sequence.shifts(plane), place, size, source, samples)
    }
}

/// Makes a plane of the same size, which has space for two more samples on each side.
fn with_border(plane: &Grid<u16>) -> Grid<u16> {
    const BORDER: usize = 2;
    let (rows, columns) = (plane.rows(), plane.columns());
    let mut output = Grid::with_border(rows.len() + 2 * BORDER, columns.len(), BORDER, 0);
    output.move_to(rows.start, BORDER);
    output
}
