//! Choosing the filters that improve a frame after its blocks are encoded, and running them.

mod cdef;
mod deblock;
mod restoration;

pub(super) use restoration::UnitFilters;

use super::plan::Plan;
use super::quality::FrameQuality;
use crate::block::{BlockInfo, TxSize};
use crate::cdf::Cdfs;
use crate::filter::cdef::filter_directions;
use crate::filter::CodedFrame;
use crate::grid::Grid;
use crate::header::{FrameHeader, FrameSize, SequenceHeader};
use crate::threads::Threads;
use std::ops::Range;

/// What the filters need to know about the blocks of a frame.
pub(super) struct BlockGrids {
    pub blocks: Grid<BlockInfo>,
    tx_sizes: Grid<TxSize>,
}

impl BlockGrids {
    pub fn new(size: &FrameSize) -> Self {
        // Blocks can reach behind the end of the frame.
        let (rows, columns) =
            (size.mi_rows.next_multiple_of(16), size.mi_cols.next_multiple_of(16));
        BlockGrids {
            blocks: Grid::new(0..rows, 0..columns, BlockInfo::default()),
            tx_sizes: Grid::new(0..rows, 0..columns, TxSize::T4x4),
        }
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
    pub threads: &'a Threads,
}

impl Filters<'_> {
    /// Chooses the filters, puts their settings into the header, and runs them.
    pub fn run(
        &self,
        header: &mut FrameHeader,
        cdfs: &Cdfs,
        planes: &mut [Grid<u16>],
    ) -> ChosenFilters {
        self.smooth_edges(header, planes);
        let mut inputs: Vec<Grid<u16>> = planes.iter().map(with_border).collect();
        let cdef = self.choose_directions(header, &mut inputs);
        let rows = 0..header.size.mi_rows * 4;
        filter_directions(&self.frame(header, &cdef), rows, &mut inputs, planes);
        let restoration = self.restore(header, cdfs, &inputs, planes);
        ChosenFilters { cdef, restoration }
    }

    fn frame<'a>(&'a self, header: &'a FrameHeader, cdef: &'a Grid<i8>) -> CodedFrame<'a> {
        let BlockGrids { blocks, tx_sizes } = &self.grids;
        CodedFrame { sequence: self.sequence, header, blocks, tx_sizes, cdef }
    }

    /// The sum of the squared differences between a plane and the source, in the visible part.
    /// Each one counts as much as its weight says.
    fn error(&self, size: &FrameSize, plane: usize, samples: &Grid<u16>) -> f32 {
        let (shift_x, shift_y) = self.sequence.shifts(plane);
        let (width, height) = size.plane_size(shift_x, shift_y);
        self.area_error(plane, 0..height, 0..width, samples)
    }

    /// The same for an area. It starts at a multiple of 8 luma samples.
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

/// Copies samples into a larger array, which has space for two more on each side.
fn with_border(samples: &Grid<u16>) -> Grid<u16> {
    const BORDER: usize = 2;
    let (rows, columns) = (samples.rows(), samples.columns());
    let mut output = Grid::with_border(rows.len() + 2 * BORDER, columns.len(), BORDER, 0);
    output.move_to(rows.start, BORDER);
    for row in rows {
        output.row_mut(row, columns.clone()).copy_from_slice(samples.row(row, columns.clone()));
    }
    output
}
