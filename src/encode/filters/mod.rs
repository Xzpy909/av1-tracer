//! Choosing the filters that improve a frame after its blocks are encoded, and running them.

mod cdef;
mod deblock;
mod restoration;

pub(super) use restoration::UnitFilters;

use super::effort::Effort;
use super::plan::Plan;
use super::quality::FrameQuality;
use crate::block::{flag, BlockInfo, TxSize};
use crate::cdf::Cdfs;
use crate::filter::cdef::{filter_directions, CodedBlocks, CodedFrame, DirectionFilters, REACH};
use crate::filter::deblock::Blocks;
use crate::grid::{split_into_bands, Grid, GridMut};
use crate::header::{FrameHeader, FrameSize, SequenceHeader};
use crate::threads::Threads;
use std::ops::Range;

/// What the filters need to know about the blocks of a frame.
pub(super) struct BlockGrids {
    pub blocks: Grid<BlockInfo>,
    tx_sizes: Grid<TxSize>,
    coded: CodedBlocks,
}

impl BlockGrids {
    /// Makes room for the blocks of a tile.
    pub fn new(rows: &Range<usize>, columns: &Range<usize>) -> Self {
        // Blocks can reach behind the end of the frame.
        let [rows, columns] = [rows, columns].map(|tile| tile.start..tile.end.next_multiple_of(16));
        let (coded_rows, bytes) =
            (rows.start / 2..rows.end / 2, columns.start / 16..columns.end / 16);
        BlockGrids {
            blocks: Grid::new(rows.clone(), columns.clone(), BlockInfo::default()),
            tx_sizes: Grid::new(rows, columns, TxSize::T4x4),
            coded: CodedBlocks(Grid::new(coded_rows, bytes, 0)),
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
        fill_from_parts(&mut frame.coded.0, tiles.iter().map(|tile| &tile.coded.0), threads);
        frame
    }

    /// Adds the blocks of a plan.
    pub fn add(&mut self, plan: &Plan, size: &FrameSize) {
        for block in &plan.blocks {
            let (rows, columns) = block.places();
            let info = block.info();
            if !info.has(flag::SKIP) {
                self.coded.add((rows.start, columns.start), info.size);
            }
            self.blocks.fill(rows.clone(), columns.clone(), info);
            self.tx_sizes.fill(rows, columns, block.tx_size);
            if block.tx_splits != 0 {
                let transforms = block.parts().flat_map(|part| part.transforms(0, (0, 0), size));
                for ((row, column), size) in transforms {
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
    /// How the deblocking levels change in each superblock, if the header says that they do: those of
    /// vertical and of horizontal edges in luma, and those of both color planes.
    pub level_changes: Grid<[i8; 4]>,
    /// The directional filter for each area of 64x64 samples, or -1 if there is none.
    pub cdef: Grid<i8>,
    /// The restoration filters of each plane.
    pub restoration: Vec<UnitFilters>,
}

impl ChosenFilters {
    /// Leaves all samples as they are.
    fn none(size: &FrameSize) -> Self {
        let (rows, columns) = (size.mi_rows.div_ceil(16), size.mi_cols.div_ceil(16));
        ChosenFilters {
            level_changes: Grid::default(),
            cdef: Grid::new(0..rows, 0..columns, -1),
            restoration: Vec::new(),
        }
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
    /// Whether someone needs the filtered samples. Nobody does after an image, because no other
    /// frame is predicted from it.
    pub needs_samples: bool,
    /// See `ChosenFilters`. This is empty at first.
    pub level_changes: Grid<[i8; 4]>,
}

/// The number of rows that a thread filters at once, in units of 4 luma samples.
const BAND: usize = 16;

impl Filters<'_> {
    /// Chooses the filters, puts their settings into the header, and runs them if someone needs the
    /// samples. The planes come from `with_border`. Returns the filters, and the final planes, which
    /// can still have a border.
    pub fn run(
        &mut self,
        header: &mut FrameHeader,
        cdfs: &Cdfs,
        mut planes: Vec<Grid<u16>>,
    ) -> (ChosenFilters, Vec<Grid<u16>>) {
        if header.lossless[0] || header.intrabc {
            return (ChosenFilters::none(&header.size), planes);
        }
        self.choose_levels(header, &planes);
        self.smooth_edges(header, &mut planes);
        let cdef = self.choose_directions(header, &mut planes);
        if self.effort.restoration {
            let mut filtered = self.filter_directions(header, &cdef, &planes);
            let restoration = self.restore(header, cdfs, &planes, &mut filtered);
            let level_changes = std::mem::take(&mut self.level_changes);
            return (ChosenFilters { level_changes, cdef, restoration }, filtered);
        }
        if self.needs_samples {
            self.filter_directions_in_place(header, &cdef, &mut planes);
        }
        let level_changes = std::mem::take(&mut self.level_changes);
        (ChosenFilters { level_changes, cdef, restoration: Vec::new() }, planes)
    }

    /// Runs the directional filter. The new planes have no border.
    fn filter_directions(
        &self,
        header: &FrameHeader,
        cdef: &Grid<i8>,
        inputs: &[Grid<u16>],
    ) -> Vec<Grid<u16>> {
        let frame = self.frame(header, cdef);
        let filters = DirectionFilters::new(self.sequence, header);
        let mut outputs: Vec<_> =
            self.source.iter().map(|plane| Grid::new(plane.rows(), plane.columns(), 0)).collect();
        self.change_bands(&mut outputs, 0, |i, outputs| {
            let rows = i * BAND * 4..((i + 1) * BAND).min(header.size.mi_rows) * 4;
            filter_directions(&frame, &filters, rows, inputs, outputs, false);
        });
        outputs
    }

    /// Runs the directional filter without a copy of the whole frame. The planes have a border.
    fn filter_directions_in_place(
        &self,
        header: &FrameHeader,
        cdef: &Grid<i8>,
        planes: &mut [Grid<u16>],
    ) {
        let frame = self.frame(header, cdef);
        let filters = DirectionFilters::new(self.sequence, header);
        // The filter also looks at rows that belong to the bands next to its own. These are the last
        // rows of each band and the first ones of the next, before any of them changes.
        let bands = self.grids.blocks.rows().end.div_ceil(BAND);
        let copy_rows = |i: usize, plane: &Grid<u16>, shift: usize| {
            let start = plane.index((i * BAND * 4) >> shift, 0) - REACH * (plane.stride() + 1);
            plane.data()[start..start + 2 * REACH * plane.stride()].to_vec()
        };
        let edges = |plane: usize| -> Vec<Vec<u16>> {
            let shift = self.sequence.shifts(plane).1;
            (0..=bands).map(|i| copy_rows(i, &planes[plane], shift)).collect()
        };
        let edges: Vec<_> = (0..planes.len()).map(edges).collect();
        self.change_bands(planes, 0, |i, planes| {
            if cdef.row(i, cdef.columns()).iter().all(|&index| index < 0) {
                return;
            }
            let copy = |(plane, edges): (&GridMut<u16>, &Vec<Vec<u16>>)| {
                let middle = plane.stride() * REACH;
                let samples = [&edges[i][..middle], plane.data(), &edges[i + 1][middle..]].concat();
                Grid::from_data_with_border(samples, plane.stride(), plane.rows().start, REACH)
            };
            let inputs: Vec<Grid<u16>> = planes.iter().zip(&edges).map(copy).collect();
            let rows = i * BAND * 4..((i + 1) * BAND).min(header.size.mi_rows) * 4;
            filter_directions(&frame, &filters, rows, &inputs, planes, true);
        });
    }

    /// Lets several threads change all planes. `work` gets the number of a band, and its rows of
    /// each plane. The first band starts at a row in units of 4 luma samples.
    fn change_bands(
        &self,
        planes: &mut [Grid<u16>],
        first_row: usize,
        work: impl Fn(usize, &mut [GridMut<u16>]) + Sync,
    ) {
        let shift = |plane: usize| self.sequence.shifts(plane).1;
        let rows = first_row * 4..self.grids.blocks.rows().end * 4;
        let bands = split_into_bands(planes, rows, BAND * 4, shift);
        let bands = bands.into_iter().enumerate().collect();
        self.threads.in_parallel(bands, |(i, mut planes)| work(i, &mut planes));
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

    /// What the directional filter needs to know.
    fn frame<'a>(&'a self, header: &'a FrameHeader, choices: &'a Grid<i8>) -> CodedFrame<'a> {
        CodedFrame { sequence: self.sequence, header, blocks: &self.grids.coded, choices }
    }

    /// What the filter for the edges needs to know.
    fn blocks<'a>(&'a self, header: &'a FrameHeader) -> Blocks<'a> {
        let BlockGrids { blocks, tx_sizes, .. } = &self.grids;
        let level_changes = header.deltas.loop_filter.then_some(&self.level_changes);
        Blocks { header, blocks, tx_sizes, level_changes }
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
        self.quality.error(plane, self.sequence.shifts(plane), place, size, source, samples)
    }
}

/// Makes a plane of the same size, which has some space on each side for the directional filter.
pub(super) fn with_border(plane: &Grid<u16>) -> Grid<u16> {
    let (rows, columns) = (plane.rows(), plane.columns());
    let mut output = Grid::with_border(rows.len() + 2 * REACH, columns.len(), REACH, 0);
    output.move_to(rows.start, REACH);
    output
}
