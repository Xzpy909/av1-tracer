//! Filters that improve a frame after its blocks are decoded.
//!
//! The edges between blocks are smoothed first. The other filters follow for a band of the frame,
//! which lies a bit higher than the row of superblocks, because they also look at the samples below.

pub(crate) mod cdef;
pub(crate) mod deblock;
pub(crate) mod restoration;
mod superres;

use crate::block::{BlockInfo, TxSize};
use crate::draw::Drawing;
use crate::grid::Grid;
use crate::header::{FrameHeader, SequenceHeader};
use crate::tile::RestorationUnit;
use deblock::Deblock;
use restoration::Units;
use std::ops::Range;

/// A frame whose blocks are known, as the filters see it.
#[derive(Clone, Copy)]
pub(crate) struct CodedFrame<'a> {
    pub sequence: &'a SequenceHeader,
    pub header: &'a FrameHeader,
    pub blocks: &'a Grid<BlockInfo>,
    pub tx_sizes: &'a Grid<TxSize>,
    /// The directional filter chosen for each 64x64 samples, or -1.
    pub cdef: &'a Grid<i8>,
}

impl CodedFrame<'_> {
    /// How much smaller a plane is than luma, as powers of two.
    pub fn shifts(&self, plane: usize) -> (usize, usize) {
        self.sequence.shifts(plane)
    }
}

/// What the filters need to know about a frame.
pub(crate) struct FrameFilters {
    pub deblock: Deblock,
    has_cdef: bool,
    /// The units for loop restoration in each plane that uses it.
    units: Vec<Option<Units>>,
}

impl FrameFilters {
    pub fn new(
        sequence: &SequenceHeader,
        header: &FrameHeader,
        restoration: &[RestorationUnit],
    ) -> Self {
        let units = |plane| Units::new(sequence, header, plane, restoration);
        FrameFilters {
            deblock: Deblock::new(header, sequence.planes()),
            has_cdef: cdef::is_used(header),
            units: (0..sequence.planes()).map(units).collect(),
        }
    }
}

/// Memory that is used again for each band.
#[derive(Default)]
pub(crate) struct FilterBuffers {
    restoration: restoration::Buffers,
    /// Memory for steps between the first and the last filter.
    steps: Vec<Vec<u16>>,
}

impl FilterBuffers {
    /// Gives an array with old content. It can go back to `steps` later.
    fn grid(&mut self, rows: Range<usize>, columns: Range<usize>) -> Grid<u16> {
        let mut data = self.steps.pop().unwrap_or_default();
        data.resize(rows.len() * columns.len(), 0);
        Grid::from_data(rows, columns, data)
    }

    fn keep(&mut self, grid: Grid<u16>) {
        self.steps.push(grid.into_data());
    }
}

/// Runs all filters after deblocking for a band, and gives its final samples.
pub(crate) fn finish_band(
    drawing: &Drawing,
    band: usize,
    deblocked: &mut [Grid<u16>],
    buffers: &mut FilterBuffers,
) -> Vec<Grid<u16>> {
    let picture = &drawing.picture;
    let size = &drawing.header.size;
    let filters = &drawing.filters;
    let has_superres = size.uses_superres();
    let mut outputs = Vec::with_capacity(deblocked.len());
    for (plane, samples) in deblocked.iter().enumerate() {
        let (shift_x, shift_y) = drawing.shifts(plane);
        let rows = picture.band_rows(band, shift_y);
        let columns = 0..(size.mi_cols * 4) >> shift_x;
        let is_final = !has_superres && filters.units[plane].is_none();
        let mut output = match is_final {
            true => picture.band_buffer(rows.clone(), columns.clone()),
            false => buffers.grid(rows.clone(), columns.clone()),
        };
        for row in rows {
            output.row_mut(row, columns.clone()).copy_from_slice(samples.row(row, columns.clone()));
        }
        outputs.push(output);
    }
    if filters.has_cdef {
        let rows = picture.band_rows(band, 0);
        cdef::mark_outside(&drawing.coded(), rows.clone(), deblocked);
        cdef::filter_directions(&drawing.coded(), rows, deblocked, &mut outputs);
    }
    let outputs = outputs.into_iter().zip(deblocked).enumerate();
    let finish = |(plane, (mut filtered, deblocked)): (usize, (Grid<u16>, &mut Grid<u16>))| {
        let (shift_x, shift_y) = drawing.shifts(plane);
        let rows = picture.band_rows(band, shift_y);
        let columns = 0..picture.band_width(shift_x);
        let units = &filters.units[plane];
        let mut wide_deblocked = None;
        if has_superres {
            let mut wide = match units {
                None => picture.band_buffer(rows.clone(), columns.clone()),
                Some(_) => buffers.grid(rows.clone(), columns.clone()),
            };
            superres::upscale(drawing, plane, &filtered, &mut wide, rows.clone());
            buffers.keep(std::mem::replace(&mut filtered, wide));
            if units.is_some() {
                // The restoration filter also looks at two rows on each side.
                let height = (size.mi_rows * 4) >> shift_y;
                let rows = rows.start.saturating_sub(2)..(rows.end + 2).min(height);
                let mut wide = buffers.grid(rows.clone(), columns.clone());
                superres::upscale(drawing, plane, deblocked, &mut wide, rows);
                wide_deblocked = Some(wide);
            }
        }
        let Some(units) = units else { return filtered };
        let mut output = picture.band_buffer(rows, columns);
        let around = wide_deblocked.as_ref().unwrap_or(deblocked);
        units.restore(around, &filtered, &mut output, &mut buffers.restoration);
        buffers.keep(filtered);
        wide_deblocked.into_iter().for_each(|grid| buffers.keep(grid));
        output
    };
    outputs.map(finish).collect()
}
