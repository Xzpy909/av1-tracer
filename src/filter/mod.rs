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
use crate::grid::{Grid, GridMut};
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
    /// Changes of the strengths for smoothing edges, if there are any.
    pub delta_lf: Option<&'a Grid<[i8; 4]>>,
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

/// Runs all filters after deblocking for a band, and writes its final samples to `outputs`.
pub(crate) fn finish_band(
    drawing: &Drawing,
    band: usize,
    deblocked: &mut [Grid<u16>],
    outputs: &mut [GridMut<u16>],
    buffers: &mut FilterBuffers,
) {
    let picture = &drawing.picture;
    let size = &drawing.header.size;
    let filters = &drawing.filters;
    let has_superres = size.uses_superres();
    // Planes with other filters behind the directional one need memory for the step between them.
    let mut steps = Vec::with_capacity(outputs.len());
    for (plane, output) in outputs.iter().enumerate() {
        let columns = 0..(size.mi_cols * 4) >> drawing.shifts(plane).0;
        let is_final = !has_superres && filters.units[plane].is_none();
        steps.push((!is_final).then(|| buffers.grid(output.rows(), columns)));
    }
    let results = steps.iter_mut().zip(outputs.iter_mut());
    let results = results.map(|(step, output)| match step {
        Some(step) => step.view_mut(),
        None => output.view_mut(),
    });
    let mut results: Vec<_> = results.collect();
    if filters.has_cdef {
        let rows = picture.band_rows(band, 0);
        cdef::mark_outside(&drawing.coded(), rows.clone(), deblocked);
        cdef::filter_directions(&drawing.coded(), rows, deblocked, &mut results, false);
    } else {
        for (result, samples) in results.iter_mut().zip(&*deblocked) {
            let columns = result.columns();
            for row in result.rows() {
                result.copy_row(samples, row, columns.clone());
            }
        }
    }

    let planes = steps.into_iter().zip(deblocked).zip(outputs).enumerate();
    for (plane, ((step, deblocked), output)) in planes {
        let Some(mut filtered) = step else { continue };
        let (rows, columns) = (output.rows(), output.columns());
        let units = &filters.units[plane];
        let mut wide_deblocked = None;
        if has_superres {
            if units.is_none() {
                superres::upscale(drawing, plane, &filtered, output, rows);
                buffers.keep(filtered);
                continue;
            }
            let mut widen = |input: &Grid<u16>, rows: Range<usize>| {
                let mut wide = buffers.grid(rows.clone(), columns.clone());
                superres::upscale(drawing, plane, input, &mut wide.view_mut(), rows);
                wide
            };
            // The restoration filter also looks at two rows on each side.
            let height = (size.mi_rows * 4) >> drawing.shifts(plane).1;
            let more_rows = rows.start.saturating_sub(2)..(rows.end + 2).min(height);
            wide_deblocked = Some(widen(deblocked, more_rows));
            let wide = widen(&filtered, rows);
            buffers.keep(std::mem::replace(&mut filtered, wide));
        }
        if let Some(units) = units {
            let around = wide_deblocked.as_ref().unwrap_or(deblocked);
            units.restore(around, &filtered, output, &mut buffers.restoration);
        }
        buffers.keep(filtered);
        wide_deblocked.into_iter().for_each(|grid| buffers.keep(grid));
    }
}
