//! Filters that improve a frame after its blocks are decoded.
//!
//! The edges between blocks are smoothed first. The other filters follow for a band of the frame,
//! which lies a bit higher than the row of superblocks, because they also look at the samples below.

pub(crate) mod cdef;
pub(crate) mod deblock;
pub(crate) mod restoration;
mod superres;

use crate::draw::Drawing;
use crate::grid::{Grid, GridMut};
use crate::header::{FrameHeader, RestorationKind, SequenceHeader};
use crate::pool::lock;
use crate::sample::Sample;
use crate::tile::RestorationUnit;
use deblock::Deblock;
use restoration::Units;
use std::ops::Range;
use std::sync::Mutex;

/// What the filters need to know about a frame.
pub(crate) struct FrameFilters {
    pub deblock: Deblock,
    pub has_cdef: bool,
    /// The units for loop restoration in each plane that uses it, as far as they have been read.
    units: Mutex<Vec<Option<Units>>>,
}

impl FrameFilters {
    pub fn new(sequence: &SequenceHeader, header: &FrameHeader) -> Self {
        let units = (0..sequence.planes()).map(|plane| {
            let is_used = header.restoration[plane].kind != RestorationKind::None;
            is_used.then(|| Units::new(sequence, header, plane))
        });
        FrameFilters {
            deblock: Deblock::new(sequence, header),
            has_cdef: cdef::is_used(header),
            units: Mutex::new(units.collect()),
        }
    }

    /// Adds more units for loop restoration. Only those with a filter are needed.
    pub fn add_units<'a>(&self, units: impl Iterator<Item = &'a RestorationUnit>) {
        let mut all = lock(&self.units);
        for unit in units {
            if let Some(all) = &mut all[unit.plane] {
                all.filters[(unit.row, unit.column)] = Some(unit.filter);
            }
        }
    }

    /// The units in some rows of each plane, if one of them has a filter.
    fn units_in(&self, outputs: &[GridMut<impl Copy>]) -> Vec<Option<Units>> {
        let all = lock(&self.units);
        let units = all.iter().zip(outputs);
        units.map(|(units, output)| units.as_ref()?.in_rows(output.rows())).collect()
    }
}

/// Memory that is used again for each band.
#[derive(Default)]
pub(crate) struct FilterBuffers<T> {
    restoration: restoration::Buffers,
    /// Memory for steps between the first and the last filter.
    steps: Vec<Vec<T>>,
}

impl<T: Sample> FilterBuffers<T> {
    /// Gives an array with old content. It can go back to `steps` later.
    fn grid(&mut self, rows: Range<usize>, columns: Range<usize>) -> Grid<T> {
        let mut data = self.steps.pop().unwrap_or_default();
        data.resize(rows.len() * columns.len(), T::default());
        Grid::from_data(rows, columns, data)
    }

    fn keep(&mut self, grid: Grid<T>) {
        self.steps.push(grid.into_data());
    }
}

/// Runs all filters after deblocking for a band, and writes its final samples to `outputs`. `region` has
/// the blocks that it touches.
pub(crate) fn finish_band<T: Sample>(
    drawing: &Drawing<T>,
    region: &cdef::Region,
    band: usize,
    deblocked: &mut [Grid<T>],
    outputs: &mut [GridMut<T>],
    buffers: &mut FilterBuffers<T>,
) {
    let picture = &drawing.picture;
    let size = &drawing.header.size;
    let all_units = drawing.filters.units_in(outputs);
    let has_superres = size.uses_superres();
    // Planes with other filters behind the directional one need memory for the step between them.
    let mut steps = Vec::with_capacity(outputs.len());
    for (plane, output) in outputs.iter().enumerate() {
        let columns = 0..(size.mi_cols * 4) >> drawing.shifts(plane).0;
        let is_final = !has_superres && all_units[plane].is_none();
        steps.push((!is_final).then(|| buffers.grid(output.rows(), columns)));
    }
    let results = steps.iter_mut().zip(outputs.iter_mut());
    let results = results.map(|(step, output)| match step {
        Some(step) => step.view_mut(),
        None => output.view_mut(),
    });
    let mut results: Vec<_> = results.collect();
    if drawing.filters.has_cdef {
        let cdef::Region { blocks, choices } = region;
        let (sequence, header) = (&drawing.sequence, &drawing.header);
        let frame = cdef::CodedFrame { sequence, header, blocks, choices };
        let rows = picture.band_rows(band, 0);
        cdef::filter_directions(&frame, rows, deblocked, &mut results, false);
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
        let units = &all_units[plane];
        let mut wide_deblocked = None;
        if has_superres {
            if units.is_none() {
                superres::upscale(drawing, plane, &filtered, output, rows);
                buffers.keep(filtered);
                continue;
            }
            let mut widen = |input: &Grid<T>, rows: Range<usize>| {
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
