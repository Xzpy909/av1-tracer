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
use cdef::DirectionFilters;
use deblock::Deblock;
use restoration::Units;
use std::ops::Range;
use std::sync::Mutex;

/// The bands of a frame with filters are shifted up by so many luma rows. The filters for the last
/// rows of a superblock need the ones below it.
const BAND_OFFSET: usize = 8;

/// How many luma rows the bands of a frame lie above the superblocks.
pub(crate) fn band_offset(header: &FrameHeader) -> usize {
    let has_filters = header.size.uses_superres()
        || deblock::is_used(header)
        || cdef::is_used(header)
        || header.restoration.iter().any(|plane| plane.kind != RestorationKind::None);
    if has_filters {
        BAND_OFFSET
    } else {
        0
    }
}

/// What the filters need to know about a frame.
pub(crate) struct FrameFilters {
    pub deblock: Deblock,
    /// The directional filters, if the frame uses them.
    pub cdef: Option<DirectionFilters>,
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
            cdef: cdef::is_used(header).then(|| DirectionFilters::new(sequence, header)),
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
    /// For the restoration filter, as soon as it is used.
    restoration: Option<restoration::Buffers>,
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
    // If the rows become longer after the directional filter, it needs other memory for its results.
    let mut narrow = Vec::with_capacity(outputs.len());
    if has_superres {
        for (plane, output) in outputs.iter().enumerate() {
            let columns = 0..(size.mi_cols * 4) >> drawing.shifts(plane).0;
            narrow.push(buffers.grid(output.rows(), columns));
        }
    }
    let mut results: Vec<_> = match has_superres {
        true => narrow.iter_mut().map(Grid::view_mut).collect(),
        false => outputs.iter_mut().map(Grid::view_mut).collect(),
    };
    if let Some(filters) = &drawing.filters.cdef {
        let cdef::Region { blocks, choices } = region;
        let (sequence, header) = (&drawing.sequence, &drawing.header);
        let frame = cdef::CodedFrame { sequence, header, blocks, choices };
        let rows = picture.band_rows(band, 0);
        cdef::filter_directions(&frame, filters, rows, deblocked, &mut results, false);
    } else {
        for (result, samples) in results.iter_mut().zip(&*deblocked) {
            let columns = result.columns();
            for row in result.rows() {
                result.copy_row(samples, row, columns.clone());
            }
        }
    }

    let mut narrow = narrow.into_iter();
    for (plane, (deblocked, output)) in deblocked.iter().zip(outputs).enumerate() {
        let (rows, units) = (output.rows(), &all_units[plane]);
        let mut wide_deblocked = None;
        if let Some(narrow) = narrow.next() {
            superres::upscale(drawing, plane, &narrow, output, rows.clone());
            buffers.keep(narrow);
            // The restoration filter also looks at two rows on each side.
            let height = (size.mi_rows * 4) >> drawing.shifts(plane).1;
            let more_rows = rows.start.saturating_sub(2)..(rows.end + 2).min(height);
            if units.is_some() {
                let mut wide = buffers.grid(more_rows.clone(), output.columns());
                superres::upscale(drawing, plane, deblocked, &mut wide.view_mut(), more_rows);
                wide_deblocked = Some(wide);
            }
        }
        if let Some(units) = units {
            let deblocked = wide_deblocked.as_ref().unwrap_or(deblocked);
            units.restore(deblocked, output, rows, buffers.restoration.get_or_insert_default());
        }
        wide_deblocked.into_iter().for_each(|grid| buffers.keep(grid));
    }
}
