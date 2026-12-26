//! Choosing how strongly the edges between blocks are smoothed.

use super::{Filters, BAND};
use crate::filter::deblock::Deblock;
use crate::grid::Grid;
use crate::header::FrameHeader;
use std::ops::Range;

const MAX_LEVEL: u8 = 63;

/// So many rows around the ones to smooth have an influence on them, in units of 4 luma samples.
const REACH: usize = 2;

impl Filters<'_> {
    /// Finds the levels that bring the frame closest to the source.
    pub(super) fn choose_levels(&self, header: &mut FrameHeader, planes: &[Grid<u16>]) {
        // Good levels depend mostly on the quantizer.
        let guess = header.quantization.base_index / 12;
        header.loop_filter.levels = [guess; 4];
        self.improve_levels(header, &planes[0], 0, &[0, 1], 4);
        // Vertical and horizontal edges can have different levels.
        self.improve_levels(header, &planes[0], 0, &[0], 2);
        self.improve_levels(header, &planes[0], 0, &[1], 2);
        if header.loop_filter.levels[..2] == [0, 0] {
            // This switches the filter off for color too.
            return;
        }
        for (plane, samples) in planes.iter().enumerate().skip(1) {
            self.improve_levels(header, samples, plane, &[plane + 1], 4);
        }
    }

    /// Looks for a better value for some of the levels, which all have the same one. The steps
    /// become smaller when neither a higher nor a lower level is better.
    fn improve_levels(
        &self,
        header: &mut FrameHeader,
        samples: &Grid<u16>,
        plane: usize,
        indexes: &[usize],
        first_step: u8,
    ) {
        let start = header.loop_filter.levels[indexes[0]];
        let best_of = |levels: &[u8]| {
            let errors = self.compare_levels(header, samples, plane, indexes, levels);
            let results = errors.into_iter().zip(levels.iter().copied());
            results.fold((f32::INFINITY, 0), |a, b| if b < a { b } else { a })
        };
        let mut best = best_of(&[start]);
        let mut step = first_step;
        while step > 0 && usize::from(step) >= self.effort.level_step {
            let center = best.1;
            let mut levels = vec![center.saturating_sub(step), (center + step).min(MAX_LEVEL)];
            levels.retain(|&level| level != center);
            let other = best_of(&levels);
            if other < best {
                best = other;
            } else {
                step /= 2;
            }
        }
        indexes.iter().for_each(|&i| header.loop_filter.levels[i] = best.1);
    }

    /// The errors of a plane with several values for some of the levels.
    fn compare_levels(
        &self,
        header: &FrameHeader,
        samples: &Grid<u16>,
        plane: usize,
        indexes: &[usize],
        levels: &[u8],
    ) -> Vec<f32> {
        let size = &header.size;
        let (shift_x, shift_y) = self.sequence.shifts(plane);
        let (width, height) = size.plane_size(shift_x, shift_y);
        let headers = levels.iter().map(|&level| {
            let mut header = header.clone();
            indexes.iter().for_each(|&i| header.loop_filter.levels[i] = level);
            header
        });
        let headers: Vec<FrameHeader> = headers.collect();
        let count = size.mi_rows.div_ceil(BAND);
        // At least a few of them, spread over the frame
        let step = self.effort.level_rows.min(count.div_ceil(4)).max(1);
        let bands = (step / 2..count).step_by(step).map(|i| i * BAND);
        let work = headers.iter().flat_map(|header| bands.clone().map(move |row| (header, row)));
        let errors = self.threads.in_parallel(work.collect(), |(header, row)| {
            let samples = self.smooth_rows(header, plane, samples, row..row + BAND);
            let rows = (row * 4) >> shift_y..(((row + BAND) * 4) >> shift_y).min(height);
            self.area_error(plane, rows, 0..width, &samples)
        });
        errors.chunks(bands.len()).map(|errors| errors.iter().sum()).collect()
    }

    /// Smooths the edges in all planes, if the filter is on.
    pub(super) fn smooth_edges(
        &self,
        header: &FrameHeader,
        inputs: &[Grid<u16>],
        outputs: &mut [Grid<u16>],
    ) {
        let is_on = header.loop_filter.levels[..2] != [0, 0];
        self.fill_in_bands(outputs, |rows| {
            let smooth = |(i, plane): (usize, &Grid<u16>)| match is_on {
                true => self.smooth_rows(header, i, plane, rows.clone()),
                false => self.copy_rows(i, plane, &rows),
            };
            inputs.iter().enumerate().map(smooth).collect()
        });
    }

    /// Smooths the edges in some rows of a plane, given in units of 4 luma samples. The result also
    /// has some rows around them, which are not finished.
    fn smooth_rows(
        &self,
        header: &FrameHeader,
        plane: usize,
        input: &Grid<u16>,
        rows: Range<usize>,
    ) -> Grid<u16> {
        let end = self.grids.blocks.rows().end;
        let around = rows.start.saturating_sub(REACH)..(rows.end + REACH).min(end);
        let mut samples = self.copy_rows(plane, input, &around);
        let cdef = Grid::default();
        let deblock = Deblock::new(header, self.sequence.planes());
        let frame = self.frame(header, &cdef);
        // The edges below the last row change samples above them too.
        deblock.smooth_plane(&frame, plane, &mut samples, [around, rows.start..rows.end + 1]);
        samples
    }
}
