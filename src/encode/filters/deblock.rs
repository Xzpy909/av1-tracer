//! Choosing how strongly the edges between blocks are smoothed.

use super::Filters;
use crate::filter::deblock::Deblock;
use crate::grid::Grid;
use crate::header::FrameHeader;
use crate::pool::in_parallel;

const MAX_LEVEL: u8 = 63;

impl Filters<'_> {
    /// Finds the levels that bring the frame closest to the source, and smooths the edges.
    pub(super) fn smooth_edges(&self, header: &mut FrameHeader, planes: &mut [Grid<u16>]) {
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
        in_parallel(self.threads, planes.iter_mut().enumerate().collect(), |(plane, samples)| {
            self.smooth_plane(header, plane, samples);
        });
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
        let error = |level: u8| {
            let mut header = header.clone();
            indexes.iter().for_each(|&i| header.loop_filter.levels[i] = level);
            let mut samples = samples.clone();
            self.smooth_plane(&header, plane, &mut samples);
            self.error(&header.size, plane, &samples)
        };
        let mut best = (error(start), start);
        let mut step = first_step;
        while step > 0 {
            let center = best.1;
            let mut levels = vec![center.saturating_sub(step), (center + step).min(MAX_LEVEL)];
            levels.retain(|&level| level != center);
            let results = in_parallel(self.threads, levels, |level| (error(level), level));
            best = results.into_iter().fold(best, |a, b| if b < a { b } else { a });
            if best.1 == center {
                step /= 2;
            }
        }
        indexes.iter().for_each(|&i| header.loop_filter.levels[i] = best.1);
    }

    fn smooth_plane(&self, header: &FrameHeader, plane: usize, samples: &mut Grid<u16>) {
        let cdef = Grid::default();
        let deblock = Deblock::new(header, self.sequence.planes());
        let rows = 0..header.size.mi_rows;
        deblock.smooth_plane(&self.frame(header, &cdef), plane, samples, rows);
    }
}
