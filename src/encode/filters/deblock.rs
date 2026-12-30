//! Choosing how strongly the edges between blocks are smoothed.

use super::{Filters, BAND};
use crate::block::{flag, BlockSize};
use crate::filter::deblock::Deblock;
use crate::grid::Grid;
use crate::header::{BlockDeltas, FrameHeader};
use std::ops::Range;

const MAX_LEVEL: u8 = 63;

/// The levels of superblocks change in steps of this size.
pub(in crate::encode) const LEVEL_STEP: u8 = 8;

/// With one step more, a change would be too large to go back by the same number of steps.
const MOST_STEPS: u8 = MAX_LEVEL / LEVEL_STEP;

/// The size of a superblock, in units of 4 luma samples.
const SUPERBLOCK: usize = 16;

/// So many rows around the ones to smooth have an influence on them, in units of 4 luma samples.
const REACH: usize = 2;

impl Filters<'_> {
    /// Finds the levels that bring the frame closest to the source, without those areas where luma
    /// should stay as it is.
    pub(super) fn choose_levels(&mut self, header: &mut FrameHeader, planes: &[Grid<u16>]) {
        self.spare_lines(header);
        // Good levels depend mostly on the quantizer.
        let guess = header.quantization.base_index / 12;
        header.loop_filter.levels = [guess; 4];
        let planes = planes.iter().enumerate().collect();
        let choices = self.threads.in_parallel(planes, |(plane, samples)| {
            let mut header = header.clone();
            let levels = &mut header.loop_filter.levels;
            if plane > 0 {
                // Without a level for luma, the filter would be off for color too.
                levels[0] = MAX_LEVEL;
                self.improve_levels(&mut header, samples, plane, &[plane + 1], 4, None);
            } else {
                let error = self.improve_levels(&mut header, samples, 0, &[0, 1], 4, None);
                // Vertical and horizontal edges can have different levels.
                let error = self.improve_levels(&mut header, samples, 0, &[0], 2, error);
                self.improve_levels(&mut header, samples, 0, &[1], 2, error);
            }
            header.loop_filter.levels
        });
        for (plane, levels) in choices.iter().enumerate() {
            let own = if plane > 0 { plane + 1..plane + 2 } else { 0..2 };
            header.loop_filter.levels[own.clone()].copy_from_slice(&levels[own]);
        }
        // Small changes need less data.
        let steps =
            [0, 1].map(|i| header.loop_filter.levels[i].div_ceil(LEVEL_STEP).min(MOST_STEPS));
        if steps == [0; 2] {
            header.deltas = BlockDeltas::default();
        }
        let changes = steps.map(|steps| -((steps * LEVEL_STEP) as i8));
        for spared in self.level_changes.data_mut().iter_mut().filter(|all| **all != [0; 4]) {
            *spared = [changes[0], changes[1], 0, 0];
        }
    }

    /// Switches the filter off for luma where weak lines are. It would take them for the edges of
    /// blocks.
    fn spare_lines(&mut self, header: &mut FrameHeader) {
        let ends = [header.size.mi_rows, header.size.mi_cols].map(|end| end.div_ceil(SUPERBLOCK));
        let mut changes = Grid::new(0..ends[0], 0..ends[1], [0; 4]);
        let tiles = [&header.tiles.row_starts, &header.tiles.column_starts];
        let [rows, columns] = tiles.map(|starts| {
            starts.windows(2).map(|ends| ends[0] / SUPERBLOCK..ends[1].div_ceil(SUPERBLOCK))
        });
        for (rows, columns) in rows.flat_map(|rows| columns.clone().map(move |c| (rows.clone(), c)))
        {
            let mut change = [0; 4];
            for place in rows.flat_map(|row| columns.clone().map(move |column| (row, column))) {
                let block = &self.grids.blocks[(place.0 * SUPERBLOCK, place.1 * SUPERBLOCK)];
                // If there is only one block without coefficients, the last change goes on.
                if !(block.size == BlockSize::B64x64 && block.has(flag::SKIP)) {
                    let most = -((MOST_STEPS * LEVEL_STEP) as i8);
                    let has_lines = self.quality.has_lines(place);
                    change = if has_lines { [most, most, 0, 0] } else { [0; 4] };
                }
                changes[place] = change;
            }
        }
        if changes.data().iter().any(|change| *change != [0; 4]) {
            self.level_changes = changes;
            header.deltas = BlockDeltas {
                quantizer: true,
                loop_filter: true,
                loop_filter_shift: LEVEL_STEP.ilog2() as u8,
                loop_filter_multi: true,
                ..BlockDeltas::default()
            };
        }
    }

    /// Looks for a better value for some of the levels, which all have the same one. The steps
    /// become smaller when neither a higher nor a lower level is better. `error` is the one with
    /// the current levels, if it is known. Returns that with the new ones.
    fn improve_levels(
        &self,
        header: &mut FrameHeader,
        samples: &Grid<u16>,
        plane: usize,
        indexes: &[usize],
        first_step: u8,
        error: Option<f32>,
    ) -> Option<f32> {
        let start = header.loop_filter.levels[indexes[0]];
        let mut best = (error.unwrap_or(f32::INFINITY), start);
        let mut tried: Vec<u8> = error.map(|_| start).into_iter().collect();
        let mut step = first_step;
        while step > 0 && usize::from(step) >= self.effort.level_step {
            let (known, level) = (tried.len(), best.1);
            for level in [level, level.saturating_sub(step), (level + step).min(MAX_LEVEL)] {
                if !tried.contains(&level) {
                    tried.push(level);
                }
            }
            let levels = &tried[known..];
            let errors = self.compare_levels(header, samples, plane, indexes, levels);
            let others = errors.into_iter().zip(levels.iter().copied());
            let other = others.fold((f32::INFINITY, 0), |a, b| if b < a { b } else { a });
            if other < best {
                best = other;
            } else {
                step /= 2;
            }
        }
        indexes.iter().for_each(|&i| header.loop_filter.levels[i] = best.1);
        best.0.is_finite().then_some(best.0)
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
    pub(super) fn smooth_edges(&self, header: &FrameHeader, planes: &mut [Grid<u16>]) {
        let cdef = Grid::default();
        let frame = self.frame(header, &cdef);
        let deblock = Deblock::new(header, planes.len());
        self.change_bands(planes, 0, |i, planes| {
            let rows = i * BAND..(i + 1) * BAND;
            deblock.smooth_vertical_edges(&frame, planes, rows.clone());
            deblock.smooth_horizontal_edges(&frame, planes, rows.start + 1..rows.end);
        });
        // The edges between two of the bands lie in the middle of these.
        self.change_bands(planes, BAND / 2, |i, planes| {
            let row = (i + 1) * BAND;
            deblock.smooth_horizontal_edges(&frame, planes, row..row + 1);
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
