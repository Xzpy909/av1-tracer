//! Choosing how strongly the edges between blocks are smoothed.

use super::{Filters, BAND};
use crate::block::flag;
use crate::encode::quality::BIT_PRICE;
use crate::filter::deblock::{Deblock, Edges};
use crate::grid::Grid;
use crate::header::{BlockDeltas, FrameHeader};
use std::array;
use std::ops::Range;

const MAX_LEVEL: u8 = 63;

/// The size of a superblock, in units of 4 luma samples.
const SUPERBLOCK: usize = 16;

/// So many rows around the ones to smooth have an influence on them, in units of 4 luma samples.
const REACH: usize = 2;

impl Filters<'_> {
    /// Finds the levels that bring the frame closest to the source.
    pub(super) fn choose_levels(&mut self, header: &mut FrameHeader, planes: &[Grid<u16>]) {
        // Good levels depend mostly on the quantizer.
        let guess = header.quantization.base_index / 12;
        header.loop_filter.levels = [guess; 4];
        let luma = &planes[0];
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
        if self.effort.level_changes {
            self.change_levels(header, luma);
        }
    }

    /// Finds out where luma comes closer to the source with other levels than those of the frame.
    /// Weak lines look like the edges of blocks to the filter, so it can do more harm than good in
    /// one place, and still be needed in others.
    fn change_levels(&mut self, header: &mut FrameHeader, luma: &Grid<u16>) {
        /// What it takes to say that there are changes, in bits.
        const HEADER_BITS: f32 = 6.0;
        let highest = header.loop_filter.levels[0].max(header.loop_filter.levels[1]);
        if highest == 0 {
            return;
        }
        let shift = (highest / 2).max(1).ilog2().min(3) as u8;
        // The filter can be off, or as strong as elsewhere, or stronger. More steps do not help.
        let off = -(highest.div_ceil(1 << shift) as i8);
        let steps = [off, 0, 1];
        const USUAL: usize = 1;

        let errors = steps.map(|step| self.superblock_errors(header, luma, step << shift));
        let prices = steps.map(|a| steps.map(|b| change_price(a - b)));
        let size = self.sequence.superblock_size() / 4;
        let parts = size / SUPERBLOCK;
        let [rows, columns] = [errors[0].rows(), errors[0].columns()];
        let mut changes = Grid::new(0..rows.end * parts, 0..columns.end * parts, [0; 4]);
        let mut gain = -HEADER_BITS * BIT_PRICE;
        let tiles = [&header.tiles.row_starts, &header.tiles.column_starts];
        let [rows, columns] = tiles
            .map(|starts| starts.windows(2).map(|ends| ends[0] / size..ends[1].div_ceil(size)));
        for (rows, columns) in rows.flat_map(|rows| columns.clone().map(move |c| (rows.clone(), c)))
        {
            let places = rows.flat_map(|row| columns.clone().map(move |column| (row, column)));
            let places: Vec<(usize, usize)> = places.collect();
            let costs = places.iter().map(|&place| {
                let block = &self.grids.blocks[(place.0 * size, place.1 * size)];
                // A block without coefficients that fills the superblock has no place for a change.
                let fills = [block.size.width4(), block.size.height4()] == [size; 2];
                let is_fixed = fills && block.has(flag::SKIP);
                (errors.each_ref().map(|errors| errors[place]), is_fixed)
            });
            let (cost, choices) = cheapest_way(costs, USUAL, &prices);
            gain += places.iter().map(|&place| errors[USUAL][place]).sum::<f32>() - cost;
            for ((row, column), choice) in places.into_iter().zip(choices) {
                let change = steps[choice] << shift;
                let [rows, columns] = [row, column].map(|i| i * parts..(i + 1) * parts);
                changes.fill(rows, columns, [change, change, 0, 0]);
            }
        }
        if gain > 0.0 {
            self.level_changes = changes;
            header.deltas = BlockDeltas {
                quantizer: true,
                loop_filter: true,
                loop_filter_shift: shift,
                loop_filter_multi: true,
                ..BlockDeltas::default()
            };
        }
    }

    /// The errors of luma in each superblock if both levels of the frame change by a number.
    fn superblock_errors(&self, header: &FrameHeader, luma: &Grid<u16>, change: i8) -> Grid<f32> {
        let mut header = header.clone();
        for level in &mut header.loop_filter.levels[..2] {
            *level = level.saturating_add_signed(change).min(MAX_LEVEL);
        }
        let is_off = header.loop_filter.levels[..2] == [0; 2];
        let (width, height) = header.size.plane_size(0, 0);
        let (rows, columns) = (height.div_ceil(BAND * 4), width.div_ceil(SUPERBLOCK * 4));
        let errors = self.threads.in_parallel((0..rows).collect(), |row| {
            let smoothed =
                (!is_off).then(|| self.smooth_rows(&header, 0, luma, row * BAND..(row + 1) * BAND));
            let samples = smoothed.as_ref().unwrap_or(luma);
            let error = |column: usize| {
                let [rows, columns] = [(row, BAND, height), (column, SUPERBLOCK, width)]
                    .map(|(i, size, end)| i * size * 4..((i + 1) * size * 4).min(end));
                self.area_error(0, rows, columns, samples) * self.weights[0]
            };
            (0..columns).map(error).collect::<Vec<f32>>()
        });
        let parts = self.sequence.superblock_size() / 64;
        let mut sums = Grid::new(0..rows.div_ceil(parts), 0..columns.div_ceil(parts), 0.0);
        for (i, error) in errors.concat().into_iter().enumerate() {
            sums[(i / columns / parts, i % columns / parts)] += error;
        }
        sums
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
        let blocks = self.blocks(header);
        let deblock = Deblock::new(self.sequence, header);
        self.change_bands(planes, 0, |i, planes| {
            let rows = i * BAND..(i + 1) * BAND;
            let mut edges = Edges::default();
            deblock.find_edges(&mut edges, &blocks, rows.clone());
            deblock.smooth_vertical_edges(&mut edges, header, planes, rows.clone());
            deblock.smooth_horizontal_edges(&mut edges, header, planes, rows.start + 1..rows.end);
        });
        // The edges between two of the bands lie in the middle of these.
        self.change_bands(planes, BAND / 2, |i, planes| {
            let row = (i + 1) * BAND;
            let mut edges = Edges::default();
            deblock.find_edges(&mut edges, &blocks, row..row + 2);
            deblock.smooth_horizontal_edges(&mut edges, header, planes, row..row + 1);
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
        let deblock = Deblock::new(self.sequence, header);
        let mut edges = Edges::default();
        deblock.find_edges(&mut edges, &self.blocks(header), around.clone());
        deblock.smooth_vertical_in_plane(&mut edges, header, plane, &mut samples, around);
        // The edges below the last row change samples above them too.
        let rows = rows.start..rows.end + 1;
        deblock.smooth_horizontal_in_plane(&mut edges, header, plane, &mut samples, rows);
        samples
    }
}

/// The price of levels that are by so many steps higher or lower than those of the superblock before.
/// It takes about twice as many bits, but other frames show the result again.
fn change_price(steps: i8) -> f32 {
    let bits = match steps.unsigned_abs() {
        0 => 0.3,
        1 => 2.5,
        2 => 3.5,
        _ => 6.0,
    };
    bits * BIT_PRICE
}

/// Makes a choice for each of several places, so that the sum of what they cost is as low as possible.
/// `places` says for each place what the choices cost, and whether the last choice has to go on there.
/// `prices` are for going from one choice to another. Returns the costs and the choices. `start` is
/// what the first place would go on with.
fn cheapest_way<const N: usize>(
    places: impl Iterator<Item = ([f32; N], bool)>,
    start: usize,
    prices: &[[f32; N]; N],
) -> (f32, Vec<usize>) {
    let mut costs = [f32::INFINITY; N];
    costs[start] = 0.0;
    // For each place, the best choice before each of its choices
    let mut before = Vec::new();
    for (own, is_fixed) in places {
        let best: [(f32, usize); N] = array::from_fn(|choice| {
            if is_fixed {
                return (costs[choice], choice);
            }
            let others = (0..N).map(|other| (costs[other] + prices[other][choice], other));
            others.min_by(|a, b| a.0.total_cmp(&b.0)).expect("there are some choices")
        });
        costs = array::from_fn(|choice| best[choice].0 + own[choice]);
        before.push(best.map(|(_, other)| other));
    }
    let ends = costs.iter().copied().enumerate().min_by(|a, b| a.1.total_cmp(&b.1));
    let (mut choice, cost) = ends.expect("there are some choices");
    let mut choices = vec![0; before.len()];
    for (output, before) in choices.iter_mut().zip(&before).rev() {
        *output = choice;
        choice = before[choice];
    }
    (cost, choices)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::tests::Random;

    #[test]
    fn finds_the_cheapest_way() {
        const CHOICES: usize = 3;
        const PLACES: u32 = 6;
        let mut random = Random::new(1);
        for _ in 0..50 {
            let mut number = |limit: usize| random.below(limit) as f32;
            let prices = [[(); CHOICES]; CHOICES].map(|row| row.map(|_| number(30)));
            let places: Vec<([f32; CHOICES], bool)> = (0..PLACES)
                .map(|_| ([(); CHOICES].map(|_| number(50)), number(4) == 0.0))
                .collect();
            let (cost, choices) = cheapest_way(places.iter().cloned(), 1, &prices);
            let add_up = |choices: &[usize]| {
                let mut last = 1;
                let costs = choices.iter().zip(&places).map(|(&choice, (own, is_fixed))| {
                    let price = match is_fixed {
                        true if choice != last => f32::INFINITY,
                        true => 0.0,
                        false => prices[last][choice],
                    };
                    last = choice;
                    price + own[choice]
                });
                costs.sum::<f32>()
            };
            assert_eq!(cost, add_up(&choices));
            for all in 0..CHOICES.pow(PLACES) {
                let choice = |i: u32| all / CHOICES.pow(i) % CHOICES;
                let choices: Vec<usize> = (0..PLACES).map(choice).collect();
                assert!(cost <= add_up(&choices), "{choices:?} costs less than {cost}");
            }
        }
    }
}
