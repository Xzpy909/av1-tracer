//! Removes noise from frames that many others depend on.
//!
//! The noise is different in each frame. If it stays in a frame that others are predicted from, it
//! costs bits there, and then again in the others, where it is wrong. The average of several
//! frames, after following the motion, has much less of it. The more noise there is, the more frames
//! it takes.
//!
//! The frame is also shown, so nothing else may get lost. In dark scenes, thin lines and the colors
//! of faces can be as weak as strong noise. So this first measures how much noise there is, and only
//! mixes what does not differ much more. Then [`finish`] brings back what would be visible.
//!
//! A frame without noise would also look different from those around it, which still have theirs. So
//! the frame keeps a part of the noise where not many others depend on it. This only matters if the
//! steps between levels are small enough to keep noise at all.

use super::follow::{area_of, noise_left, Follower, Place, Samples, Side, COUNT, SIZE, WHOLE};
use super::frame::Original;
use super::keep::{finish, PRECISION};
use super::quality::squared_error;
use crate::block::Mv;
use crate::grid::{split_into_bands, Grid, GridMut};
use crate::simd::{dispatch, Rows, RowsMut, Simd};
use crate::threads::Threads;

/// The number of luma samples in a block.
const AREA: usize = WHOLE * WHOLE;

/// The largest tolerance for squared differences between samples with 8 bits.
const MAX_TOLERANCE: f32 = 5.0;

/// The tolerance is at most so many times as large as the squared differences from noise.
const ABOVE_NOISE: f32 = 16.0;

/// Parts of blocks with a smaller mean squared difference between samples with 8 bits are the same
/// in both frames, so they tell nothing about the noise.
const SAME: f32 = 0.004;

/// So many of the parts that are not the same have nothing but noise.
const NOISY_PART: f32 = 0.25;

/// How far away the frames that help are.
const DISTANCES: [usize; 8] = [1, 2, 3, 5, 7, 9, 12, 16];

/// If there is less noise, those that are further away only blur the frame. This is for the squared
/// differences from noise between samples with 8 bits.
const REACH: f32 = 50.0;

/// The closest ones help with any noise.
const LEAST_REACH: usize = 3;

/// Videos that have been encoded before often repeat their noise until their next key frame, and
/// have other noise from there on. So where nothing moves, all frames that are even further away
/// help too, or at least those with this distance between them. They can differ so many times as
/// much.
const FAR_STEP: usize = 2;
const FAR_TOLERANCE: f32 = 2.0;

/// So many frames more than others need should be known, so that there are some of these.
pub(super) const MORE_FRAMES: usize = 3;

/// So much of the noise would be kept in a frame, compared with the squared differences from noise if
/// the steps between levels are one. With larger steps, more of the noise gets lost anyway. Then it
/// does not matter much for the frame itself if it goes before. But some of it always does.
const KEPT_NOISE: f32 = 60.0;
const LEAST_KEPT: f32 = 0.25;

/// Blocks stay like they are if less than this part of their noise should go.
const LEAST_SHARE: f32 = 0.05;

/// Samples count together in cells with so many of them on each side.
const CELL: usize = 4;

/// The number of cells in each row and column of a block.
const CELLS: usize = WHOLE / CELL;

/// The number of cells in each row and column of a part.
const PART_CELLS: usize = SIZE / CELL;

/// If the squared differences in a part are more than this many times as large as the tolerance,
/// the other frame shows something else there.
const LIMIT: f32 = 4.0;

/// Where a 4x4 area differs more than what is around it, at least this part of its own error counts.
/// This protects thin lines.
const LEAST_OWN: f32 = 0.7;

/// At edges, samples differ a lot after a motion that is only wrong by a small part of a sample. So
/// this part of the mean squared change from one sample to the next is tolerated too. It is about
/// what comes from a tenth of a sample. With more of it, weak lines that move would get lost.
const EDGES: f32 = 0.01;

/// How a frame should be cleaned.
pub(super) struct Cleaning<'a> {
    /// The other frames of its scene, before and after it. Both start with the closest one.
    pub others: [Vec<&'a Original>; 2],
    /// At most so many of them on each side help.
    pub reach: usize,
    /// The same for the frames after this one where it shows something new. Most later frames depend
    /// on that, so it should be the average of more of them. With this number, frames that are even
    /// further away on both sides help where nothing moves.
    pub reach_for_new: Option<usize>,
    /// How many other frames depend on each 16x16 luma samples.
    pub dependents: Grid<f32>,
    /// The size of the steps between levels, in samples with 8 bits.
    pub step: f32,
}

/// A frame to clean.
struct Cleaner<'a> {
    original: &'a Original,
    /// The frames before and after it.
    sides: [Side<'a>; 2],
    /// How far away those are that help.
    distances: Vec<usize>,
    /// Those that are further away only help where something is new.
    usual: usize,
    /// From here on, they only help where nothing moves.
    far: usize,
    /// How much of the noise should go in each 16x16 luma samples.
    shares: Grid<f32>,
    /// Another frame counts much less if the squared differences between the samples in a plane are
    /// larger.
    tolerances: [f32; 3],
}

/// Sums of the samples at each place of a block over several frames. The rows are as wide as the
/// block in the plane.
struct Sums {
    totals: Vec<f32>,
    /// How much all frames together count in each cell.
    weights: Cells,
    /// What is added to the tolerance in each cell, because there are edges.
    edges: Cells,
}

type Cells = [[f32; CELLS]; CELLS];

/// Mixes a frame with others that show almost the same. If there is no noise at all, this gives
/// nothing.
pub(super) fn clean(
    original: &Original,
    Cleaning { others, reach, reach_for_new, dependents, step }: Cleaning,
    threads: &Threads,
) -> Option<Original> {
    let [before, after] = others;
    let most = before.len().max(after.len());
    let sides = [Side::before(original, before), Side::after(original, after)];
    let mut cleaner = Cleaner {
        original,
        sides,
        distances: Vec::new(),
        usual: reach,
        far: usize::MAX,
        shares: dependents,
        tolerances: [0.0; 3],
    };
    let bit_depth = original.picture.bit_depth;
    // How much larger samples and their squares are than with 8 bits
    let unit = f32::from(1u16 << (bit_depth - 8));
    let same = SAME * unit.powi(2);
    // The closest frames often only repeat this one.
    let mut noise = DISTANCES.chunks(2).map(|steps| cleaner.measure_noise(steps, same, threads));
    let noise = noise.find(|noise| noise[0] > 0.0)?;
    let largest = step.powi(2).min(MAX_TOLERANCE) * unit.powi(2);
    cleaner.tolerances = noise.map(|noise| (ABOVE_NOISE * noise).clamp(same, largest));
    // What is gone is missing in this frame, and what is left is wrong in those that depend on it.
    let kept = (KEPT_NOISE * noise[0] / (step * unit).powi(2)).clamp(LEAST_KEPT, 1.0);
    cleaner.shares.data_mut().iter_mut().for_each(|value| *value /= *value + kept);
    let wanted = ((REACH * noise[0] / unit.powi(2)) as usize).max(LEAST_REACH);
    cleaner.usual = wanted.min(reach);
    let reach = wanted.min(reach_for_new.unwrap_or(reach));
    let close = DISTANCES.into_iter().take_while(|&steps| steps <= reach.min(most));
    cleaner.distances = close.collect();
    if reach_for_new.is_some() {
        cleaner.far = reach + 1;
        cleaner.distances.extend((reach + FAR_STEP..most + 1).step_by(FAR_STEP));
    }
    let grid = |plane: &Grid<u16>| Grid::new(plane.rows(), plane.columns(), 0);
    let mut planes: Vec<Grid<u16>> = original.planes().iter().map(grid).collect();
    let rows = planes[0].rows();
    let blocks = rows.len() / WHOLE * (planes[0].stride() / WHOLE);
    let bands =
        split_into_bands(&mut planes, rows, WHOLE, |plane| original.picture.shifts(plane).1);
    let bands = bands.into_iter().enumerate().collect();
    let cleaned = threads.in_parallel(bands, |(row, outputs)| cleaner.clean_row(row, outputs));
    let cleaned = cleaned.iter().sum::<usize>() as f32 / blocks as f32;
    for (i, (original_plane, plane)) in original.planes().iter().zip(&mut planes).enumerate() {
        let shares = (&cleaner.shares, original.picture.shifts(i));
        let limits = (step * unit, (1 << bit_depth) - 1);
        finish(original_plane, plane, shares, cleaned, limits, threads);
    }
    Some(original.with_planes(planes, threads))
}

impl Cleaner<'_> {
    /// Finds out how large the mean squared differences are in each plane where only the noise is
    /// different. Those up to `same` do not count. This looks at the frames that are so many steps
    /// away, but two of them are enough, and one fourth of the blocks.
    fn measure_noise(&self, steps: &[usize], same: f32, threads: &Threads) -> [f32; 3] {
        let samples = &self.original.planes()[0];
        let [rows, columns] = [samples.rows(), samples.columns()].map(|range| range.end / WHOLE);
        let planes = self.original.planes().len();
        let all = steps.iter().flat_map(|&steps| self.sides.each_ref().map(|side| (side, steps)));
        let others = all.filter(|(side, steps)| *steps <= side.frames.len()).take(2);
        let others: Vec<(&Side, usize)> = others.collect();
        let found = threads.in_parallel((0..rows).collect(), |row: usize| {
            let (mut follower, mut room) = (Follower::new(self.original), vec![0; AREA]);
            let mut found = [const { Vec::new() }; 3];
            for column in (2 * row % 4..columns).step_by(4) {
                let mut least = [[[f32::INFINITY; COUNT]; COUNT]; 3];
                for &(side, steps) in &others {
                    let other = side.frames[steps - 1];
                    let place = follower.find((row, column), side, steps, &Place::UNKNOWN);
                    for (plane, least) in least.iter_mut().enumerate().take(planes) {
                        let samples = match plane {
                            0 => follower.luma(),
                            _ => follower.color((row, column), other, &place, plane, &mut room),
                        };
                        let errors = self.errors((row, column), plane, samples, &place);
                        let pairs = least.as_flattened_mut().iter_mut().zip(errors.as_flattened());
                        for (least, error) in pairs.filter(|(_, &error)| error > same) {
                            *least = least.min(*error);
                        }
                    }
                }
                for (found, least) in found.iter_mut().zip(&least) {
                    found.extend(least.as_flattened().iter().filter(|error| error.is_finite()));
                }
            }
            found
        });
        [0, 1, 2].map(|i| {
            let mut errors: Vec<f32> = found.iter().flat_map(|found| &found[i]).copied().collect();
            errors.sort_by(f32::total_cmp);
            errors.get((NOISY_PART * errors.len() as f32) as usize).copied().unwrap_or_default()
        })
    }

    /// The mean squared differences between each part of a block and the samples from another frame.
    fn errors(
        &self,
        block: (usize, usize),
        plane: usize,
        (others, other_stride): Samples,
        place: &Place,
    ) -> [[f32; COUNT]; COUNT] {
        let area = area_of(self.original, plane, block);
        let (samples, stride) = samples_of(self.original, block, plane);
        let (width, height) = (area.width / COUNT, area.height / COUNT);
        let errors = |i: usize, j: usize| {
            let rows = (i * height..(i + 1) * height).map(|y| {
                let samples = &samples[y * stride + j * width..][..width];
                squared_error(samples, &others[y * other_stride + j * width..][..width])
            });
            let error = rows.sum::<u32>() as f32 / (width * height) as f32;
            // The filters between samples also remove some noise.
            error * 2.0 / (1.0 + noise_left(place.parts[i][j]))
        };
        std::array::from_fn(|i| std::array::from_fn(|j| errors(i, j)))
    }

    /// Cleans a row of blocks. `outputs` are its samples in each plane. Gives the number of blocks
    /// that are not just copied.
    fn clean_row(&self, row: usize, mut outputs: Vec<GridMut<u16>>) -> usize {
        let (mut follower, mut room) = (Follower::new(self.original), vec![0; AREA]);
        let mut sums: Vec<Sums> = outputs
            .iter()
            .map(|_| {
                let empty = [[0.0; CELLS]; CELLS];
                Sums { totals: vec![0.0; AREA], weights: empty, edges: empty }
            })
            .collect();
        let mut count = 0;
        for column in 0..self.original.planes()[0].stride() / WHOLE {
            let block = (row, column);
            for (i, sums) in sums.iter_mut().enumerate() {
                let samples = samples_of(self.original, block, i);
                start_sums(samples, self.original.picture.shifts(i), sums);
            }
            if self.most_share(block) >= LEAST_SHARE {
                self.add_frames(block, &mut follower, &mut room, &mut sums);
                count += 1;
            }
            for (i, (sums, output)) in sums.iter().zip(&mut outputs).enumerate() {
                let (area, stride) = (area_of(self.original, i, block), output.stride());
                let output = output.tail_mut(area.row, area.column);
                store_averages(sums, (area.shift_x, area.shift_y), output, stride);
            }
        }
        count
    }

    /// The largest part of the noise that should go somewhere in a block.
    fn most_share(&self, (row, column): (usize, usize)) -> f32 {
        // The shares change slowly from one 16x16 samples to the next, so those around count too.
        let around = |block: usize, count: usize| {
            let first = (block * COUNT).saturating_sub(1).min(count - 1);
            first..((block + 1) * COUNT + 1).min(count)
        };
        let columns = around(column, self.shares.columns().end);
        let rows = around(row, self.shares.rows().end);
        let shares = rows.flat_map(|row| self.shares.row(row, columns.clone()));
        shares.copied().fold(0.0, f32::max)
    }

    /// Adds what the other frames have at the place of a block.
    fn add_frames<'a>(
        &'a self,
        block: (usize, usize),
        follower: &mut Follower<'a>,
        room: &mut [u16],
        sums: &mut [Sums],
    ) {
        let [before, after] = &self.sides;
        let is_old = self.add_side(block, before, &[[true; COUNT]; COUNT], follower, room, sums);
        self.add_side(block, after, &is_old, follower, room, sums);
    }

    /// Adds what the frames on one side have. Those that are further away than usual only count for
    /// parts that are not old, or where nothing moves. Gives the parts that are there for more than
    /// half of the usual time.
    fn add_side<'a>(
        &'a self,
        block: (usize, usize),
        side: &'a Side<'a>,
        is_old: &[[bool; COUNT]; COUNT],
        follower: &mut Follower<'a>,
        room: &mut [u16],
        sums: &mut [Sums],
    ) -> [[bool; COUNT]; COUNT] {
        let (mut closer, mut is_missing) = (Place::UNKNOWN, false);
        let all_are_old = is_old.as_flattened().iter().all(|&is_old| is_old);
        let is_needed = |&steps: &usize| {
            let is_for_all = steps <= self.usual || steps >= self.far;
            steps <= side.frames.len() && (is_for_all || !all_are_old)
        };
        let mut distances = self.distances.iter().copied().filter(is_needed).peekable();
        // The number of steps to the last frame that has each part
        let mut last_steps = [[0; COUNT]; COUNT];
        while let Some(steps) = distances.next() {
            if let Some(&next) = distances.peek() {
                follower.load_early(block, side, next, &closer);
            }
            let is_far = steps >= self.far;
            if is_far && closer.parts.as_flattened().iter().all(|&mv| mv != Mv::ZERO) {
                break;
            }
            let other = side.frames[steps - 1];
            let place = if is_far { closer } else { follower.find(block, side, steps, &closer) };
            let counts = |i: usize, j: usize| match is_far {
                true => place.parts[i][j] == Mv::ZERO,
                false => steps <= self.usual || !is_old[i][j],
            };
            let mut errors = Errors {
                cells: [[0.0; CELLS]; CELLS],
                averages: [[0.0; COUNT]; COUNT],
                counts: std::array::from_fn(|i| std::array::from_fn(|j| counts(i, j))),
                tolerance: 0.0,
            };
            let factor = if is_far { FAR_TOLERANCE } else { 1.0 };
            let is_there = sums.iter_mut().enumerate().all(|(plane, sums)| {
                errors.tolerance = factor * self.tolerances[plane];
                let found = match plane {
                    _ if is_far => samples_of(other, block, plane),
                    0 => follower.luma(),
                    _ => follower.color(block, other, &place, plane, room),
                };
                let samples = samples_of(self.original, block, plane);
                let shifts = (plane > 0).then(|| other.picture.shifts(plane));
                add_plane(samples, found, shifts, &mut errors, sums)
            });
            if is_there {
                (closer, is_missing) = (place, false);
                let parts = last_steps.as_flattened_mut().iter_mut();
                for (last, error) in parts.zip(errors.averages.as_flattened()) {
                    *last = if *error <= LIMIT { steps } else { *last };
                }
            } else if is_missing {
                // It does not come back soon.
                break;
            } else {
                is_missing = true;
            }
        }
        let usual = self.usual.min(side.frames.len());
        last_steps.map(|last_steps| last_steps.map(|last| 2 * last > usual))
    }
}

/// The samples of a block in a plane of a frame.
fn samples_of(frame: &Original, block: (usize, usize), plane: usize) -> Samples<'_> {
    let (area, samples) = (area_of(frame, plane, block), &frame.planes()[plane]);
    (samples.tail(area.row, area.column), samples.stride())
}

/// The squared differences between the luma samples of a block and those from another frame. One
/// stands for the tolerance.
struct Errors {
    /// The averages in each cell, mixed with those around it.
    cells: Cells,
    /// The averages in each part.
    averages: [[f32; COUNT]; COUNT],
    /// Whether the part counts at all.
    counts: [[bool; COUNT]; COUNT],
    /// The tolerance in the plane that is added, where there are no edges.
    tolerance: f32,
}

dispatch! {
    /// Starts with the samples of a block. Its plane is smaller than luma by `shifts`.
    fn start_sums(samples: Samples, shifts: (usize, usize), sums: &mut Sums) = start_with;

    /// Adds a plane of a block. Color planes are smaller than luma by `shifts`. Luma comes first,
    /// and gives its errors. If all parts are too different, nothing is added, and the result is
    /// `false`.
    fn add_plane(
        samples: Samples,
        predicted: Samples,
        shifts: Option<(usize, usize)>,
        luma: &mut Errors,
        sums: &mut Sums,
    ) -> bool = add_plane_with;

    /// Stores the averages of all frames, `PRECISION` times as large.
    fn store_averages(
        sums: &Sums,
        shifts: (usize, usize),
        output: &mut [u16],
        stride: usize,
    ) = store_with;
}

#[inline(always)]
fn start_with(_: impl Simd, samples: Samples, (shift_x, shift_y): (usize, usize), sums: &mut Sums) {
    #[inline(always)]
    fn start<const W: usize>(samples: Samples, height: usize, sums: &mut Sums) {
        let samples = Rows::<_, W>::new(samples, height);
        let mut totals = RowsMut::<_, W>::new((&mut sums.totals, W), height);
        for (i, edges) in sums.edges.iter_mut().enumerate().take(height / CELL) {
            // The squared changes at both sides of each sample, in both directions
            let mut squares = [0.0; W];
            for y in CELL * i..CELL * (i + 1) {
                let (row, totals) = (samples.row(y), totals.row(y));
                for x in 0..W {
                    totals[x] = f32::from(row[x]);
                }
                for other in [y.saturating_sub(1), (y + 1).min(height - 1)] {
                    let other = samples.row(other);
                    for x in 0..W {
                        squares[x] += (totals[x] - f32::from(other[x])).powi(2);
                    }
                }
                for x in 0..W - 1 {
                    let square = (totals[x] - totals[x + 1]).powi(2);
                    squares[x] += square;
                    squares[x + 1] += square;
                }
            }
            for (edge, squares) in edges.iter_mut().zip(squares.chunks_exact(CELL)) {
                let sum = squares[0] + squares[1] + squares[2] + squares[3];
                *edge = EDGES / (2 * CELL * CELL) as f32 * sum;
            }
        }
    }
    sums.weights = [[1.0; CELLS]; CELLS];
    match shift_x {
        0 => start::<WHOLE>(samples, WHOLE >> shift_y, sums),
        _ => start::<{ WHOLE / 2 }>(samples, WHOLE >> shift_y, sums),
    }
}

#[inline(always)]
fn store_with(
    _: impl Simd,
    sums: &Sums,
    (shift_x, shift_y): (usize, usize),
    output: &mut [u16],
    stride: usize,
) {
    #[inline(always)]
    fn store<const W: usize>(sums: &Sums, height: usize, output: (&mut [u16], usize)) {
        let totals = Rows::<_, W>::new((&sums.totals, W), height);
        let mut output = RowsMut::<_, W>::new(output, height);
        for (i, weights) in sums.weights.iter().enumerate().take(height / CELL) {
            let mut factors = [0.0; W];
            for j in 0..W / CELL {
                factors[CELL * j..CELL * (j + 1)].fill(f32::from(PRECISION) / weights[j]);
            }
            for y in CELL * i..CELL * (i + 1) {
                let (totals, output) = (totals.row(y), output.row(y));
                for x in 0..W {
                    output[x] = (factors[x] * totals[x] + 0.5) as u16;
                }
            }
        }
    }
    match shift_x {
        0 => store::<WHOLE>(sums, WHOLE >> shift_y, (output, stride)),
        _ => store::<{ WHOLE / 2 }>(sums, WHOLE >> shift_y, (output, stride)),
    }
}

#[inline(always)]
fn add_plane_with(
    _: impl Simd,
    samples: Samples,
    predicted: Samples,
    shifts: Option<(usize, usize)>,
    luma: &mut Errors,
    sums: &mut Sums,
) -> bool {
    match shifts {
        Some((1, _)) => add_cells::<{ WHOLE / 2 }>(samples, predicted, shifts, luma, sums),
        _ => add_cells::<WHOLE>(samples, predicted, shifts, luma, sums),
    }
}

/// Does the work for a plane whose blocks are `W` samples wide.
#[inline(always)]
fn add_cells<const W: usize>(
    samples: Samples,
    predicted: Samples,
    shifts: Option<(usize, usize)>,
    luma: &mut Errors,
    sums: &mut Sums,
) -> bool {
    let (shift_x, shift_y) = shifts.unwrap_or((0, 0));
    let height = WHOLE >> shift_y;
    let samples = Rows::<_, W>::new(samples, height);
    let predicted = Rows::<_, W>::new(predicted, height);
    let mut errors = [[0.0; CELLS]; CELLS];
    for (i, errors) in errors.iter_mut().enumerate().take(height / CELL) {
        let mut squares = [0; W];
        for y in CELL * i..CELL * (i + 1) {
            let (a, b) = (samples.row(y), predicted.row(y));
            for x in 0..W {
                let difference = i32::from(a[x]) - i32::from(b[x]);
                squares[x] += difference * difference;
            }
        }
        for j in 0..W / CELL {
            let mut square = 0;
            for x in CELL * j..CELL * (j + 1) {
                square += squares[x];
            }
            let tolerance = luma.tolerance + sums.edges[i][j];
            errors[j] = square as f32 / ((CELL * CELL) as f32 * tolerance);
        }
    }
    if shifts.is_none() {
        let mut is_there = false;
        for (i, averages) in luma.averages.iter_mut().enumerate() {
            for (j, average) in averages.iter_mut().enumerate() {
                let rows = &errors[PART_CELLS * i..PART_CELLS * (i + 1)];
                let rows = rows.iter().map(|row| &row[PART_CELLS * j..PART_CELLS * (j + 1)]);
                *average = rows.flatten().sum::<f32>() / (PART_CELLS * PART_CELLS) as f32;
                if !luma.counts[i][j] {
                    *average = f32::INFINITY;
                }
                is_there |= *average <= LIMIT;
            }
        }
        if !is_there {
            return false;
        }
    }
    smooth(&mut errors, height / CELL, W / CELL);
    if shifts.is_none() {
        luma.cells = errors;
    }
    let mut totals = RowsMut::<_, W>::new((&mut sums.totals, W), height);
    for (i, (errors, weights)) in
        errors.iter().zip(&mut sums.weights).enumerate().take(height / CELL)
    {
        let mut factors = [0.0; W];
        for j in 0..W / CELL {
            let (row, column) = (i << shift_y, j << shift_x);
            let mut error = errors[j];
            if shifts.is_some() {
                // Color follows luma.
                error = 25.0 / 29.0 * error + 4.0 / 29.0 * luma.cells[row][column];
            }
            let average = luma.averages[row / PART_CELLS][column / PART_CELLS];
            let weight = if average <= LIMIT { weight(error, average) } else { 0.0 };
            weights[j] += weight;
            factors[CELL * j..CELL * (j + 1)].fill(weight);
        }
        for y in CELL * i..CELL * (i + 1) {
            let (predicted, totals) = (predicted.row(y), totals.row(y));
            for x in 0..W {
                totals[x] += factors[x] * f32::from(predicted[x]);
            }
        }
    }
    true
}

/// How much a sample counts, given the error around it and the average of its part.
#[inline(always)]
fn weight(error: f32, average: f32) -> f32 {
    let error = 5.0 / 6.0 * error + 1.0 / 6.0 * average;
    // Close to exp(-error), but without a tail
    let root = (1.0 - error / 4.0).max(0.0);
    (root * root) * (root * root)
}

/// Mixes each cell with those next to it. At the edges, the outermost ones count several times.
/// Cells that stand out keep most of what they have.
#[inline(always)]
fn smooth(cells: &mut Cells, rows: usize, columns: usize) {
    let own = *cells;
    for cells in cells.iter_mut().take(rows) {
        let old = *cells;
        for j in 0..columns {
            let (left, right) = (j.saturating_sub(1), (j + 1).min(columns - 1));
            cells[j] = 0.5 * old[j] + 0.25 * (old[left] + old[right]);
        }
    }
    let old = *cells;
    for i in 0..rows {
        let (above, below) = (i.saturating_sub(1), (i + 1).min(rows - 1));
        for j in 0..columns {
            let mixed = 0.5 * old[i][j] + 0.25 * (old[above][j] + old[below][j]);
            cells[i][j] = mixed.max(LEAST_OWN * own[i][j]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::importance;
    use super::*;
    use crate::encode::tests::{part, rectangles, Random};
    use crate::frame::Frame;
    use crate::header::{ChromaLayout, ColorInfo};

    const SIDE: usize = 2 * WHOLE;

    /// The usual size of the steps between levels.
    const STEP: f32 = 8.0;

    /// If so many frames depend on something, nearly all of its noise should go.
    const MANY: f32 = 1000.0;

    /// Cleans the first frame with those after it. Many frames depend on it.
    fn clean_first(
        frames: &[Original],
        reach: usize,
        reach_for_new: Option<usize>,
    ) -> Option<Original> {
        clean_part(frames, 0, (reach, reach_for_new), STEP, |_| MANY)
    }

    /// Cleans the frame with this index. `dependents` tells how many frames depend on each column of
    /// 16x16 luma samples.
    fn clean_part(
        frames: &[Original],
        index: usize,
        (reach, reach_for_new): (usize, Option<usize>),
        step: f32,
        dependents: impl Fn(usize) -> f32,
    ) -> Option<Original> {
        let count = SIDE / importance::SIZE;
        let mut counts = Grid::new(0..count, 0..count, 0.0);
        for row in 0..count {
            let counts = counts.row_mut(row, 0..count).iter_mut().enumerate();
            counts.for_each(|(column, value)| *value = dependents(column));
        }
        let others = [frames[..index].iter().rev().collect(), frames[index + 1..].iter().collect()];
        let cleaning = Cleaning { others, reach, reach_for_new, dependents: counts, step };
        clean(&frames[index], cleaning, &Threads::new(2))
    }

    /// The mean squared difference between two frames in the columns of a plane, without the rows
    /// that can move out of them.
    fn error(a: &Original, b: &Original, plane: usize, columns: std::ops::Range<usize>) -> f32 {
        let rows = a.planes()[plane].rows().end;
        let rows = rows / 8..rows - rows / 8;
        let errors = rows.clone().map(|row| {
            let [a, b] = [a, b].map(|frame| frame.planes()[plane].row(row, columns.clone()));
            squared_error(a, b)
        });
        errors.sum::<u32>() as f32 / (rows.len() * columns.len()) as f32
    }

    /// Several frames show the same that moves, and each has its own noise.
    #[test]
    fn noise_is_removed() {
        use ChromaLayout::{Monochrome, Yuv420, Yuv422, Yuv444};
        let mut random = Random::new(1);
        let mut pictures = [0; 3].map(|_| rectangles(2 * SIDE, &mut random));
        let samples = pictures.iter_mut().flat_map(|picture| picture.data_mut());
        samples.for_each(|sample| *sample = 10 + *sample / 2);
        for layout in [Monochrome, Yuv420, Yuv422, Yuv444] {
            let mut frame = |i: usize, noise: u16| {
                let planes: Vec<Vec<u16>> = (0..layout.planes())
                    .map(|plane| {
                        let (shift_x, shift_y) = if plane > 0 { layout.shifts() } else { (0, 0) };
                        let (row, column) = ((40 + 4 * i) >> shift_y, (54 - 2 * i) >> shift_x);
                        let columns = column..column + (SIDE >> shift_x);
                        let rows = row..row + (SIDE >> shift_y);
                        let samples =
                            rows.flat_map(|row| pictures[plane].row(row, columns.clone()));
                        let noisy = samples.map(|sample| {
                            sample + random.below(2 * usize::from(noise) + 1) as u16 - noise
                        });
                        noisy.collect()
                    })
                    .collect();
                let planes: Vec<&[u16]> = planes.iter().map(|plane| &plane[..]).collect();
                let frame = Frame::new(SIDE, SIDE, 8, layout, ColorInfo::default(), &planes);
                Original::new(&frame.unwrap(), &Threads::new(1))
            };
            let clear = frame(0, 0);
            let frames = [0, 1, 2, 3, 4, 5].map(|i| frame(i, 1));
            let result = clean_first(&frames, 5, None).expect("there is noise");
            for plane in 0..layout.planes() {
                let width = clear.planes()[plane].columns().end;
                let columns = width / 8..width - width / 8;
                let [before, after] =
                    [&frames[0], &result].map(|frame| error(frame, &clear, plane, columns.clone()));
                let place = format!("plane {plane} of {layout:?}");
                assert!(after < 0.45 * before, "the error in {place} is {after}, not {before}");
            }
        }
    }

    /// In the right half, the closest frames have the same noise.
    #[test]
    fn far_frames_help_where_nothing_moves() {
        let mut random = Random::new(1);
        let mut picture = rectangles(SIDE, &mut random);
        picture.data_mut().iter_mut().for_each(|sample| *sample = 10 + *sample / 2);
        let clear = part(&picture, 0, 0, SIDE);
        let mut noise = || {
            Grid::new(0..SIDE, 0..SIDE, 0_u16)
                .data()
                .iter()
                .map(|_| random.below(3) as u16)
                .collect::<Vec<u16>>()
        };
        let repeated = noise();
        let mut frames = |change: u16| -> Vec<Original> {
            let frame = |i: usize| {
                let (mut planes, noise) = (clear.planes().to_vec(), noise());
                for (place, sample) in planes[0].data_mut().iter_mut().enumerate() {
                    let is_repeated = place % SIDE >= SIDE / 2 && i <= FAR_STEP;
                    let change = if i > FAR_STEP { change } else { 0 };
                    *sample =
                        *sample + change + if is_repeated { &repeated } else { &noise }[place] - 1;
                }
                clear.with_planes(planes, &Threads::new(1))
            };
            (0..1 + 4 * FAR_STEP).map(frame).collect()
        };
        let right = SIDE / 2 + 8..SIDE;
        let all = frames(0);
        let error =
            |result: Option<&Original>| error(result.unwrap_or(&all[0]), &clear, 0, right.clone());
        let before = error(None);
        let [close, far] = [None, Some(1)].map(|reach| error(clean_first(&all, 1, reach).as_ref()));
        assert_eq!(close, before);
        assert!(far < 0.5 * before, "the error is {far} instead of {before}");
        // If everything has become a bit brighter, this is no noise.
        let all = frames(3);
        let result = clean_first(&all, 1, Some(1)).expect("there is noise");
        let after = error(Some(&result));
        assert!(after < 1.1 * before, "the error is {after} instead of {before}");
    }

    /// There is not much noise, but a part of the picture gets brighter, and a weak line moves. The
    /// first frame should stay like it is in both places.
    #[test]
    fn weak_changes_are_not_noise() {
        let mut random = Random::new(1);
        let picture = rectangles(SIDE, &mut random);
        let (area, line) = (64..112, 40);
        let frames = [0, 1, 2, 3].map(|i| {
            let mut frame = picture.clone();
            frame.fill(0..56, 0..SIDE, 60);
            for sample in frame.data_mut() {
                *sample = 20 + *sample / 2 + u16::from(random.below(16) == 0);
            }
            for row in area.clone() {
                let samples = frame.row_mut(row, area.clone());
                samples.iter_mut().for_each(|sample| *sample += 2 * i);
            }
            let samples = frame.row_mut(line - 7 * usize::from(i), 0..SIDE);
            samples.iter_mut().for_each(|sample| *sample -= 4);
            part(&frame, 0, 0, SIDE)
        });
        let result = clean_first(&frames, 3, None).expect("there is noise");
        for (rows, columns, limit) in [(area.clone(), area, 0.2), (line..line + 1, 8..120, 1.2)] {
            let [before, after] = [&frames[0], &result].map(|frame| {
                let samples = rows.clone().map(|row| frame.planes()[0].row(row, columns.clone()));
                let sum: u32 = samples.flatten().map(|&sample| u32::from(sample)).sum();
                sum as f32 / (rows.len() * columns.len()) as f32
            });
            assert!((after - before).abs() < limit, "{after} instead of {before} in rows {rows:?}");
        }
    }

    #[test]
    fn other_pictures_are_ignored() {
        let mut random = Random::new(1);
        let frame = part(&rectangles(SIDE, &mut random), 0, 0, SIDE);
        let mut noise = || {
            let mut planes = frame.planes().to_vec();
            planes[0].data_mut().iter_mut().for_each(|sample| *sample = random.below(256) as u16);
            frame.with_planes(planes, &Threads::new(1))
        };
        let others: Vec<Original> = (0..12).map(|_| noise()).collect();
        let frames: Vec<Original> = [frame].into_iter().chain(others).collect();
        if let Some(result) = clean_first(&frames, 2, Some(2)) {
            // Only a block with a single color can look like the space outside of a frame.
            let samples = result.planes()[0].data().iter().zip(frames[0].planes()[0].data());
            let largest = samples.map(|(&a, &b)| a.abs_diff(b)).max();
            assert!(largest <= Some(2), "{largest:?}");
        }
    }

    /// The right half shows something brighter in the frames before, so more of those after it help.
    #[test]
    fn new_things_are_averages_of_more_frames() {
        let mut random = Random::new(1);
        let pictures = [140, 10].map(|darkest| {
            let mut picture = rectangles(SIDE, &mut random);
            picture.data_mut().iter_mut().for_each(|sample| *sample = darkest + *sample / 3);
            part(&picture, 0, 0, SIDE)
        });
        let index = 4;
        let frames: Vec<Original> = (0..index + 13)
            .map(|i| {
                let mut planes = pictures[1].planes().to_vec();
                for row in 0..SIDE {
                    let samples = planes[0].row_mut(row, 0..SIDE);
                    if i < index {
                        let other = pictures[0].planes()[0].row(row, SIDE / 2..SIDE);
                        samples[SIDE / 2..].copy_from_slice(other);
                    }
                    samples.iter_mut().for_each(|sample| *sample += random.below(3) as u16);
                }
                pictures[1].with_planes(planes, &Threads::new(1))
            })
            .collect();
        let mut clear = pictures[1].planes().to_vec();
        clear[0].data_mut().iter_mut().for_each(|sample| *sample += 1);
        let clear = pictures[1].with_planes(clear, &Threads::new(1));
        let [usual, longer] = [None, Some(12)].map(|reach_for_new| {
            let result = clean_part(&frames, index, (2, reach_for_new), STEP, |_| MANY);
            let result = result.expect("there is noise");
            [8..SIDE / 2 - 8, SIDE / 2 + 8..SIDE - 8].map(|half| error(&result, &clear, 0, half))
        });
        assert!((longer[0] - usual[0]).abs() < 0.02 * usual[0], "{usual:?}, {longer:?}");
        assert!(usual[1] > 1.2 * usual[0] && longer[1] < 0.85 * usual[0], "{usual:?}, {longer:?}");
    }

    /// Other frames only depend on the left half.
    #[test]
    fn noise_stays_where_it_does_not_matter() {
        let mut random = Random::new(1);
        let clear = part(&Grid::new(0..SIDE, 0..SIDE, 100), 0, 0, SIDE);
        let frames = [0; 6].map(|_| {
            let mut planes = clear.planes().to_vec();
            planes[0]
                .data_mut()
                .iter_mut()
                .for_each(|sample| *sample = 98 + random.below(5) as u16);
            clear.with_planes(planes, &Threads::new(1))
        });
        let clean = |step: f32, dependents: f32| {
            let dependents = |column| if column < 4 { dependents } else { 0.0 };
            clean_part(&frames, 0, (5, None), step, dependents).expect("there is noise")
        };
        let result = clean(STEP, MANY);
        let [before, after] = [&frames[0], &result].map(|frame| error(frame, &clear, 0, 0..56));
        assert!(after < 0.4 * before, "the error is {after} instead of {before}");
        assert_eq!(error(&result, &frames[0], 0, SIDE / 2 + 8..SIDE), 0.0);
        // With large steps, the noise gets lost anyway. So more of it goes if only one frame depends
        // on this one.
        let [small, large] =
            [STEP, 5.0 * STEP].map(|step| error(&clean(step, 1.0), &frames[0], 0, 0..56));
        assert!(
            large > 1.5 * small,
            "the change is {large} with large steps, and {small} with small ones"
        );
    }

    /// Bright stripes whose edges are not always at the same place, but the difference is only a small
    /// part of a sample.
    #[test]
    fn noise_at_edges_is_removed() {
        let mut random = Random::new(1);
        let mut frame = |width: f32, noise: usize| {
            let mut picture = Grid::new(0..SIDE, 0..SIDE, 0);
            for row in 0..SIDE {
                for (column, sample) in picture.row_mut(row, 0..SIDE).iter_mut().enumerate() {
                    let distance = ((column % 16) as f32 - 7.5).abs();
                    let covered = (width / 2.0 + 0.5 - distance).clamp(0.0, 1.0);
                    let value = 20.0 + 200.0 * covered + random.below(2 * noise + 1) as f32;
                    *sample = value as u16 - noise as u16;
                }
            }
            part(&picture, 0, 0, SIDE)
        };
        let clear = frame(8.0, 0);
        let frames = [8.0, 8.06, 7.94, 8.04, 7.95, 7.98, 8.05].map(|width| frame(width, 1));
        let result = clean_first(&frames, 6, None).expect("there is noise");
        // The inner halves of the stripes, and of those between them
        let errors = [&frames[0], &result].map(|frame| {
            let middles = (0..SIDE / 8).map(|i| error(frame, &clear, 0, 8 * i + 6..8 * i + 10));
            middles.take(SIDE / 8 - 1).sum::<f32>()
        });
        let [before, after] = errors;
        assert!(after < 0.4 * before, "the error is {after} instead of {before}");
    }

    #[test]
    fn frames_without_noise_stay() {
        let picture = rectangles(SIDE, &mut Random::new(1));
        let frames = [0; 3].map(|_| part(&picture, 0, 0, SIDE));
        assert!(clean_first(&frames, 2, Some(2)).is_none());
    }
}
