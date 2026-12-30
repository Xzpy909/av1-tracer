//! Removes noise from frames that many others depend on.
//!
//! The noise is different in each frame. If it stays in a frame that others are predicted from, it
//! costs bits there, and then again in the others, where it is wrong. The average of several
//! frames, after following the motion, has much less of it.
//!
//! Videos that have been encoded before often repeat their noise for some frames, and then have
//! other noise for the next ones. So frames that are further away help too, where nothing moves, not
//! even by a fraction of a sample.

use super::frame::Original;
use super::motion::{find_place, guess_motion, refine, Guesses, MovedBlock};
use super::quality::squared_error;
use super::shifts::find_still_blocks;
use crate::block::Mv;
use crate::grid::{split_into_bands, Grid, GridMut};
use crate::predict::inter::{predict, Buffers, Motion, Scale, Source, ToSamples, SHARP};
use crate::simd::{dispatch, Rows, RowsMut, Simd};
use crate::threads::Threads;

/// Blocks with so many luma samples on each side move as a whole.
const SIZE: usize = 16;

/// The number of luma samples in a block.
const AREA: usize = SIZE * SIZE;

/// The largest tolerance for squared differences between samples with 8 bits.
const MAX_TOLERANCE: f32 = 10.0;

/// Frames that are far away are compared in cells with so many samples on each side.
const CELL: usize = 4;

/// The number of cells in each row and column of a block.
const CELLS: usize = SIZE / CELL;

/// If the squared differences in a block are more than this many times as large as the tolerance,
/// the other frame shows something else there.
const LIMIT: f32 = 4.0;

/// A frame to clean.
struct Cleaner<'a> {
    original: &'a Original,
    /// Other frames, and roughly where the parts of the frame are in them.
    others: Vec<(&'a Original, Guesses)>,
    /// Frames that are further away, before and after this one, and how much their blocks count. Those
    /// that move do not help.
    far: [Vec<(&'a Original, Grid<f32>)>; 2],
    /// Another frame counts much less if the squared differences between the samples are larger.
    tolerance: f32,
    /// See `Cleaning`.
    rings: &'static [i16],
}

/// Sums of the samples at each place of a block over several frames, and how much they count. The
/// rows are as wide as the block in the plane.
struct Sums {
    totals: [f32; AREA],
    weights: [f32; AREA],
}

/// Mixes a frame with others that show almost the same: some that are `close`, and some that are
/// `far` away, before and after it. The latter start with those that are closest. `step` is the size
/// of the steps between levels, in samples with 8 bits, and `rings` are those of `Cleaning`.
pub(super) fn clean(
    original: &Original,
    close: &[&Original],
    far: &[Vec<&Original>; 2],
    step: f32,
    rings: &'static [i16],
    threads: &Threads,
) -> Original {
    let others = threads
        .in_parallel(close.to_vec(), |other| (other, guess_motion(&original.luma, &other.luma)));
    let tolerance = step.powi(2).min(MAX_TOLERANCE);
    let far = far.each_ref().map(|frames| {
        threads.in_parallel(frames.clone(), |other| {
            (other, find_still_blocks(original, other, LIMIT * tolerance))
        })
    });
    let unit = (1u32 << (2 * (original.picture.bit_depth - 8))) as f32;
    let cleaner = Cleaner { original, others, far, tolerance: tolerance * unit, rings };
    let grid = |plane: &Grid<u16>| Grid::new(plane.rows(), plane.columns(), 0);
    let mut planes: Vec<Grid<u16>> = original.planes().iter().map(grid).collect();
    let rows = planes[0].rows();
    let bands = split_into_bands(&mut planes, rows, SIZE, |plane| original.picture.shifts(plane).1);
    let bands = bands.into_iter().enumerate().collect();
    threads.in_parallel(bands, |(row, mut outputs)| cleaner.clean_row(row, &mut outputs));
    original.with_planes(planes, threads)
}

impl Cleaner<'_> {
    /// Cleans a row of blocks. `outputs` are its samples in each plane.
    fn clean_row(&self, row: usize, outputs: &mut [GridMut<u16>]) {
        let mut buffers = Buffers::for_size(SIZE);
        for column in 0..self.original.planes()[0].stride() / SIZE {
            let mut sums = [const { Sums { totals: [0.0; AREA], weights: [1.0; AREA] } }; 3];
            for (i, sums) in sums.iter_mut().enumerate().take(outputs.len()) {
                let Part { samples, shifts, .. } = Part::new(self.original, i, (row, column));
                start_sums(samples, shifts, &mut sums.totals);
            }
            for (other, guesses) in &self.others {
                let mv = self.find_motion((row, column), other, guesses, &mut buffers);
                self.add((row, column), other, mv, &mut buffers, &mut sums);
            }
            for frames in &self.far {
                for (other, factors) in frames {
                    let factor = factors[(row, column)];
                    if factor == 0.0 {
                        // Later it can be back in its place.
                        continue;
                    }
                    if !self.add_far((row, column), other, factor, &mut sums) {
                        // Those that are even further away do not help either.
                        break;
                    }
                }
            }
            for (i, (sums, output)) in sums.iter().zip(&mut *outputs).enumerate() {
                let Part { start, shifts, .. } = Part::new(self.original, i, (row, column));
                let stride = output.stride();
                store_averages(sums, shifts, output.tail_mut(start.0, start.1), stride);
            }
        }
    }

    /// Finds out where a block is in another frame.
    fn find_motion(
        &self,
        (row, column): (usize, usize),
        other: &Original,
        guesses: &Guesses,
        buffers: &mut Buffers<u16>,
    ) -> Mv {
        let block = MovedBlock {
            place: ((row * SIZE) as isize, (column * SIZE) as isize),
            size: (SIZE, SIZE),
            current: &self.original.luma.planes[0],
            reference: &other.luma.planes[0],
            predicted: Mv::ZERO,
            prices: (1.0, 8.0),
        };
        let (last_row, last_column) = (guesses.rows().end - 1, guesses.columns().end - 1);
        let around = [row.saturating_sub(1), row, row + 1].map(|row| {
            [column.saturating_sub(1), column, column + 1]
                .map(|column| guesses[(row.min(last_row), column.min(last_column))])
        });
        let offset = find_place(&block, around.as_flattened()).offset;
        let start = Mv::new(offset.0 * 8, offset.1 * 8);
        let source = &self.original.planes()[0];
        let samples = source.tail(row * SIZE, column * SIZE);
        let mut predicted = [0; AREA];
        refine([start; 2], self.rings, 1, |mv| {
            self.predict(0, (row, column), other, mv, buffers, &mut predicted);
            let rows = samples.chunks(source.stride()).zip(predicted.chunks_exact(SIZE));
            rows.map(|(a, b)| squared_error(&a[..SIZE], b)).sum::<u32>() as f32
        })
    }

    /// Predicts a plane of a block from another frame.
    fn predict(
        &self,
        plane: usize,
        (row, column): (usize, usize),
        other: &Original,
        mv: Mv,
        buffers: &mut Buffers<u16>,
        output: &mut [u16],
    ) {
        let (shift_x, shift_y) = other.picture.shifts(plane);
        let (width, height) = (SIZE >> shift_x, SIZE >> shift_y);
        let motion = Motion {
            row: row * height,
            column: column * width,
            width,
            height,
            mv,
            shift_x,
            shift_y,
            scale: Scale::NONE,
            filters: [SHARP; 2],
        };
        let bit_depth = other.picture.bit_depth;
        let source = Source::new(&other.picture, plane);
        predict(&source, &motion, bit_depth, buffers, ToSamples::new(bit_depth), output, width);
    }

    /// Adds the samples of a block from another frame. They count less where they are different.
    fn add(
        &self,
        place: (usize, usize),
        other: &Original,
        mv: Mv,
        buffers: &mut Buffers<u16>,
        sums: &mut [Sums; 3],
    ) {
        let mut luma = Errors { values: [0.0; AREA], average: 0.0, scale: 1.0 / self.tolerance };
        for (i, sums) in sums.iter_mut().enumerate().take(other.planes().len()) {
            let mut predicted = [0; AREA];
            self.predict(i, place, other, mv, buffers, &mut predicted);
            let Part { samples, shifts, .. } = Part::new(self.original, i, place);
            if !add_plane(samples, &predicted, (i > 0).then_some(shifts), &mut luma, sums) {
                return;
            }
        }
    }

    /// Adds the samples at the same place in a frame that is far away. They count by a factor. If
    /// something moves there, nothing is added, and the result is `false`.
    fn add_far(
        &self,
        place: (usize, usize),
        other: &Original,
        factor: f32,
        sums: &mut [Sums; 3],
    ) -> bool {
        let (cells, scale) = ([[0.0; CELLS]; CELLS], 1.0 / self.tolerance);
        let mut luma = CellErrors { cells, average: 0.0, scale, factor };
        sums.iter_mut().enumerate().take(other.planes().len()).all(|(i, sums)| {
            let Part { samples, shifts, .. } = Part::new(self.original, i, place);
            let found = Part::new(other, i, place).samples;
            add_far_plane(samples, found, (i > 0).then_some(shifts), &mut luma, sums)
        })
    }
}

/// A block of a frame in one of the planes.
struct Part<'a> {
    /// The row and column of the first sample.
    start: (usize, usize),
    /// How much smaller the plane is than luma, as powers of two.
    shifts: (usize, usize),
    /// The samples from the first one on, and the distance between their rows.
    samples: (&'a [u16], usize),
}

impl<'a> Part<'a> {
    fn new(frame: &'a Original, plane: usize, (row, column): (usize, usize)) -> Self {
        let shifts = frame.picture.shifts(plane);
        let start = ((row * SIZE) >> shifts.1, (column * SIZE) >> shifts.0);
        let source = &frame.planes()[plane];
        Part { start, shifts, samples: (source.tail(start.0, start.1), source.stride()) }
    }
}

/// The squared differences between the luma samples of a block and those from another frame. One
/// stands for the tolerance.
struct Errors {
    values: [f32; AREA],
    average: f32,
    /// This makes them from squared differences.
    scale: f32,
}

/// The errors of cells in the luma plane, for a frame that is far away. One stands for the
/// tolerance.
struct CellErrors {
    cells: [[f32; CELLS]; CELLS],
    average: f32,
    /// This makes them from the average of the squared differences in a cell.
    scale: f32,
    /// How much the frame counts here if there are no errors.
    factor: f32,
}

dispatch! {
    /// Starts with the samples of a block. Its plane is smaller than luma by `shifts`.
    fn start_sums(
        samples: (&[u16], usize),
        shifts: (usize, usize),
        totals: &mut [f32; AREA],
    ) = start_with;

    /// Adds a plane of a block. Color planes are smaller than luma by `shifts`. Luma comes first,
    /// and gives its errors. If the block is too different, nothing is added, and the result is
    /// `false`.
    fn add_plane(
        samples: (&[u16], usize),
        predicted: &[u16; AREA],
        shifts: Option<(usize, usize)>,
        luma: &mut Errors,
        sums: &mut Sums,
    ) -> bool = add_plane_with;

    /// Does the same for a frame that is far away. This is simpler, because there can be many of
    /// them: all samples in a cell count the same.
    fn add_far_plane(
        samples: (&[u16], usize),
        found: (&[u16], usize),
        shifts: Option<(usize, usize)>,
        luma: &mut CellErrors,
        sums: &mut Sums,
    ) -> bool = add_far_plane_with;

    /// Stores the averages of all frames.
    fn store_averages(
        sums: &Sums,
        shifts: (usize, usize),
        output: &mut [u16],
        stride: usize,
    ) = store_with;
}

#[inline(always)]
fn start_with(
    _: impl Simd,
    samples: (&[u16], usize),
    (shift_x, shift_y): (usize, usize),
    totals: &mut [f32; AREA],
) {
    #[inline(always)]
    fn start<const W: usize>(samples: (&[u16], usize), height: usize, totals: &mut [f32; AREA]) {
        let samples = Rows::<_, W>::new(samples, height);
        let mut totals = RowsMut::<_, W>::new((totals, W), height);
        for y in 0..height {
            let (samples, totals) = (samples.row(y), totals.row(y));
            for x in 0..W {
                totals[x] = f32::from(samples[x]);
            }
        }
    }
    match shift_x {
        0 => start::<SIZE>(samples, SIZE >> shift_y, totals),
        _ => start::<{ SIZE / 2 }>(samples, SIZE >> shift_y, totals),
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
        let weights = Rows::<_, W>::new((&sums.weights, W), height);
        let mut output = RowsMut::<_, W>::new(output, height);
        for y in 0..height {
            let (totals, weights, output) = (totals.row(y), weights.row(y), output.row(y));
            for x in 0..W {
                output[x] = (totals[x] / weights[x] + 0.5) as u16;
            }
        }
    }
    match shift_x {
        0 => store::<SIZE>(sums, SIZE >> shift_y, (output, stride)),
        _ => store::<{ SIZE / 2 }>(sums, SIZE >> shift_y, (output, stride)),
    }
}

#[inline(always)]
fn add_plane_with(
    _: impl Simd,
    samples: (&[u16], usize),
    predicted: &[u16; AREA],
    shifts: Option<(usize, usize)>,
    luma: &mut Errors,
    sums: &mut Sums,
) -> bool {
    match shifts {
        Some((1, _)) => add_columns::<{ SIZE / 2 }>(samples, predicted, shifts, luma, sums),
        _ => add_columns::<SIZE>(samples, predicted, shifts, luma, sums),
    }
}

/// Does the work for a plane whose blocks are `W` samples wide.
#[inline(always)]
fn add_columns<const W: usize>(
    samples: (&[u16], usize),
    predicted: &[u16; AREA],
    shifts: Option<(usize, usize)>,
    luma: &mut Errors,
    sums: &mut Sums,
) -> bool {
    let (shift_x, shift_y) = shifts.unwrap_or((0, 0));
    let height = SIZE >> shift_y;
    let samples = Rows::<_, W>::new(samples, height);
    let predicted = Rows::<_, W>::new((predicted, W), height);
    let mut errors = [0.0; AREA];
    let mut rows = RowsMut::<_, W>::new((&mut errors, W), height);
    let mut columns = [0.0; W];
    for y in 0..height {
        let (a, b, errors) = (samples.row(y), predicted.row(y), rows.row(y));
        for x in 0..W {
            let difference = f32::from(a[x]) - f32::from(b[x]);
            errors[x] = difference * difference * luma.scale;
            columns[x] += errors[x];
        }
    }
    if shifts.is_none() {
        luma.values = errors;
        luma.average = columns.iter().sum::<f32>() / AREA as f32;
        if luma.average > LIMIT {
            return false;
        }
    }
    blur::<W>(&mut errors, height);
    let mut errors = RowsMut::<_, W>::new((&mut errors, W), height);
    let luma_rows = Rows::<_, SIZE>::new((&luma.values, SIZE), SIZE);
    let mut totals = RowsMut::<_, W>::new((&mut sums.totals, W), height);
    let mut weights = RowsMut::<_, W>::new((&mut sums.weights, W), height);
    for y in 0..height {
        let errors = errors.row(y);
        if shifts.is_some() {
            // Color follows luma.
            let luma = luma_rows.row(y << shift_y);
            for x in 0..W {
                errors[x] = 25.0 / 29.0 * errors[x] + 4.0 / 29.0 * luma[(x << shift_x) % SIZE];
            }
        }
        let (predicted, totals, weights) = (predicted.row(y), totals.row(y), weights.row(y));
        for x in 0..W {
            let weight = weight(errors[x], luma.average);
            totals[x] += weight * f32::from(predicted[x]);
            weights[x] += weight;
        }
    }
    true
}

/// How much a sample counts, given the error around it and the average of its block.
#[inline(always)]
fn weight(error: f32, average: f32) -> f32 {
    let error = 5.0 / 6.0 * error + 1.0 / 6.0 * average;
    // Close to exp(-error), but without a tail
    let root = (1.0 - error / 4.0).max(0.0);
    (root * root) * (root * root)
}

#[inline(always)]
fn add_far_plane_with(
    _: impl Simd,
    samples: (&[u16], usize),
    found: (&[u16], usize),
    shifts: Option<(usize, usize)>,
    luma: &mut CellErrors,
    sums: &mut Sums,
) -> bool {
    match shifts {
        Some((1, _)) => add_cells::<{ SIZE / 2 }>(samples, found, shifts, luma, sums),
        _ => add_cells::<SIZE>(samples, found, shifts, luma, sums),
    }
}

/// Does the work for a plane whose blocks are `W` samples wide.
#[inline(always)]
fn add_cells<const W: usize>(
    samples: (&[u16], usize),
    found: (&[u16], usize),
    shifts: Option<(usize, usize)>,
    luma: &mut CellErrors,
    sums: &mut Sums,
) -> bool {
    let (shift_x, shift_y) = shifts.unwrap_or((0, 0));
    let height = SIZE >> shift_y;
    let samples = Rows::<_, W>::new(samples, height);
    let found = Rows::<_, W>::new(found, height);
    let mut errors = [[0.0; CELLS]; CELLS];
    let mut total = 0.0;
    for (i, errors) in errors.iter_mut().enumerate().take(height / CELL) {
        let mut squares = [0; W];
        for y in CELL * i..CELL * (i + 1) {
            let (a, b) = (samples.row(y), found.row(y));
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
            errors[j] = luma.scale / (CELL * CELL) as f32 * square as f32;
            total += errors[j];
        }
    }
    if shifts.is_none() {
        luma.average = total / (CELLS * CELLS) as f32;
        if luma.average > LIMIT {
            return false;
        }
    }
    smooth(&mut errors, height / CELL, W / CELL);
    if shifts.is_none() {
        luma.cells = errors;
    }
    let mut totals = RowsMut::<_, W>::new((&mut sums.totals, W), height);
    let mut weights = RowsMut::<_, W>::new((&mut sums.weights, W), height);
    for (i, errors) in errors.iter().enumerate().take(height / CELL) {
        let mut factors = [0.0; W];
        for j in 0..W / CELL {
            let mut error = errors[j];
            if shifts.is_some() {
                // Color follows luma.
                let luma = luma.cells[(i << shift_y) % CELLS][(j << shift_x) % CELLS];
                error = 25.0 / 29.0 * error + 4.0 / 29.0 * luma;
            }
            let weight = luma.factor * weight(error, luma.average);
            factors[CELL * j..CELL * (j + 1)].fill(weight);
        }
        for y in CELL * i..CELL * (i + 1) {
            let (found, totals, weights) = (found.row(y), totals.row(y), weights.row(y));
            for x in 0..W {
                totals[x] += factors[x] * f32::from(found[x]);
                weights[x] += factors[x];
            }
        }
    }
    true
}

/// Mixes each cell with those next to it. At the edges, the outermost ones count several times.
#[inline(always)]
fn smooth(cells: &mut [[f32; CELLS]; CELLS], rows: usize, columns: usize) {
    let old = *cells;
    for i in 0..rows {
        for j in 0..columns {
            let (left, right) = (j.saturating_sub(1), (j + 1).min(columns - 1));
            cells[i][j] = 0.5 * old[i][j] + 0.25 * (old[i][left] + old[i][right]);
        }
    }
    let old = *cells;
    for i in 0..rows {
        let (above, below) = (i.saturating_sub(1), (i + 1).min(rows - 1));
        for j in 0..columns {
            cells[i][j] = 0.5 * old[i][j] + 0.25 * (old[above][j] + old[below][j]);
        }
    }
}

/// Replaces each value by the average of the 5x5 around it. The rows have `W` values. At the edges,
/// the outermost ones count several times.
#[inline(always)]
fn blur<const W: usize>(values: &mut [f32; AREA], height: usize) {
    let mut rows = RowsMut::<_, W>::new((values, W), height);
    for y in 0..height {
        let row = rows.row(y);
        let mut around = [0.0; SIZE + 4];
        around[2..W + 2].copy_from_slice(row);
        around[..2].fill(row[0]);
        around[W + 2..W + 4].fill(row[W - 1]);
        for x in 0..W {
            let sum = around[x] + around[x + 1] + around[x + 2] + around[x + 3] + around[x + 4];
            row[x] = 1.0 / 25.0 * sum;
        }
    }
    let old = *values;
    let old = Rows::<_, W>::new((&old, W), height);
    let mut rows = RowsMut::<_, W>::new((values, W), height);
    for y in 0..height {
        let (above, below) = ([y.saturating_sub(2), y.saturating_sub(1)], [y + 1, y + 2]);
        let (a, b, c) = (old.row(above[0]), old.row(above[1]), old.row(y));
        let (d, e) = (old.row(below[0].min(height - 1)), old.row(below[1].min(height - 1)));
        let row = rows.row(y);
        for x in 0..W {
            row[x] = a[x] + b[x] + c[x] + d[x] + e[x];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::tests::{part, rectangles, Random};

    const SIDE: usize = 128;

    /// The mean squared difference between two frames, without the parts that can move out of them.
    fn error(a: &Original, b: &Original) -> f32 {
        let columns = 16..SIDE - 16;
        let rows = columns.clone().map(|row| {
            let [a, b] = [a, b].map(|frame| frame.planes()[0].row(row, columns.clone()));
            squared_error(a, b)
        });
        rows.sum::<u32>() as f32 / columns.len().pow(2) as f32
    }

    /// Several frames show the same that moves, and each has its own noise.
    #[test]
    fn noise_is_removed() {
        let mut random = Random::new(1);
        let mut picture = rectangles(2 * SIDE, &mut random);
        picture.data_mut().iter_mut().for_each(|sample| *sample = 10 + *sample / 2);
        let clear = part(&picture, 50, 50, SIDE);
        let frames: Vec<Original> = (0..5)
            .map(|i| {
                let mut planes = part(&picture, 44 + 3 * i, 54 - 2 * i, SIDE).planes().to_vec();
                for sample in planes[0].data_mut() {
                    *sample = *sample + random.below(9) as u16 - 4;
                }
                clear.with_planes(planes, &Threads::new(1))
            })
            .collect();
        let others = [&frames[1], &frames[0], &frames[3], &frames[4]];
        let result = clean(&frames[2], &others, &[vec![], vec![]], 20.0, &[4, 1], &Threads::new(2));
        let (before, after) = (error(&frames[2], &clear), error(&result, &clear));
        assert!(after < 0.45 * before, "the error is {after} instead of {before}");
    }

    /// The closest frames have the same noise, and those far away have other noise.
    #[test]
    fn far_frames_help_where_nothing_moves() {
        let mut random = Random::new(1);
        let clear = part(&rectangles(SIDE, &mut random), 0, 0, SIDE);
        let mut noisy = |change: u16| {
            let mut planes = clear.planes().to_vec();
            for sample in planes[0].data_mut() {
                *sample += 10 + change + random.below(5) as u16 - 2;
            }
            clear.with_planes(planes, &Threads::new(1))
        };
        let (frame, far) = (noisy(0), [0; 8].map(&mut noisy));
        let (close, threads) = ([&frame, &frame], &Threads::new(2));
        let clean = |before: &[Original], after: &[Original]| {
            let far = [before, after].map(|frames| frames.iter().collect());
            clean(&frame, &close, &far, 20.0, &[4, 1], threads)
        };
        let [before, after] = [&frame, &clean(&far[..3], &far[3..])].map(|frame| {
            let bright = clear.planes()[0].data().iter().map(|&sample| sample + 10);
            let differences = bright.zip(frame.planes()[0].data()).map(|(a, &b)| a.abs_diff(b));
            differences.map(|difference| u32::from(difference).pow(2)).sum::<u32>()
        });
        assert!(2 * after < before, "the error is {after} instead of {before}");
        // If everything has become a bit brighter, this is no noise.
        let brighter = [noisy(3)];
        assert!(clean(&[], &brighter).planes()[0].data() == frame.planes()[0].data());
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
        let result =
            clean(&frame, &[&noise()], &[vec![&noise()], vec![]], 20.0, &[4, 1], &Threads::new(2));
        // Only a block with a single color can look like the space outside of a frame.
        let samples = result.planes()[0].data().iter().zip(frame.planes()[0].data());
        let largest = samples.map(|(&a, &b)| a.abs_diff(b)).max();
        assert!(largest <= Some(2), "{largest:?}");
    }
}
