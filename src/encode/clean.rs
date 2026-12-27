//! Removes noise from frames that many others depend on.
//!
//! The noise is different in each frame. If it stays in a frame that others are predicted from, it
//! costs bits there, and then again in the others, where it is wrong. The average of several
//! frames, after following the motion, has much less of it.

use super::frame::Original;
use super::motion::{guess_motion, refine, Guesses, WholeSamples};
use super::quality::squared_error;
use crate::block::Mv;
use crate::predict::inter::{predict, Buffers, Motion, Scale, Source, ToSamples, SHARP};
use crate::simd::{dispatch, Rows, RowsMut, Simd};
use crate::threads::Threads;

/// So many frames before and after a frame help to clean it.
pub(super) const REACH: usize = 3;

/// Blocks with so many luma samples on each side move as a whole.
const SIZE: usize = 16;

/// The number of luma samples in a block.
const AREA: usize = SIZE * SIZE;

/// The largest tolerance for squared differences between samples with 8 bits.
const MAX_TOLERANCE: f32 = 15.0;

/// A frame to clean.
struct Cleaner<'a> {
    original: &'a Original,
    /// Other frames, and roughly where the parts of the frame are in them.
    others: Vec<(&'a Original, Guesses)>,
    /// Another frame counts much less if the squared differences between the samples are larger.
    tolerance: f32,
}

/// The samples of a plane in a row of blocks: sums over several frames, and how much they count.
struct Sums {
    totals: Vec<f32>,
    weights: Vec<f32>,
    stride: usize,
}

/// Mixes a frame with others that show almost the same. `step` is the size of the steps between
/// levels, in samples with 8 bits.
pub(super) fn clean(
    original: &Original,
    others: &[&Original],
    step: f32,
    threads: &Threads,
) -> Original {
    let others = threads
        .in_parallel(others.to_vec(), |other| (other, guess_motion(&original.luma, &other.luma)));
    let unit = (1u32 << (2 * (original.picture.bit_depth - 8))) as f32;
    let cleaner = Cleaner { original, others, tolerance: step.powi(2).min(MAX_TOLERANCE) * unit };
    let rows: Vec<usize> = (0..original.planes()[0].rows().end / SIZE).collect();
    let cleaned = threads.in_parallel(rows, |row| cleaner.clean_row(row));
    let mut planes = original.planes().to_vec();
    for (i, plane) in planes.iter_mut().enumerate() {
        let samples = cleaned.iter().flat_map(|row| &row[i]);
        plane.data_mut().iter_mut().zip(samples).for_each(|(output, &sample)| *output = sample);
    }
    original.with_planes(planes, threads)
}

impl Cleaner<'_> {
    /// Cleans a row of blocks. Gives the samples of each plane.
    fn clean_row(&self, row: usize) -> Vec<Vec<u16>> {
        let picture = &self.original.picture;
        let planes = self.original.planes().iter().enumerate().map(|(i, plane)| {
            let (stride, height) = (plane.stride(), SIZE >> picture.shifts(i).1);
            let samples = &plane.tail(row * height, 0)[..stride * height];
            let totals = samples.iter().map(|&sample| f32::from(sample)).collect();
            Sums { totals, weights: vec![1.0; stride * height], stride }
        });
        let mut planes: Vec<Sums> = planes.collect();
        let mut buffers = Buffers::for_size(SIZE);
        for place in (0..self.original.planes()[0].stride() / SIZE).map(|column| (row, column)) {
            for (other, guesses) in &self.others {
                let mv = self.find_motion(place, other, guesses, &mut buffers);
                self.add(place, other, mv, &mut buffers, &mut planes);
            }
        }
        let average = |(&total, &weight): (&f32, &f32)| (total / weight + 0.5) as u16;
        planes.iter().map(|p| p.totals.iter().zip(&p.weights).map(average).collect()).collect()
    }

    /// Finds out where a block is in another frame.
    fn find_motion(
        &self,
        (row, column): (usize, usize),
        other: &Original,
        guesses: &Guesses,
        buffers: &mut Buffers,
    ) -> Mv {
        let mut search = WholeSamples {
            place: ((row * SIZE) as isize, (column * SIZE) as isize),
            size: (SIZE, SIZE),
            current: &self.original.luma.planes[0],
            reference: &other.luma.planes[0],
            predicted: Mv::ZERO,
            prices: (1.0, 8.0),
            offset: (0, 0),
            cost: f32::INFINITY,
        };
        search.attempt((0, 0));
        let (last_row, last_column) = (guesses.rows().end - 1, guesses.columns().end - 1);
        for row in [row.saturating_sub(1), row, row + 1] {
            for column in [column.saturating_sub(1), column, column + 1] {
                search.attempt(guesses[(row.min(last_row), column.min(last_column))]);
            }
        }
        search.improve();
        let start = Mv::new(search.offset.0 * 8, search.offset.1 * 8);
        let source = &self.original.planes()[0];
        let samples = source.tail(row * SIZE, column * SIZE);
        let mut predicted = [0; AREA];
        refine([start; 2], &[4, 1], 1, |mv| {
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
        buffers: &mut Buffers,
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
        (row, column): (usize, usize),
        other: &Original,
        mv: Mv,
        buffers: &mut Buffers,
        planes: &mut [Sums],
    ) {
        let mut luma = Errors { values: [0.0; AREA], average: 0.0, scale: 1.0 / self.tolerance };
        for (i, sums) in planes.iter_mut().enumerate() {
            let shifts = self.original.picture.shifts(i);
            let (width, height) = (SIZE >> shifts.0, SIZE >> shifts.1);
            let mut predicted = [0; AREA];
            self.predict(i, (row, column), other, mv, buffers, &mut predicted);
            let source = &self.original.planes()[i];
            let samples = (source.tail(row * height, column * width), source.stride());
            let start = column * width;
            let sums = (&mut sums.totals[start..], &mut sums.weights[start..], sums.stride);
            if !add_plane(samples, &predicted, (i > 0).then_some(shifts), &mut luma, sums) {
                return;
            }
        }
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

/// Sums of samples and weights from a position on, and the distance between their rows
type BlockSums<'a> = (&'a mut [f32], &'a mut [f32], usize);

dispatch! {
    /// Adds a plane of a block. Color planes have a size that differs from luma by `shifts`. Luma
    /// comes first, and gives its errors. If the block is too different, nothing is added, and the
    /// result is `false`.
    fn add_plane(
        samples: (&[u16], usize),
        predicted: &[u16; AREA],
        shifts: Option<(usize, usize)>,
        luma: &mut Errors,
        sums: BlockSums,
    ) -> bool = add_plane_with;
}

#[inline(always)]
fn add_plane_with(
    _: impl Simd,
    samples: (&[u16], usize),
    predicted: &[u16; AREA],
    shifts: Option<(usize, usize)>,
    luma: &mut Errors,
    sums: BlockSums,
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
    (totals, weights, stride): BlockSums,
) -> bool {
    let (shift_x, shift_y) = shifts.unwrap_or((0, 0));
    let height = SIZE >> shift_y;
    let samples = Rows::<_, W>::new(samples, height);
    let predicted = Rows::<_, W>::new((predicted, W), height);
    let mut errors = [0.0; AREA];
    let mut rows = RowsMut::<_, W>::new((&mut errors, W), height);
    for y in 0..height {
        let (a, b, errors) = (samples.row(y), predicted.row(y), rows.row(y));
        for x in 0..W {
            let difference = f32::from(a[x]) - f32::from(b[x]);
            errors[x] = difference * difference * luma.scale;
        }
    }
    if shifts.is_none() {
        luma.values = errors;
        luma.average = errors.iter().sum::<f32>() / AREA as f32;
        if luma.average > 4.0 {
            return false;
        }
    }
    blur::<W>(&mut errors, height);
    let mut errors = RowsMut::<_, W>::new((&mut errors, W), height);
    let luma_rows = Rows::<_, SIZE>::new((&luma.values, SIZE), SIZE);
    let mut totals = RowsMut::<_, W>::new((totals, stride), height);
    let mut weights = RowsMut::<_, W>::new((weights, stride), height);
    for y in 0..height {
        let errors = errors.row(y);
        if shifts.is_some() {
            // Color follows luma.
            let luma = luma_rows.row(y << shift_y);
            for x in 0..W {
                errors[x] = (25.0 * errors[x] + 4.0 * luma[(x << shift_x) % SIZE]) / 29.0;
            }
        }
        let (predicted, totals, weights) = (predicted.row(y), totals.row(y), weights.row(y));
        for x in 0..W {
            let error = (5.0 * errors[x] + luma.average) / 6.0;
            // Close to exp(-error), but without a tail
            let root = (1.0 - error / 4.0).max(0.0);
            let weight = (root * root) * (root * root);
            totals[x] += weight * f32::from(predicted[x]);
            weights[x] += weight;
        }
    }
    true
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
            row[x] = sum / 25.0;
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
        let result = clean(&frames[2], &others, 20.0, &Threads::new(2));
        let (before, after) = (error(&frames[2], &clear), error(&result, &clear));
        assert!(after < 0.35 * before, "the error is {after} instead of {before}");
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
        let result = clean(&frame, &[&noise(), &noise()], 20.0, &Threads::new(2));
        // Only a block with a single color can look like the space outside of a frame.
        let samples = result.planes()[0].data().iter().zip(frame.planes()[0].data());
        let largest = samples.map(|(&a, &b)| a.abs_diff(b)).max();
        assert!(largest <= Some(2), "{largest:?}");
    }
}
