//! Estimates how many other frames can use the fine detail of a frame.
//!
//! If a frame gets smaller steps between its levels, most of what it gains is detail that is a bit
//! smaller than a step. Others that are predicted from it only need this if they have the same
//! detail. Textures and lines are the same from frame to frame. But noise is not, and neither is
//! what another encoder has left of it.

use super::frame::Original;
use super::importance::SIZE;
use super::motion::Guesses;
use super::quality::WEIGHT_SIZE;
use super::transform::ForwardTransform;
use crate::block::TxSize;
use crate::grid::Grid;
use crate::simd::{dispatch, Floats, Mask, Simd};
use crate::threads::Threads;
use crate::transform::TxType;

/// A frame that others are predicted from.
pub(super) struct Detailed<'a> {
    /// The frame as it is encoded, so without the noise that was removed.
    pub frame: &'a Original,
    /// How much errors count in each 8x8 luma samples.
    pub weights: &'a Grid<f32>,
    /// The size of the steps in parts with the weight 1, in samples of the frame.
    pub step: f32,
}

/// A frame that is predicted from it.
pub(super) struct Dependent<'a> {
    pub frame: &'a Original,
    /// The number of frames between the two, plus one. It is negative if this one comes first.
    pub distance: isize,
    /// Where its blocks are in the other frame, compared with their places in this one.
    pub offsets: Guesses,
}

/// Which part of the fine detail is the same in another frame.
struct Similarity {
    distance: usize,
    shares: Grid<f32>,
}

/// The sums of a², ab and b², where a and b are coefficients of two frames.
type Products = [f32; 3];

impl Detailed<'_> {
    /// Estimates how many other frames can use the fine detail of each 16x16 luma samples. The
    /// scene goes on for `count` frames after this one.
    pub fn count_dependents(
        &self,
        dependents: Vec<Dependent>,
        count: usize,
        threads: &Threads,
    ) -> Grid<f32> {
        /// No more frames than this count. Things move or change until then, or new bits have
        /// replaced the detail.
        const MOST: usize = 48;
        /// Frames in front of this one are also predicted from others. So they need less from it.
        const BEFORE: f32 = 0.7;
        let compare = |other: Dependent| (other.distance, self.compare(&other));
        let (mut after, mut before) = (Vec::new(), Vec::new());
        for (distance, shares) in threads.in_parallel(dependents, compare) {
            let side = if distance > 0 { &mut after } else { &mut before };
            side.push(Similarity { distance: distance.unsigned_abs(), shares });
        }
        // For the last frame of a group, there may be only one that is a whole group away. Those
        // in between are more similar. They are often as similar as the frames before this one.
        if let Some(closest) = after.iter().min_by_key(|similarity| similarity.distance) {
            let closer = before.iter().filter(|other| other.distance < closest.distance);
            let expected = closer.map(|&Similarity { distance, ref shares }| {
                let mut shares = shares.clone();
                for (share, least) in shares.data_mut().iter_mut().zip(closest.shares.data()) {
                    *share = share.max(*least);
                }
                Similarity { distance, shares }
            });
            let expected: Vec<Similarity> = expected.collect();
            after.extend(expected);
        }
        after.sort_unstable_by_key(|similarity| similarity.distance);
        let size = (self.weights.rows().end, self.weights.columns().end);
        let size = [size.0, size.1].map(|size| (size * WEIGHT_SIZE).div_ceil(SIZE));
        let mut output = Grid::new(0..size[0], 0..size[1], 0.0);
        let mut add = |count: f32, shares: &Grid<f32>| {
            for (output, share) in output.data_mut().iter_mut().zip(shares.data()) {
                *output += count * share;
            }
        };
        let end = count.min(MOST) + 1;
        for (i, Similarity { distance, shares }) in after.iter().enumerate() {
            // This one stands for all frames up to the next one that is known.
            let start = if i == 0 { 1 } else { *distance };
            let next = after.get(i + 1).map_or(end, |next| next.distance.min(end));
            add(next.saturating_sub(start) as f32, shares);
        }
        for Similarity { distance, shares } in &before {
            add(BEFORE * *distance as f32, shares);
        }
        output
    }

    /// Finds out which part of the fine detail is the same in another frame.
    fn compare(&self, other: &Dependent) -> Grid<f32> {
        /// Coefficients between these parts of a step get lost, but not if it is smaller.
        const FINE: [f32; 2] = [0.25, 0.5];
        let (rows, columns) = (other.offsets.rows(), other.offsets.columns());
        let (own, samples) = (&self.frame.planes()[0], &other.frame.planes()[0]);
        let mut transform = ForwardTransform::default();
        transform.start(TxSize::T16x16);
        let mut block = [0; SIZE * SIZE];
        let mut products = Grid::new(rows.clone(), columns.clone(), [0.0; 3]);
        // Every other block tells enough.
        for row in rows.clone() {
            for column in columns.clone().skip(row % 2).step_by(2) {
                let (down, right) = other.offsets[(row, column)];
                let (row, column) = (row * SIZE, column * SIZE);
                let place = |start: usize, offset: i32, end: usize| {
                    (start as i32 + offset).clamp(0, (end - SIZE) as i32) as usize
                };
                let y = place(row, down, own.rows().end);
                let x = place(column, right, own.columns().end);
                load(own.tail(y, x), own.stride(), &mut block);
                // The average does not count.
                transform.run(TxType::DctDct, &block, 0)[0] = 0.0;
                load(samples.tail(row, column), samples.stride(), &mut block);
                transform.run(TxType::DctDct, &block, 1);
                let at = |place: usize, size: usize, end: usize| (place / size).min(end - 1);
                let weight = self.weights[(
                    at(y, WEIGHT_SIZE, self.weights.rows().end),
                    at(x, WEIGHT_SIZE, self.weights.columns().end),
                )];
                // The coefficients are 8 times as large as they would be in samples.
                let step = 8.0 * self.step / weight.sqrt();
                let limits = FINE.map(|part| part * step);
                let found = multiply(transform.results(0), transform.results(1), limits);
                let middle = SIZE / 2;
                let nearest = (at(y + middle, SIZE, rows.end), at(x + middle, SIZE, columns.end));
                for (sum, found) in products[nearest].iter_mut().zip(found) {
                    *sum += found;
                }
            }
        }
        let shares = add_up_around(&products).into_data().into_iter().map(|[aa, ab, bb]| {
            // This is the square of the correlation.
            (ab.max(0.0).powi(2) / (aa * bb).max(1e-9)).min(1.0)
        });
        Grid::from_data(rows, columns, shares.collect())
    }
}

/// For each place, gives the averages of what is around it. Single blocks can have hardly any
/// coefficients that count, so a part of the average of the frame is added.
fn add_up_around(values: &Grid<Products>) -> Grid<Products> {
    const REACH: isize = 2;
    const SHARE: f32 = 0.1;
    let size = (values.rows().end, values.columns().end);
    let places = move || (0..size.0).flat_map(move |row| (0..size.1).map(move |i| (row, i)));
    let pass = |input: &Grid<Products>, (down, across): (isize, isize)| {
        let mut output = Grid::new(0..size.0, 0..size.1, [0.0; 3]);
        for (row, column) in places() {
            let mut sums = [0.0; 3];
            for i in -REACH..=REACH {
                let row = row.saturating_add_signed(i * down).min(size.0 - 1);
                let column = column.saturating_add_signed(i * across).min(size.1 - 1);
                add(&mut sums, input[(row, column)], 1.0);
            }
            output[(row, column)] = sums;
        }
        output
    };
    let mut output = pass(&pass(values, (0, 1)), (1, 0));
    let mut average = [0.0; 3];
    values.data().iter().for_each(|&value| add(&mut average, value, 1.0));
    let count = (2 * REACH + 1).pow(2) as f32;
    let factor = SHARE * count / (size.0 * size.1) as f32;
    output.data_mut().iter_mut().for_each(|value| add(value, average, factor));
    output
}

fn add(sums: &mut Products, values: Products, factor: f32) {
    for (sum, value) in sums.iter_mut().zip(values) {
        *sum += factor * value;
    }
}

/// Loads a block of 16x16 samples.
fn load(samples: &[u16], stride: usize, output: &mut [i16; SIZE * SIZE]) {
    for (output, samples) in output.chunks_exact_mut(SIZE).zip(samples.chunks(stride)) {
        for (output, &sample) in output.iter_mut().zip(&samples[..SIZE]) {
            *output = sample as i16;
        }
    }
}

dispatch! {
    /// Multiplies the coefficients of two blocks with each other, where the size of those of the first
    /// one is between the limits.
    fn multiply(a: &[f32], b: &[f32], limits: [f32; 2]) -> Products = multiply_with;
}

#[inline(always)]
fn multiply_with<S: Simd>(simd: S, a: &[f32], b: &[f32], limits: [f32; 2]) -> Products {
    let [least, most] = limits.map(|limit| simd.floats(limit));
    let mut parts = [[0.0; SIZE]; 3];
    for column in (0..SIZE).step_by(S::LANES) {
        let mut sums = [simd.floats(0.0); 3];
        for start in (column..SIZE * SIZE).step_by(SIZE) {
            let [a, b] = [a, b].map(|values| simd.load_floats(&values[start..]));
            let counts = a.abs().is_above(least).and(most.is_above(a.abs()));
            let (a, b) = (a.only(counts), b.only(counts));
            sums = [sums[0] + a * a, sums[1] + a * b, sums[2] + b * b];
        }
        sums.into_iter().zip(&mut parts).for_each(|(sum, part)| sum.store(&mut part[column..]));
    }
    // The order is the same with all sizes of vectors, so that the results are too.
    parts.map(|part| part.iter().sum())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::tests::{part, Random};

    const SIDE: usize = 192;
    /// The first column of the right part.
    const MIDDLE: usize = 128;

    /// A picture with fine detail everywhere. In steps of 16, most of its coefficients get lost.
    fn texture(random: &mut Random) -> Grid<u16> {
        let samples = (0..(2 * SIDE).pow(2)).map(|_| 100 + random.below(17) as u16);
        Grid::from_data(0..2 * SIDE, 0..2 * SIDE, samples.collect())
    }

    /// Counts the frames that can use the detail of the left part and of the right part. The others
    /// come with their distances and with the places of their blocks.
    fn count(
        frame: &Original,
        others: &[(isize, &Original, (i32, i32))],
        count: usize,
    ) -> [f32; 2] {
        let blocks = SIDE / SIZE;
        let dependents = others.iter().map(|&(distance, frame, offset)| {
            let offsets = Grid::new(0..blocks, 0..blocks, offset);
            Dependent { frame, distance, offsets }
        });
        let weights = Grid::new(0..SIDE / WEIGHT_SIZE, 0..SIDE / WEIGHT_SIZE, 4.0);
        let detailed = Detailed { frame, weights: &weights, step: 32.0 };
        let counts = detailed.count_dependents(dependents.collect(), count, &Threads::new(2));
        [4, 10].map(|column| counts[(blocks / 2, column)])
    }

    /// The left part of the frames shows the same, which moves. The right part is different in each
    /// of them.
    fn frames(count: usize) -> Vec<Original> {
        let mut random = Random::new(1);
        let same = texture(&mut random);
        let frame = |i: usize| {
            let mut picture = texture(&mut random);
            for row in 0..SIDE {
                let moved = same.row(row + 2 * i, 3 * i..3 * i + MIDDLE);
                picture.row_mut(row, 0..MIDDLE).copy_from_slice(moved);
            }
            part(&picture, 0, 0, SIDE)
        };
        (0..count).map(frame).collect()
    }

    #[test]
    fn only_detail_that_stays_counts() {
        let frames = frames(4);
        let others = [1, 2, 3].map(|i| (1 << i, &frames[i], (2 * i as i32, 3 * i as i32)));
        for (length, most) in [(30, 30.0), (200, 48.0)] {
            let [same, different] = count(&frames[0], &others, length);
            assert!(same > 0.9 * most && same <= most, "{same} of {most} frames");
            assert!(different < 0.05 * most, "{different} of {most} frames");
        }
        // Without the motion, nothing is the same.
        let others = others.map(|(distance, frame, _)| (distance, frame, (0, 0)));
        assert!(count(&frames[0], &others, 30)[0] < 1.5);
    }

    /// The last frame of a group is compared with those in the group, and with one that is far away.
    #[test]
    fn frames_before_show_what_comes_next() {
        let frames = frames(4);
        let place = |i: usize| (2 * i as i32 - 4, 3 * i as i32 - 6);
        let other = |distance: isize, i: usize| (distance, &frames[i], place(i));
        // This one shows the same as the last frame, but at another place.
        let changed = (16, &frames[3], (0, 0));
        let before = [other(-8, 0), other(-4, 1)];
        let [alone, _] = count(&frames[2], &before, 0);
        assert!(alone > 6.0 && alone < 9.0, "{alone} frames");
        let [same, _] = count(&frames[2], &[before[0], before[1], other(16, 3)], 40);
        assert!(same > 35.0 + alone, "{same} frames");
        let [next, _] = count(&frames[2], &[before[0], before[1], changed], 40);
        assert!(next > 11.0 + alone && next < 15.5 + alone, "{next} frames");
    }
}
