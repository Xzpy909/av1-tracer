//! Prediction from the samples above and to the left of a block.

use super::directional;
use crate::block::{mode, TxSize};
use crate::grid::Grid;
use crate::sample::Sample;
use crate::simd::{dispatch, Aligned, Ints, Rows, RowsMut, Shorts, Simd};

/// The largest number of samples on each side of a block that matter: its width and height.
pub(super) const MAX_LENGTH: usize = 128;

/// Position 0 of an edge in its array. Vectors can begin before it.
pub(super) const START: usize = 32;

/// The samples above a block, or the ones to the left.
pub(super) type Edge = Aligned<[u16; START + MAX_LENGTH + 32]>;

/// The samples around a block, and what is known about it.
pub(crate) struct IntraPredictor {
    pub(super) above: Edge,
    pub(super) left: Edge,
    /// The sample between the two edges.
    pub(super) corner: u16,
    pub width_log2: usize,
    pub height_log2: usize,
    /// Whether there are samples above and to the left. If not, the edges have replacements.
    pub(super) have_above: bool,
    pub(super) have_left: bool,
    pub(super) bit_depth: u8,
}

/// How to predict an area from the samples around it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct IntraMode {
    pub mode: u8,
    /// Changes the angle of directional modes, in steps of 3 degrees.
    pub angle_delta: i8,
    /// Replaces the mode by one that predicts samples from others in the same area.
    pub filter: Option<usize>,
}

/// How to smooth the edges for directional modes.
#[derive(Clone, Copy)]
pub(crate) struct EdgeFilter {
    /// Whether a block above or to the left uses a smooth mode.
    pub is_smooth: bool,
    /// The size of the part of the block that is inside the frame.
    pub visible_width: usize,
    pub visible_height: usize,
}

impl EdgeFilter {
    /// For an area at a position in a plane, both in samples. `end` is where the plane ends.
    pub fn new(is_smooth: bool, (y, x): (usize, usize), size: TxSize, end: (usize, usize)) -> Self {
        EdgeFilter {
            is_smooth,
            visible_width: size.width().min(end.1 - x),
            visible_height: size.height().min(end.0 - y),
        }
    }
}

/// Weights for the smooth modes. The ones for `n` samples start at index `n - 4`.
const SMOOTH_WEIGHTS: [i16; 124] = [
    255, 149, 85, 64, 255, 197, 146, 105, 73, 50, 37, 32, 255, 225, 196, 170, 145, 123, 102, 84,
    68, 54, 43, 33, 26, 20, 17, 16, 255, 240, 225, 210, 196, 182, 169, 157, 145, 133, 122, 111,
    101, 92, 83, 74, 66, 59, 52, 45, 39, 34, 29, 25, 21, 17, 14, 12, 10, 9, 8, 8, 255, 248, 240,
    233, 225, 218, 210, 203, 196, 189, 182, 176, 169, 163, 156, 150, 144, 138, 133, 127, 121, 116,
    111, 106, 101, 96, 91, 86, 82, 77, 73, 69, 65, 61, 57, 54, 50, 47, 44, 41, 38, 35, 32, 29, 27,
    25, 22, 20, 18, 16, 15, 13, 12, 10, 9, 8, 7, 6, 6, 5, 5, 4, 4, 4,
];

/// Weights of seven samples around 4x2 others: the corner, four above and two to the left.
const FILTER_TAPS: [[[i8; 7]; 8]; 5] = [
    [
        [-6, 10, 0, 0, 0, 12, 0],
        [-5, 2, 10, 0, 0, 9, 0],
        [-3, 1, 1, 10, 0, 7, 0],
        [-3, 1, 1, 2, 10, 5, 0],
        [-4, 6, 0, 0, 0, 2, 12],
        [-3, 2, 6, 0, 0, 2, 9],
        [-3, 2, 2, 6, 0, 2, 7],
        [-3, 1, 2, 2, 6, 3, 5],
    ],
    [
        [-10, 16, 0, 0, 0, 10, 0],
        [-6, 0, 16, 0, 0, 6, 0],
        [-4, 0, 0, 16, 0, 4, 0],
        [-2, 0, 0, 0, 16, 2, 0],
        [-10, 16, 0, 0, 0, 0, 10],
        [-6, 0, 16, 0, 0, 0, 6],
        [-4, 0, 0, 16, 0, 0, 4],
        [-2, 0, 0, 0, 16, 0, 2],
    ],
    [
        [-8, 8, 0, 0, 0, 16, 0],
        [-8, 0, 8, 0, 0, 16, 0],
        [-8, 0, 0, 8, 0, 16, 0],
        [-8, 0, 0, 0, 8, 16, 0],
        [-4, 4, 0, 0, 0, 0, 16],
        [-4, 0, 4, 0, 0, 0, 16],
        [-4, 0, 0, 4, 0, 0, 16],
        [-4, 0, 0, 0, 4, 0, 16],
    ],
    [
        [-2, 8, 0, 0, 0, 10, 0],
        [-1, 3, 8, 0, 0, 6, 0],
        [-1, 2, 3, 8, 0, 4, 0],
        [0, 1, 2, 3, 8, 2, 0],
        [-1, 4, 0, 0, 0, 3, 10],
        [-1, 3, 4, 0, 0, 4, 6],
        [-1, 2, 3, 4, 0, 4, 4],
        [-1, 2, 2, 3, 4, 3, 3],
    ],
    [
        [-12, 14, 0, 0, 0, 14, 0],
        [-10, 0, 14, 0, 0, 12, 0],
        [-9, 0, 0, 14, 0, 11, 0],
        [-8, 0, 0, 0, 14, 10, 0],
        [-10, 12, 0, 0, 0, 0, 14],
        [-9, 1, 12, 0, 0, 0, 12],
        [-8, 0, 0, 12, 0, 1, 11],
        [-7, 0, 0, 1, 12, 1, 9],
    ],
];

/// The same weights by the filter. For each two of the seven samples, there is a list with the pairs
/// of weights for all results.
const FILTER_PAIRS: [[[i16; 16]; 4]; 5] = {
    let mut pairs = [[[0; 16]; 4]; 5];
    let mut i = 0;
    while i < 5 * 8 * 7 {
        let (filter, result, place) = (i / 56, i / 7 % 8, i % 7);
        let weight = FILTER_TAPS[filter][result][place];
        pairs[filter][place / 2][2 * result + place % 2] = weight as i16;
        i += 1;
    }
    pairs
};

fn smooth_weights(count: usize) -> &'static [i16] {
    &SMOOTH_WEIGHTS[count - 4..][..count]
}

impl IntraPredictor {
    /// Prepares a prediction. The edges have to be filled in with `load_edges`.
    pub fn new(width_log2: usize, height_log2: usize, bit_depth: u8) -> Self {
        IntraPredictor {
            above: Aligned([0; START + MAX_LENGTH + 32]),
            left: Aligned([0; START + MAX_LENGTH + 32]),
            corner: 0,
            width_log2,
            height_log2,
            have_above: false,
            have_left: false,
            bit_depth,
        }
    }

    pub(super) fn width(&self) -> usize {
        1 << self.width_log2
    }

    pub(super) fn height(&self) -> usize {
        1 << self.height_log2
    }

    /// Fills in the edges for a block at a position in a plane. `above` and `left` are how many
    /// samples there are on each side, counted from the corner of the block. There can be none, or
    /// more than needed.
    pub fn load_edges<T: Sample>(
        &mut self,
        samples: &Grid<T>,
        (y, x): (usize, usize),
        above: usize,
        left: usize,
    ) {
        self.have_above = above > 0;
        self.have_left = left > 0;
        let base = 1 << (self.bit_depth - 1);
        // The part that belongs to the block and to the one behind it
        let length = self.width() + self.height();
        let edge = &mut self.above[START..START + length];
        if above > 0 {
            let above = above.min(length);
            let row = samples.row(y - 1, x..x + above);
            for (value, sample) in edge.iter_mut().zip(row) {
                *value = sample.to_u16();
            }
            edge[above..].fill(row[above - 1].to_u16());
        } else {
            edge.fill(if left > 0 { samples[(y, x - 1)].to_u16() } else { base - 1 });
        }
        let edge = &mut self.left[START..START + length];
        if left > 0 {
            let left = left.min(length);
            let column = Rows::<_, 1>::new((samples.tail(y, x - 1), samples.stride()), left);
            for (i, value) in edge[..left].iter_mut().enumerate() {
                *value = column.row(i)[0].to_u16();
            }
            let last = edge[left - 1];
            edge[left..].fill(last);
        } else {
            edge.fill(if above > 0 { samples[(y - 1, x)].to_u16() } else { base + 1 });
        }
        self.corner = match (above > 0, left > 0) {
            (true, true) => samples[(y - 1, x - 1)].to_u16(),
            (true, false) => samples[(y - 1, x)].to_u16(),
            (false, true) => samples[(y, x - 1)].to_u16(),
            (false, false) => base,
        };
    }

    /// Predicts with any mode. Only directional ones need to know how to smooth the edges, if the
    /// video does that at all. For color that is predicted from luma, this gives the average.
    pub fn run<T: Sample>(
        &self,
        IntraMode { mode, angle_delta, filter }: IntraMode,
        edge_filter: impl FnOnce() -> Option<EdgeFilter>,
        output: &mut [T],
        stride: usize,
    ) {
        if let Some(filter) = filter {
            predict_filtered(self, &FILTER_PAIRS[filter], output, stride);
        } else if mode::is_directional(mode) {
            const ANGLES: [i32; 8] = [90, 180, 45, 135, 113, 157, 203, 67];
            let angle = ANGLES[usize::from(mode - mode::V)] + 3 * i32::from(angle_delta);
            directional::predict(self, angle as usize, edge_filter(), output, stride);
        } else {
            predict_plain(self, mode, output, stride);
        }
    }

    /// The average of the samples around the block.
    fn average(&self) -> u16 {
        let mut sum = 0;
        let mut count = 0;
        if self.have_above {
            sum += self.above[START..][..self.width()].iter().map(|&v| u32::from(v)).sum::<u32>();
            count += self.width() as u32;
        }
        if self.have_left {
            sum += self.left[START..][..self.height()].iter().map(|&v| u32::from(v)).sum::<u32>();
            count += self.height() as u32;
        }
        if count == 0 {
            return 1 << (self.bit_depth - 1);
        }
        ((sum + count / 2) / count) as u16
    }
}

dispatch! {
    /// Predicts with a mode that has no direction.
    fn predict_plain[T: Sample](
        predictor: &IntraPredictor,
        mode: u8,
        output: &mut [T],
        stride: usize,
    ) = plain_of_any_width;

    /// Predicts groups of 4x2 samples, each from the ones around it.
    fn predict_filtered[T: Sample](
        predictor: &IntraPredictor,
        weights: &[[i16; 16]; 4],
        output: &mut [T],
        stride: usize,
    ) = filtered;
}

/// Calls a function for blocks with a certain width, with a certain number of samples in each
/// vector, and this many vectors.
macro_rules! with_width {
    ($function:ident($simd:ident, $width:expr, $($argument:expr),*)) => {{
        let (four, eight) = ($simd.four(), $simd.eight());
        match $width {
            4 => $function::<_, T, 4, 4, 1>(four, $($argument),*),
            8 => $function::<_, T, 8, 8, 1>(four, $($argument),*),
            16 => $function::<_, T, 16, 16, 1>(eight, $($argument),*),
            32 if S::LANES == 16 => $function::<_, T, 32, 32, 1>($simd, $($argument),*),
            32 => $function::<_, T, 32, 16, 2>(eight, $($argument),*),
            _ if S::LANES == 16 => $function::<_, T, 64, 32, 2>($simd, $($argument),*),
            _ => $function::<_, T, 64, 16, 4>(eight, $($argument),*),
        }
    }};
}
pub(super) use with_width;

#[inline(always)]
fn plain_of_any_width<S: Simd, T: Sample>(
    simd: S,
    predictor: &IntraPredictor,
    mode: u8,
    output: &mut [T],
    stride: usize,
) {
    with_width!(plain(simd, predictor.width(), predictor, mode, output, stride))
}

#[inline(always)]
fn plain<S: Simd, T: Sample, const W: usize, const N: usize, const COUNT: usize>(
    simd: S,
    predictor: &IntraPredictor,
    mode: u8,
    output: &mut [T],
    stride: usize,
) {
    let height = predictor.height();
    let mut output = RowsMut::<_, W>::new((output, stride), height);
    let (above, left) = (&predictor.above[START..], &predictor.left[START..][..height]);
    let (last_above, last_left) = (above[W - 1] as i16, left[height - 1] as i16);
    let zero = simd.shorts(0);
    match mode {
        mode::SMOOTH | mode::SMOOTH_V | mode::SMOOTH_H => {
            // The samples above and the last one to the left in turns, and the weights for the
            // sample to the left and the last one above in the same order
            let (mut samples, mut weights) = ([[zero; 2]; COUNT], [[zero; 2]; COUNT]);
            for i in 0..COUNT {
                let row = simd.load_shorts::<_, N>(&above[i * N..]);
                samples[i] = row.interleave(simd.shorts(last_left));
                let row = simd.load_shorts::<_, N>(&smooth_weights(W)[i * N..]);
                weights[i] = row.interleave(simd.shorts(256) - row);
            }
            let rows = smooth_weights(height);
            for y in 0..height {
                let row_weights = simd.short_pairs(rows[y], 256 - rows[y]);
                let row_samples = simd.short_pairs(left[y] as i16, last_above);
                for i in 0..COUNT {
                    let mut parts = [simd.ints(0); 2];
                    for j in 0..2 {
                        let vertical = samples[i][j].multiply_pairs(row_weights);
                        let horizontal = weights[i][j].multiply_pairs(row_samples);
                        parts[j] = match mode {
                            mode::SMOOTH => (vertical + horizontal).offset(256).shift_right(9),
                            mode::SMOOTH_V => vertical.offset(128).shift_right(8),
                            _ => horizontal.offset(128).shift_right(8),
                        };
                    }
                    parts[0].pack(parts[1]).store::<_, N>(&mut output.row(y)[i * N..]);
                }
            }
        }
        mode::PAETH => {
            let corner = simd.shorts(predictor.corner as i16);
            for y in 0..height {
                let left = simd.shorts(left[y] as i16);
                let to_above = (left - corner).abs();
                for i in 0..COUNT {
                    // Whichever is closest to left + above - corner
                    let above = simd.load_shorts::<_, N>(&above[i * N..]);
                    let to_left = (above - corner).abs();
                    let to_corner = (above - corner + (left - corner)).abs();
                    let others = above.replace(to_above.is_above(to_corner), corner);
                    let closest = left.replace(to_left.is_above(to_above.min(to_corner)), others);
                    closest.store::<_, N>(&mut output.row(y)[i * N..]);
                }
            }
        }
        _ => {
            let average = simd.shorts(predictor.average() as i16);
            for y in 0..height {
                for i in 0..COUNT {
                    average.store::<_, N>(&mut output.row(y)[i * N..]);
                }
            }
        }
    }
}

#[inline(always)]
fn filtered<S: Simd, T: Sample>(
    simd: S,
    predictor: &IntraPredictor,
    weights: &[[i16; 16]; 4],
    output: &mut [T],
    stride: usize,
) {
    let simd = simd.eight();
    let (width, height) = (predictor.width(), predictor.height());
    let max = (1 << predictor.bit_depth) - 1;
    let mut pairs = [simd.shorts(0); 4];
    for i in 0..4 {
        pairs[i] = simd.load_shorts::<_, 16>(&weights[i]);
    }
    // For each two rows, the samples above them from the corner on, and those to the left of the
    // next group
    let mut above = [[0; 36]; 17];
    let mut left = [[0; 2]; 16];
    above[0][0] = predictor.corner as i16;
    for x in 0..width {
        above[0][x + 1] = predictor.above[START + x] as i16;
    }
    for i in 0..height / 2 {
        left[i] = [0, 1].map(|y| predictor.left[START + 2 * i + y] as i16);
        above[i + 1][0] = left[i][1];
    }
    // The groups on a diagonal do not depend on each other, so the processor can work on several
    // of them at once.
    let (rows, columns) = (height / 2, width / 4);
    for diagonal in 0..rows + columns - 1 {
        for row in (diagonal + 1).saturating_sub(columns)..rows.min(diagonal + 1) {
            let (x, y) = (4 * (diagonal - row), 2 * row);
            let [a, b, c, d, e] = *above[row][x..].first_chunk().expect("the rows are long enough");
            let [f, g] = left[row];
            let sum = simd.short_pairs(a, b).multiply_pairs(pairs[0])
                + simd.short_pairs(c, d).multiply_pairs(pairs[1])
                + simd.short_pairs(e, f).multiply_pairs(pairs[2])
                + simd.short_pairs(g, 0).multiply_pairs(pairs[3]);
            // Rounded away from zero, but negative results become zero anyway.
            let mut samples = [0u16; 8];
            sum.offset(8).shift_right(4).clamp(0, max).store_samples(&mut samples);
            let rows = [y, y + 1].map(|y| y * stride + x);
            for (start, samples) in rows.into_iter().zip(samples.chunks_exact(4)) {
                for (output, &sample) in output[start..start + 4].iter_mut().zip(samples) {
                    *output = T::new(i32::from(sample));
                }
            }
            left[row] = [samples[3] as i16, samples[7] as i16];
            for i in 0..4 {
                above[row + 1][x + 1 + i] = samples[4 + i] as i16;
            }
        }
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::encode::tests::Random;
    use crate::simd::with_all_vectors;

    /// Calls a function with the sizes of all blocks and some samples around them.
    pub(in crate::predict) fn for_all_sizes(mut test: impl FnMut(&IntraPredictor, &mut Random)) {
        let mut random = Random::new(1);
        for (width, height) in (2..7).flat_map(|width| (2..7).map(move |height| (width, height))) {
            for (bit_depth, base) in [(8, 1), (8, 100), (10, 1), (10, 900), (12, 1), (12, 4000)] {
                if usize::abs_diff(width, height) > 2 {
                    continue;
                }
                let mut predictor = IntraPredictor::new(width, height, bit_depth);
                let mut sample = || (base + random.below((1 << bit_depth) - base)) as u16;
                predictor.above[START..START + (1 << width) + (1 << height)].fill_with(&mut sample);
                predictor.left[START..START + (1 << width) + (1 << height)].fill_with(&mut sample);
                predictor.corner = sample();
                predictor.have_above = random.below(4) > 0;
                predictor.have_left = random.below(4) > 0;
                test(&predictor, &mut random);
            }
        }
    }

    /// One sample as in the specification.
    fn simple_sample(predictor: &IntraPredictor, mode: u8, (y, x): (usize, usize)) -> u16 {
        let (width, height) = (predictor.width(), predictor.height());
        let above = |x: usize| i32::from(predictor.above[START + x]);
        let left = |y: usize| i32::from(predictor.left[START + y]);
        let corner = i32::from(predictor.corner);
        let mix = |a: i32, b: i32, weight: i16| a * i32::from(weight) + b * i32::from(256 - weight);
        let vertical = mix(above(x), left(height - 1), smooth_weights(height)[y]);
        let horizontal = mix(left(y), above(width - 1), smooth_weights(width)[x]);
        let result = match mode {
            mode::SMOOTH => (vertical + horizontal + 256) >> 9,
            mode::SMOOTH_V => (vertical + 128) >> 8,
            mode::SMOOTH_H => (horizontal + 128) >> 8,
            mode::PAETH => {
                let base = above(x) + left(y) - corner;
                let choices = [left(y), above(x), corner];
                choices.into_iter().min_by_key(|sample| (sample - base).abs()).unwrap()
            }
            _ => i32::from(predictor.average()),
        };
        result as u16
    }

    #[test]
    fn modes_without_direction() {
        for_all_sizes(|predictor, _| {
            for mode in [mode::DC, mode::SMOOTH, mode::SMOOTH_V, mode::SMOOTH_H, mode::PAETH] {
                let places = (0..predictor.height())
                    .flat_map(|y| (0..predictor.width()).map(move |x| (y, x)));
                let expected: Vec<u16> =
                    places.map(|place| simple_sample(predictor, mode, place)).collect();
                with_all_vectors!(check_plain(predictor, mode, &expected));
            }
        });
    }

    fn check_plain<S: Simd>(simd: S, predictor: &IntraPredictor, mode: u8, expected: &[u16]) {
        let mut output = vec![0; expected.len()];
        plain_of_any_width(simd, predictor, mode, &mut output, predictor.width());
        assert_eq!(output, expected, "mode {mode}");
    }

    #[test]
    fn filters_go_from_group_to_group() {
        for_all_sizes(|predictor, random| {
            let (width, height) = (predictor.width(), predictor.height());
            if width.max(height) > 32 {
                return;
            }
            let filter = random.below(5);
            // All samples with a row above and a column to the left
            let mut samples = vec![vec![0; width + 1]; height + 1];
            samples[0][0] = i32::from(predictor.corner);
            (0..width).for_each(|x| samples[0][x + 1] = i32::from(predictor.above[START + x]));
            (0..height).for_each(|y| samples[y + 1][0] = i32::from(predictor.left[START + y]));
            for (y, x) in
                (0..height).step_by(2).flat_map(|y| (0..width).step_by(4).map(move |x| (y, x)))
            {
                let mut around = samples[y][x..x + 5].to_vec();
                around.extend([samples[y + 1][x], samples[y + 2][x]]);
                for (i, taps) in FILTER_TAPS[filter].iter().enumerate() {
                    let sum: i32 = taps.iter().zip(&around).map(|(&t, v)| i32::from(t) * v).sum();
                    let max = (1 << predictor.bit_depth) - 1;
                    samples[y + 1 + i / 4][x + 1 + i % 4] = ((sum + 8) >> 4).clamp(0, max);
                }
            }
            let expected: Vec<u16> =
                samples[1..].iter().flat_map(|row| row[1..].iter().map(|&v| v as u16)).collect();
            with_all_vectors!(check_filtered(predictor, filter, &expected));
        });
    }

    fn check_filtered<S: Simd>(
        simd: S,
        predictor: &IntraPredictor,
        filter: usize,
        expected: &[u16],
    ) {
        let mut output = vec![0; expected.len()];
        filtered(simd, predictor, &FILTER_PAIRS[filter], &mut output, predictor.width());
        assert_eq!(output, expected, "filter {filter}");
    }
}
