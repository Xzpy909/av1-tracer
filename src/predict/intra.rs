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

impl IntraMode {
    /// The angle of a mode with a direction. It is 90 for straight down, and 180 for to the right.
    #[inline(always)]
    pub fn angle(self) -> Option<usize> {
        const ANGLES: [i32; 8] = [90, 180, 45, 135, 113, 157, 203, 67];
        if self.filter.is_some() || !mode::is_directional(self.mode) {
            return None;
        }
        let angle = ANGLES[usize::from(self.mode - mode::V) % 8];
        Some((angle + 3 * i32::from(self.angle_delta)) as usize)
    }

    /// How many samples above and to the left are needed for an area, counted from its corner.
    #[inline(always)]
    pub fn reach(self, width: usize, height: usize) -> (usize, usize) {
        match self.angle() {
            Some(..90) => (width + height, 0),
            Some(90) => (width, 0),
            Some(180) => (0, height),
            Some(181..) => (0, width + height),
            _ => (width, height),
        }
    }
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

pub(super) fn smooth_weights(count: usize) -> &'static [i16] {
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

    /// Prepares another prediction with the same memory. What is in the edges does not matter until they
    /// are filled in again.
    pub fn set_size(&mut self, width_log2: usize, height_log2: usize, bit_depth: u8) {
        (self.width_log2, self.height_log2) = (width_log2, height_log2);
        self.bit_depth = bit_depth;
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
        place: (usize, usize),
        above: usize,
        left: usize,
    ) {
        // The part that belongs to the block and to the one behind it
        let length = self.width() + self.height();
        self.load_parts(samples, place, (above, left), (length, length));
    }

    /// The same if only the first samples of the edges are needed. See [`IntraMode::reach`].
    #[inline(always)]
    pub fn load_parts<T: Sample>(
        &mut self,
        samples: &Grid<T>,
        (y, x): (usize, usize),
        (above, left): (usize, usize),
        (needed_above, needed_left): (usize, usize),
    ) {
        self.have_above = above > 0;
        self.have_left = left > 0;
        let base = 1 << (self.bit_depth - 1);
        if needed_above > 0 {
            let mut known = above.min(needed_above);
            let edge = &mut self.above[START..];
            let last = if known > 0 {
                let row = samples.tail(y - 1, x);
                copy_samples(row, known, edge);
                row[known - 1].to_u16()
            } else if left > 0 {
                samples[(y, x - 1)].to_u16()
            } else {
                base - 1
            };
            while known < needed_above {
                edge[known..known + 16].fill(last);
                known += 16;
            }
        }
        if needed_left > 0 {
            let mut known = left.min(needed_left);
            let edge = &mut self.left[START..];
            let last = if known > 0 {
                let column = Rows::<_, 1>::new((samples.tail(y, x - 1), samples.stride()), known);
                let edge = &mut edge[..known];
                for i in 0..known {
                    edge[i] = column.row(i)[0].to_u16();
                }
                edge[known - 1]
            } else if above > 0 {
                samples[(y - 1, x)].to_u16()
            } else {
                base + 1
            };
            while known < needed_left {
                edge[known..known + 16].fill(last);
                known += 16;
            }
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
        mode: IntraMode,
        edge_filter: impl FnOnce() -> Option<EdgeFilter>,
        output: &mut [T],
        stride: usize,
    ) {
        if let Some(filter) = mode.filter {
            predict_filtered(self, &FILTER_PAIRS[filter], output, stride);
        } else if let Some(angle) = mode.angle() {
            directional::predict(self, angle, edge_filter(), output, stride);
        } else {
            predict_plain(self, mode.mode, output, stride);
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

/// Copies the samples of a row. The output has some room behind them.
#[inline(always)]
fn copy_samples<T: Sample>(row: &[T], count: usize, output: &mut [u16]) {
    // Whole groups are faster, and there are nearly always enough samples for them.
    let all = count.next_multiple_of(16);
    if let (Some(row), Some(output)) = (row.get(..all), output.get_mut(..all)) {
        for (output, row) in output.as_chunks_mut::<16>().0.iter_mut().zip(row.as_chunks::<16>().0)
        {
            for i in 0..16 {
                output[i] = row[i].to_u16();
            }
        }
        return;
    }
    for (output, sample) in output.iter_mut().zip(&row[..count]) {
        *output = sample.to_u16();
    }
}

/// Predicts an area at a position in a plane from the samples next to it, without a copy of them. This is
/// only possible for the simplest modes, and returns false for the others. `above` and `left` are how
/// many samples there are on each side.
#[inline(always)]
pub(crate) fn predict_directly<T: Sample>(
    samples: &mut Grid<T>,
    place: (usize, usize),
    size: TxSize,
    mode: IntraMode,
    (above, left): (usize, usize),
    bit_depth: u8,
) -> bool {
    let (width, height) = (size.width(), size.height());
    let is_average = mode.filter.is_none() && matches!(mode.mode, mode::DC | mode::CFL);
    let is_possible = match mode.angle() {
        Some(90) => above >= width,
        Some(180) => left >= height,
        None if is_average => (above >= width || above == 0) && (left >= height || left == 0),
        _ => false,
    };
    if !is_possible {
        return false;
    }
    let sides = match mode.angle() {
        Some(90) => Sides::Above,
        Some(_) => Sides::Left,
        None => Sides::Average(above > 0, left > 0),
    };
    match width {
        4 => predict_from::<_, 4>(samples, place, height, sides, bit_depth),
        8 => predict_from::<_, 8>(samples, place, height, sides, bit_depth),
        16 => predict_from::<_, 16>(samples, place, height, sides, bit_depth),
        32 => predict_from::<_, 32>(samples, place, height, sides, bit_depth),
        _ => predict_from::<_, 64>(samples, place, height, sides, bit_depth),
    }
    true
}

/// Where the samples for a simple mode come from.
#[derive(Clone, Copy)]
enum Sides {
    /// The same ones for each row
    Above,
    /// One for each row
    Left,
    /// The average of those above and to the left, if they are there
    Average(bool, bool),
}

fn predict_from<T: Sample, const W: usize>(
    samples: &mut Grid<T>,
    (y, x): (usize, usize),
    height: usize,
    sides: Sides,
    bit_depth: u8,
) {
    let stride = samples.stride();
    let row = match sides {
        Sides::Above => *samples.tail(y - 1, x).first_chunk().expect("the row is long enough"),
        Sides::Left => {
            for y in y..y + height {
                let sample = samples[(y, x - 1)];
                samples.row_mut(y, x..x + W).fill(sample);
            }
            return;
        }
        Sides::Average(have_above, have_left) => {
            let (mut sum, mut count) = (0, 0);
            if have_above {
                let row: &[T; W] = samples.tail(y - 1, x).first_chunk().expect("it is long enough");
                sum = row.iter().map(|sample| u32::from(sample.to_u16())).sum();
                count = W;
            }
            if have_left {
                let column = Rows::<_, 1>::new((samples.tail(y, x - 1), stride), height);
                for y in 0..height {
                    sum += u32::from(column.row(y)[0].to_u16());
                }
                count += height;
            }
            [T::new(average(sum, count, W.min(height), bit_depth)); W]
        }
    };
    let mut output = RowsMut::<_, W>::new((samples.tail_mut(y, x), stride), height);
    for y in 0..height {
        *output.row(y) = row;
    }
}

/// The average of `count` samples, which is the sum of one or two sides. `shorter` is the length of the
/// shorter side. Without samples, this is the value in the middle.
#[inline(always)]
pub(super) fn average(sum: u32, count: usize, shorter: usize, bit_depth: u8) -> i32 {
    if count == 0 {
        return 1 << (bit_depth - 1);
    }
    let all = (sum + count as u32 / 2) >> shorter.trailing_zeros();
    // Dividing by a number that the compiler knows is much faster.
    (match count >> shorter.trailing_zeros() {
        1 => all,
        2 => all / 2,
        3 => all / 3,
        4 => all / 4,
        _ => all / 5,
    }) as i32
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
                samples[i] = row.pair(simd.shorts(last_left));
                let row = simd.load_shorts::<_, N>(&smooth_weights(W)[i * N..]);
                weights[i] = row.pair(simd.shorts(256) - row);
            }
            let rows = smooth_weights(height);
            for y in 0..height {
                let row_weights = simd.short_pairs(rows[y], 256 - rows[y]);
                let row_samples = simd.short_pairs(left[y] as i16, last_above);
                for i in 0..COUNT {
                    let mixed = match mode {
                        mode::SMOOTH => {
                            let pairs = [samples[i], weights[i]];
                            simd.mix(&pairs, &[row_weights, row_samples], (256, 9))
                        }
                        mode::SMOOTH_V => simd.mix(&[samples[i]], &[row_weights], (128, 8)),
                        _ => simd.mix(&[weights[i]], &[row_samples], (128, 8)),
                    };
                    mixed.store::<_, N>(&mut output.row(y)[i * N..]);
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

    /// Only some of the samples around an area matter for a mode. So the result is the same if nothing
    /// else is loaded, or if the samples are used where they are.
    #[test]
    fn only_some_samples_are_needed() {
        fn check<T: Sample>(random: &mut Random, direct: &mut usize) {
            let (width_log2, height_log2) = (2 + random.below(5), 2 + random.below(5));
            if usize::abs_diff(width_log2, height_log2) > 2 {
                return;
            }
            let size = TxSize::from_log2(width_log2, height_log2);
            let (width, height) = (size.width(), size.height());
            let bit_depth = if size_of::<T>() == 1 { 8 } else { 10 };
            let mut grid = Grid::with_border(256, 256, 16, T::default());
            let values = 1 << [bit_depth, 2][random.below(2)];
            grid.data_mut().fill_with(|| T::new(random.below(values) as i32));

            let mode = IntraMode {
                mode: random.below(14) as u8,
                angle_delta: random.below(7) as i8 - 3,
                filter: (random.below(6) == 0 && width.max(height) < 64).then(|| random.below(5)),
            };
            let (y, x) = (4 * (1 + random.below(8)), 4 * (1 + random.below(8)));
            // There are some samples, or all of them, or none.
            let mut count = |own: usize, other: usize| match random.below(4) {
                0 => 0,
                1 => 4 * (1 + random.below((own + other) / 4)),
                2 => own,
                _ => own + other,
            };
            let (above, left) = (count(width, height), count(height, width));
            let is_smooth = random.below(2) == 0;
            let has_filter = random.below(4) > 0;
            let edge_filter =
                || has_filter.then(|| EdgeFilter::new(is_smooth, (y, x), size, (100, 100)));
            let run = |predictor: &IntraPredictor| {
                let mut output = vec![T::default(); width * height];
                predictor.run(mode, edge_filter, &mut output, width);
                output
            };

            let mut predictor = IntraPredictor::new(width_log2, height_log2, bit_depth);
            predictor.load_edges(&grid, (y, x), above, left);
            let expected = run(&predictor);

            let mut other = IntraPredictor::new(2, 2, 8);
            other.above.fill_with(|| random.below(1 << bit_depth) as u16);
            other.left.fill_with(|| random.below(1 << bit_depth) as u16);
            other.set_size(width_log2, height_log2, bit_depth);
            other.load_parts(&grid, (y, x), (above, left), mode.reach(width, height));
            let name = format!("{mode:?} {size:?} {above} {left} {has_filter} {is_smooth}");
            assert!(run(&other) == expected, "{name}");

            let before = grid.clone();
            if predict_directly(&mut grid, (y, x), size, mode, (above, left), bit_depth) {
                *direct += 1;
                for (i, row) in expected.chunks_exact(width).enumerate() {
                    assert!(grid.row(y + i, x..x + width) == row, "{name}, row {i}");
                    grid.row_mut(y + i, x..x + width)
                        .copy_from_slice(before.row(y + i, x..x + width));
                }
            }
            assert!(grid.data() == before.data(), "{name}: nothing else changes");
        }

        let (random, mut direct) = (&mut Random::new(5), 0);
        for _ in 0..10_000 {
            check::<u8>(random, &mut direct);
            check::<u16>(random, &mut direct);
        }
        assert!(direct > 1000, "{direct}");
    }
}
