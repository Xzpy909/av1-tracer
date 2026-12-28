//! Prediction along a direction from the samples above and to the left of a block.

use super::intra::{with_width, Edge, EdgeFilter, IntraPredictor, MAX_LENGTH, START};
use crate::sample::Sample;
use crate::simd::{dispatch, Aligned, Ints, RowsMut, Shorts, Simd};

/// How far to move along the edge for each step away from it, in units of 1/64 sample. The index
/// is the angle to the edge divided by 3.
const DIRECTION_STEPS: [u16; 30] = [
    0, 1023, 547, 372, 273, 215, 178, 151, 132, 116, 102, 0, 90, 80, 71, 64, 57, 51, 45, 40, 35,
    31, 27, 23, 19, 15, 0, 11, 7, 3,
];

/// The samples above or to the left of a block, from the corner on, which is at `START - 1`. They
/// can be smooth, and there can be twice as many. What is behind the last one only follows
/// directions that go far.
type Line = Aligned<[u16; START + MAX_LENGTH + 64]>;

/// The line on one side of a block.
struct Side {
    line: Line,
    /// The base 2 logarithm of how many samples there are for each one of the block.
    scale: usize,
}

/// How to make a line from an edge.
struct Preparation {
    /// The number of samples behind the corner that are needed.
    length: usize,
    /// How many of them are inside of the frame.
    visible: usize,
    /// How much to smooth them, from 0 to 3.
    strength: usize,
    is_double: bool,
    max: i32,
}

dispatch! {
    /// Predicts a block. The angle is 90 for straight down, and 180 for to the right.
    pub(super) fn predict[T: Sample](
        predictor: &IntraPredictor,
        angle: usize,
        filter: Option<EdgeFilter>,
        output: &mut [T],
        stride: usize,
    ) = predict_any;
}

#[inline(always)]
fn predict_any<S: Simd, T: Sample>(
    simd: S,
    predictor: &IntraPredictor,
    angle: usize,
    filter: Option<EdgeFilter>,
    output: &mut [T],
    stride: usize,
) {
    let width = predictor.width();
    if angle == 90 || angle == 180 {
        return with_width!(straight(simd, width, predictor, angle == 90, output, stride));
    }
    let height = predictor.height();
    let (above, left, corner) = preparations(predictor, angle, filter);
    let mut side = Side { line: Aligned([0; START + MAX_LENGTH + 64]), scale: 0 };
    if angle < 90 {
        above.run(simd, &predictor.above, corner, &mut side);
        return with_width!(from_above(simd, width, height, angle, &mut side, output, stride));
    }
    left.run(simd, &predictor.left, corner, &mut side);
    with_width!(from_left(simd, width, height, angle, &side, output, stride));
    if angle < 180 {
        side.scale = 0;
        above.run(simd, &predictor.above, corner, &mut side);
        with_width!(mix_above(simd, width, height, angle, &side, output, stride));
    }
}

/// Copies the samples above or to the left.
#[inline(always)]
fn straight<S: Simd, T: Sample, const W: usize, const N: usize, const COUNT: usize>(
    simd: S,
    predictor: &IntraPredictor,
    is_down: bool,
    output: &mut [T],
    stride: usize,
) {
    let mut output = RowsMut::<_, W>::new((output, stride), predictor.height());
    for y in 0..predictor.height() {
        let row = output.row(y);
        for i in 0..COUNT {
            let samples = match is_down {
                true => simd.load_shorts::<_, N>(&predictor.above[START + i * N..]),
                false => simd.shorts(predictor.left[START + y] as i16),
            };
            samples.store::<_, N>(&mut row[i * N..]);
        }
    }
}

/// How to use the edges above and to the left for an angle, and the sample between them.
fn preparations(
    predictor: &IntraPredictor,
    angle: usize,
    filter: Option<EdgeFilter>,
) -> (Preparation, Preparation, u16) {
    let (width, height) = (predictor.width(), predictor.height());
    let size = width + height;
    // The edges behind the block only matter for some directions.
    let (more_above, more_left) = match angle {
        0..90 => (height, 0),
        90..180 => (0, 0),
        _ => (0, width),
    };
    let max = (1 << predictor.bit_depth) - 1;
    let mut corner = predictor.corner;
    let (length, visible) = (width + more_above, width + more_above);
    let mut above = Preparation { length, visible, strength: 0, is_double: false, max };
    let (length, visible) = (height + more_left, height + more_left);
    let mut left = Preparation { length, visible, strength: 0, is_double: false, max };
    if let Some(filter) = filter {
        if more_above + more_left == 0 && size >= 24 {
            let [left, middle, above] =
                [predictor.left[START], corner, predictor.above[START]].map(u32::from);
            corner = ((left * 5 + middle * 6 + above * 5 + 8) >> 4) as u16;
        }
        let limit = if filter.is_smooth { 8 } else { 16 };
        let (from_above, from_left) = (angle.abs_diff(90), angle.abs_diff(180));
        above.visible = filter.visible_width + more_above;
        left.visible = filter.visible_height + more_left;
        if predictor.have_above {
            above.strength = edge_strength(size, filter.is_smooth, from_above);
        }
        if predictor.have_left {
            left.strength = edge_strength(size, filter.is_smooth, from_left);
        }
        above.is_double = size <= limit && from_above < 40;
        left.is_double = size <= limit && from_left < 40;
    }
    (above, left, corner)
}

/// How much to smooth an edge, from 0 to 3. This depends on the sum of the width and height of the
/// block, and on the angle between the direction and the edge.
fn edge_strength(size: usize, is_smooth: bool, angle: usize) -> usize {
    // The smallest angles for each strength
    const NEVER: usize = 90;
    let limits = match (is_smooth, size) {
        (false, 0..=8) => [56, NEVER, NEVER],
        (false, 9..=16) => [40, NEVER, NEVER],
        (false, 17..=24) => [8, 16, 32],
        (false, 25..=32) => [0, 4, 32],
        (true, 0..=8) => [40, 64, NEVER],
        (true, 9..=16) => [20, 48, NEVER],
        (true, 17..=24) => [4, 4, 4],
        _ => [0, 0, 0],
    };
    limits.iter().filter(|&&limit| angle >= limit).count()
}

impl Preparation {
    /// Fills a line. The rest of it stays the same.
    #[inline(always)]
    fn run<S: Simd>(self, simd: S, edge: &Edge, corner: u16, side: &mut Side) {
        side.line[START - 2..START].fill(corner);
        if self.strength > 0 {
            // Edges that are smooth never have twice as many samples.
            self.smooth(simd.eight(), edge, corner, &mut side.line);
        } else if self.is_double {
            side.scale = 1;
            self.double(simd.four(), edge, corner, &mut side.line);
        } else {
            for i in (START..START + self.length).step_by(16) {
                simd.eight().load_shorts::<_, 16>(&edge[i..]).store::<_, 16>(&mut side.line[i..]);
            }
        }
    }

    /// Smooths all samples but the corner.
    #[inline(always)]
    fn smooth<S: Simd>(&self, simd: S, edge: &Edge, corner: u16, line: &mut Line) {
        for x in (0..self.visible).step_by(16) {
            let around = around::<_, 16, 5>(simd, edge, x, corner, self.visible);
            // The weights are 0 4 8 4 0, or 0 5 6 5 0, or 2 4 4 4 2. The sums have up to 16 bits.
            let [a, b, c, d, e] = around;
            let sum = b + c + d;
            let more = match self.strength {
                1 => c + c + (c + c),
                2 => sum + c,
                _ => a + e + (a + e),
            };
            let sum = sum + sum + (sum + sum) + more + simd.shorts(8);
            sum.shift_right_unsigned(4).store::<_, 16>(&mut line[START + x..]);
        }
        // What is outside of the frame stays the same.
        if self.visible < self.length {
            let outside = START + self.visible..START + self.length;
            line[outside.clone()].copy_from_slice(&edge[outside]);
        }
    }

    /// Puts a new sample between each two others. The result starts at position -2.
    #[inline(always)]
    fn double<S: Simd>(&self, simd: S, edge: &Edge, corner: u16, line: &mut Line) {
        for x in (0..self.length).step_by(8) {
            let [a, b, c, d] = around::<_, 8, 4>(simd, edge, x, corner, self.length);
            let (outer, inner) = (a.interleave(d), b.interleave(c));
            let mut sums = [simd.ints(0); 2];
            for i in 0..2 {
                let sum = inner[i].multiply_pairs(simd.shorts(9));
                let sum = sum - outer[i].multiply_pairs(simd.shorts(1));
                sums[i] = sum.offset(8).shift_right(4);
            }
            let between = sums[0].pack(sums[1]).clamp(0, self.max as i16);
            let [first, second] = between.interleave(c);
            first.store::<_, 8>(&mut line[START + 2 * x - 1..]);
            second.store::<_, 8>(&mut line[START + 2 * x + 7..]);
        }
    }
}

/// From any place in the first half on, this selects all but the first few numbers.
const MASK: [i16; 64] = {
    let mut mask = [0; 64];
    let mut i = 32;
    while i < 64 {
        mask[i] = -1;
        i += 1;
    }
    mask
};

/// Loads the samples of an edge from a position on, and those that are up to 2 places before and
/// behind them. Before the first one is the corner, and behind the last one are copies of it.
#[inline(always)]
fn around<S: Simd, const N: usize, const COUNT: usize>(
    simd: S,
    edge: &Edge,
    x: usize,
    corner: u16,
    length: usize,
) -> [S::Shorts; COUNT] {
    let last = simd.shorts(edge[START + length - 1] as i16);
    let corner = simd.shorts(corner as i16);
    let mut result = [last; COUNT];
    for i in 0..COUNT {
        let mut samples = simd.load_shorts::<_, N>(&edge[START + x + i - 2..]);
        if i < 2 && x == 0 {
            samples = corner.replace(simd.load_shorts::<_, N>(&MASK[30 + i..]), samples);
        }
        if i > 2 && x + N + 2 > length {
            let inside = (length + 2 - i - x).min(N);
            samples = samples.replace(simd.load_shorts::<_, N>(&MASK[32 - inside..]), last);
        }
        result[i] = samples;
    }
    result
}

/// Mixes neighbors on a line, beginning at a position between two of them. This gives `N` samples.
/// The position is in units of 1/64 sample of the block. Lines with twice as many samples only
/// work with vectors of 128 bits.
#[inline(always)]
fn follow<S: Simd, const N: usize>(simd: S, side: &Side, position: i32) -> S::Shorts {
    let start = (START as i32 + (position >> (6 - side.scale))) as usize;
    let weight = ((position << side.scale >> 1) & 31) as i16;
    if side.scale == 0 {
        let first = simd.load_shorts::<_, N>(&side.line[start..]);
        let second = simd.load_shorts::<_, N>(&side.line[start + 1..]);
        first + (second - first).multiply_high(simd.shorts(weight << 10))
    } else {
        let weights = simd.short_pairs(32 - weight, weight);
        let mut parts = [simd.ints(0); 2];
        for i in 0..2 {
            let pairs = simd.load_shorts::<_, 8>(&side.line[start + 8 * i..]);
            parts[i] = pairs.multiply_pairs(weights).offset(16).shift_right(5);
        }
        parts[0].pack(parts[1])
    }
}

/// Predicts from the samples above. The angle is below 90.
#[inline(always)]
fn from_above<S: Simd, T: Sample, const W: usize, const N: usize, const COUNT: usize>(
    simd: S,
    height: usize,
    angle: usize,
    side: &mut Side,
    output: &mut [T],
    stride: usize,
) {
    let mut output = RowsMut::<_, W>::new((output, stride), height);
    // Behind the end of the line, its last sample continues.
    let last = (W + height - 1) << side.scale;
    let end = START + last;
    let sample = side.line[end];
    side.line[end..end + 1 + (W << side.scale)].fill(sample);
    let step = i32::from(DIRECTION_STEPS[angle / 3]);
    for y in 0..height {
        let position = ((y + 1) as i32 * step).min((W + height - 1) as i32 * 64);
        for i in 0..COUNT {
            let samples = follow::<_, N>(simd, side, position + (i * N * 64) as i32);
            samples.store::<_, N>(&mut output.row(y)[i * N..]);
        }
    }
}

/// Predicts from the samples to the left. The angle is above 90. If it is below 180, the upper
/// right part of the result does not count.
#[inline(always)]
fn from_left<S: Simd, T: Sample, const W: usize, const N: usize, const COUNT: usize>(
    simd: S,
    height: usize,
    angle: usize,
    side: &Side,
    output: &mut [T],
    stride: usize,
) {
    let simd = simd.four();
    let mut output = RowsMut::<_, W>::new((output, stride), height);
    let step = match angle {
        ..180 => -i32::from(DIRECTION_STEPS[(angle - 90) / 3]),
        _ => i32::from(DIRECTION_STEPS[(270 - angle) / 3]),
    };
    // The first row that counts in a column
    let first_row = |x: usize| match angle {
        ..180 => (x + 1) * 64 / usize::from(DIRECTION_STEPS[(180 - angle) / 3]),
        _ => 0,
    };
    // Makes up to 8 columns with 8 samples, and turns them into rows.
    for x in (0..W).step_by(8) {
        for y in (first_row(x) / 8 * 8..height).step_by(8) {
            let mut rows = [simd.shorts(0); 8];
            for i in 0..W.min(8) {
                // Before the corner, the samples do not count.
                let position = (64 * y) as i32 + (x + i + 1) as i32 * step;
                rows[i] = follow::<_, 8>(simd, side, position.max(-16 * 64));
            }
            for _ in 0..3 {
                let old = rows;
                for i in 0..4 {
                    [rows[2 * i], rows[2 * i + 1]] = old[i].interleave(old[i + 4]);
                }
            }
            for i in 0..height.min(8) {
                let row = output.row(y + i);
                if W == 4 {
                    rows[i].store::<_, 4>(&mut row[..]);
                } else {
                    rows[i].store::<_, 8>(&mut row[x..]);
                }
            }
        }
    }
}

/// Predicts the upper right part of a block from the samples above. The angle is between 90 and
/// 180. The rest is already there.
#[inline(always)]
fn mix_above<S: Simd, T: Sample, const W: usize, const N: usize, const COUNT: usize>(
    simd: S,
    height: usize,
    angle: usize,
    side: &Side,
    output: &mut [T],
    stride: usize,
) {
    let mut output = RowsMut::<_, W>::new((output, stride), height);
    let step = usize::from(DIRECTION_STEPS[(180 - angle) / 3]);
    for y in 0..height {
        let offset = (y + 1) * step;
        let first = (offset - 1) / 64;
        let row = output.row(y);
        for x in (first / N * N..W).step_by(N) {
            let mut samples = follow::<_, N>(simd, side, (x * 64) as i32 - offset as i32);
            if x < first {
                let others = simd.load_shorts::<_, N>(&row[x..]);
                let mask = simd.load_shorts::<_, N>(&MASK[32 - (first - x)..]);
                samples = others.replace(mask, samples);
            }
            samples.store::<_, N>(&mut row[x..]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::tests::Random;
    use crate::predict::intra::tests::for_all_sizes;
    use crate::simd::with_all_vectors;

    /// Makes a line as in the specification. Position 0 has the index 16. `length` and `visible`
    /// are the numbers of samples in the block and in the part of it inside of the frame.
    fn simple_line(
        mut line: Vec<i32>,
        (length, visible): (usize, usize),
        strength: usize,
        is_double: bool,
        max: i32,
    ) -> Vec<i32> {
        let weights = [[0, 0, 16, 0, 0], [0, 4, 8, 4, 0], [0, 5, 6, 5, 0], [2, 4, 4, 4, 2]];
        let old = line.clone();
        for i in 16..16 + visible {
            let around = (0..5).map(|j| old[(i + j - 2).clamp(15, 15 + visible)]);
            let sum: i32 = around.zip(weights[strength]).map(|(a, b)| a * b).sum();
            line[i] = (sum + 8) >> 4;
        }
        if is_double {
            let at = |i: i32| line[(16 + i).clamp(15, 15 + length as i32) as usize];
            let doubled = (-16..2 * length as i32 - 1).map(|i| {
                let i = i.max(-2);
                match i % 2 {
                    0 => at(i / 2),
                    _ => {
                        let i = (i + 1) / 2;
                        let sum = 9 * (at(i - 1) + at(i)) - at(i - 2) - at(i + 1);
                        ((sum + 8) >> 4).clamp(0, max)
                    }
                }
            });
            return doubled.collect();
        }
        line
    }

    /// Predicts a block as in the specification.
    fn simple(predictor: &IntraPredictor, angle: usize, filter: Option<EdgeFilter>) -> Vec<u16> {
        let (width, height) = (predictor.width(), predictor.height());
        let size = width + height;
        let mut corner = i32::from(predictor.corner);
        let edges = [&predictor.above, &predictor.left].map(|edge| {
            edge[START..START + size].iter().map(|&sample| i32::from(sample)).collect::<Vec<_>>()
        });
        if filter.is_some() && angle > 90 && angle < 180 && size >= 24 {
            corner = (5 * edges[0][0] + 6 * corner + 5 * edges[1][0] + 8) >> 4;
        }
        let mut lines = Vec::new();
        for (i, edge) in edges.iter().enumerate() {
            let line = [&[corner; 16], &edge[..]].concat();
            let Some(filter) = filter else {
                lines.push((line, 0));
                continue;
            };
            let (is_known, own, visible, other) = match i {
                0 => (predictor.have_above, width, filter.visible_width, height),
                _ => (predictor.have_left, height, filter.visible_height, width),
            };
            let more = if [angle < 90, angle > 180][i] { other } else { 0 };
            let from_edge = angle.abs_diff([90, 180][i]);
            let is_double = size <= if filter.is_smooth { 8 } else { 16 } && from_edge < 40;
            let strength = match is_known {
                true => edge_strength(size, filter.is_smooth, from_edge),
                false => 0,
            };
            let max = (1 << predictor.bit_depth) - 1;
            let lengths = (own + more, visible + more);
            let line = simple_line(line, lengths, strength, is_double, max);
            lines.push((line, u32::from(is_double)));
        }
        let sample = |line: usize, position: i32| {
            let (line, scale) = &lines[line];
            let (base, weight) = (position >> (6 - scale), position << scale >> 1 & 31);
            let [a, b] = [base, base + 1].map(|i| line[((16 + i) as usize).min(line.len() - 1)]);
            ((a * (32 - weight) + b * weight + 16) >> 5) as u16
        };
        let step = |angle: usize| i32::from(DIRECTION_STEPS[angle / 3]);
        let places = (0..height as i32).flat_map(|y| (0..width as i32).map(move |x| (y, x)));
        let samples = places.map(|(y, x)| match angle {
            ..90 => sample(0, 64 * x + (y + 1) * step(angle)),
            90 => edges[0][x as usize] as u16,
            180 => edges[1][y as usize] as u16,
            181.. => sample(1, 64 * y + (x + 1) * step(270 - angle)),
            _ => match 64 * x - (y + 1) * step(180 - angle) {
                position @ -64.. => sample(0, position),
                _ => sample(1, 64 * y - (x + 1) * step(angle - 90)),
            },
        });
        samples.collect()
    }

    #[test]
    fn all_angles() {
        for_all_sizes(|predictor, random| {
            let angles = [45, 67, 90, 113, 135, 157, 180, 203]
                .into_iter()
                .flat_map(|angle| (angle - 9..=angle + 9).step_by(3));
            for angle in angles {
                let visible = |size: usize, random: &mut Random| match random.below(2) {
                    0 => size,
                    _ => 4 * (1 + random.below(size / 4)),
                };
                let filter = (random.below(3) > 0).then(|| EdgeFilter {
                    is_smooth: random.below(2) > 0,
                    visible_width: visible(predictor.width(), random),
                    visible_height: visible(predictor.height(), random),
                });
                let expected = simple(predictor, angle, filter);
                with_all_vectors!(check_with(predictor, angle, filter, &expected));
            }
        });
    }

    fn check_with<S: Simd>(
        simd: S,
        predictor: &IntraPredictor,
        angle: usize,
        filter: Option<EdgeFilter>,
        expected: &[u16],
    ) {
        let mut output = vec![0; expected.len()];
        predict_any(simd, predictor, angle, filter, &mut output, predictor.width());
        assert_eq!(output, expected, "angle {angle}");
    }
}
