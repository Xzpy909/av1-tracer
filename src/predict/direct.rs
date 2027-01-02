//! Prediction of blocks with 8 bits straight from the samples around them, without copies of them.
//!
//! This is only for blocks that have other samples above and to the left, and that are not close to
//! the end of the frame. Nearly all blocks are like that, and [`IntraPredictor`] is there for the rest.
//!
//! [`IntraPredictor`]: super::intra::IntraPredictor

use super::directional::{edge_strength, DIRECTION_STEPS};
use super::intra::{average, smooth_weights, IntraMode};
use crate::block::{mode, TxSize};
use crate::simd::{dispatch, first, Aligned, Bytes, Rows, RowsAndSide, RowsMut, Shorts, Simd};

/// What to predict, and how.
#[derive(Clone, Copy)]
struct Choice {
    width: u8,
    height: u8,
    /// 90 is straight down, and 180 is to the right.
    angle: u8,
    edges: Edges,
    /// How many samples there are behind the ones next to the block, in the direction of the angle.
    more: u8,
}

/// What directional modes do with the samples around a block first.
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum Edges {
    /// They take them as they are.
    Plain,
    Filtered,
    /// The same if a block above or to the left uses a smooth mode.
    FilteredMore,
}

/// Samples on one side of a block. The one next to the first sample of the block has position 0, and
/// those before it are the corner.
#[derive(Clone)]
struct Line(Aligned<[u8; 256 + 16]>);

/// The index of position 0.
const START: isize = 32;

/// Room for lines: the samples in the picture, and smooth ones or twice as many.
#[derive(Clone)]
pub(crate) struct Lines {
    above: [Line; 2],
    left: [Line; 2],
}

impl Default for Lines {
    fn default() -> Self {
        let line = Line(Aligned([0; 256 + 16]));
        let lines = [line.clone(), line];
        Lines { above: lines.clone(), left: lines }
    }
}

impl Line {
    /// The samples from a position on.
    #[inline(always)]
    fn at(&self, position: isize) -> &[u8; 16] {
        first(&self.0[(START + position) as usize % 256..])
    }

    #[inline(always)]
    fn at_mut(&mut self, position: isize) -> &mut [u8; 16] {
        let samples = &mut self.0[(START + position) as usize % 256..];
        samples.first_chunk_mut().expect("there are always so many")
    }

    /// Sets the samples before the first one.
    #[inline(always)]
    fn set_corner<S: Simd>(&mut self, simd: S, corner: u8) {
        simd.bytes(corner).store_start(&mut self.at_mut(-16)[..]);
    }

    /// Repeats the sample before a position, up to at least 48 positions behind `end`.
    #[inline(always)]
    fn go_on<S: Simd>(&mut self, simd: S, position: usize, end: usize) {
        let mut position = position as isize;
        let last = simd.bytes(self.at(position - 1)[0]);
        while position < end as isize + 48 {
            last.store_start(&mut self.at_mut(position)[..]);
            position += 16;
        }
    }
}

/// The groups of modes that have functions of their own.
const AVERAGE: u8 = 0;
const ABOVE: u8 = 1;
const LEFT: u8 = 2;
const SMOOTH: u8 = 3;
const SMOOTH_V: u8 = 4;
const SMOOTH_H: u8 = 5;
const PAETH: u8 = 6;
const FROM_ABOVE: u8 = 7;
const BETWEEN: u8 = 8;
const FROM_LEFT: u8 = 9;

/// For each mode and change of its angle, from -3 on: the group and the angle.
static GROUPS: [[(u8, u8); 8]; 16] = {
    const ANGLES: [u8; 8] = [90, 180, 45, 135, 113, 157, 203, 67];
    let mut groups = [[(AVERAGE, 0); 8]; 16];
    let mut i = 0;
    while i < 14 * 7 {
        let (mode, change) = (i / 7, i % 7);
        groups[mode][change] = match mode as u8 {
            mode::SMOOTH => (SMOOTH, 0),
            mode::SMOOTH_V => (SMOOTH_V, 0),
            mode::SMOOTH_H => (SMOOTH_H, 0),
            mode::PAETH => (PAETH, 0),
            mode::DC | mode::CFL => (AVERAGE, 0),
            _ => {
                let angle = ANGLES[mode - mode::V as usize] + 3 * change as u8 - 9;
                let group = match angle {
                    ..90 => FROM_ABOVE,
                    90 => ABOVE,
                    91..180 => BETWEEN,
                    180 => LEFT,
                    _ => FROM_LEFT,
                };
                (group, angle)
            }
        };
        i += 1;
    }
    groups
};

/// Predicts a block. The samples begin with the one above and to the left of it. All functions have the
/// same arguments, so that calling the next one is only a jump.
type Predict = fn(&mut Lines, &mut [u8], usize, Choice);

/// The functions for each group and size.
static FUNCTIONS: [[Predict; 19]; 10] = {
    // `$n` is how many columns go side by side.
    macro_rules! functions {
        ($($size:ident: $w:literal $n:literal),*) => {{
            let none: Predict = |_, _, _, _| {};
            let mut functions = [[none; 19]; 10];
            $(let groups: [Predict; 10] = [
                |_, samples, stride, choice| fill::<$w>(samples, stride, choice.height),
                |_, samples, stride, choice| copy_down::<$w>(samples, stride, choice.height),
                |_, samples, stride, choice| copy_right::<$w>(samples, stride, choice.height),
                |lines, samples, stride, choice| {
                    predict_smooth(Columns::<$n>, lines, samples, stride, choice)
                },
                |lines, samples, stride, choice| {
                    predict_smooth_down(Columns::<$n>, lines, samples, stride, choice)
                },
                |lines, samples, stride, choice| {
                    predict_smooth_right(Columns::<$n>, lines, samples, stride, choice)
                },
                |lines, samples, stride, choice| {
                    predict_paeth(Columns::<$n>, lines, samples, stride, choice)
                },
                |lines, samples, stride, choice| {
                    predict_from_above(Columns::<$n>, lines, samples, stride, choice)
                },
                |lines, samples, stride, choice| {
                    predict_between(Columns::<$n>, lines, samples, stride, choice)
                },
                |lines, samples, stride, choice| {
                    predict_from_left(Columns::<$n>, lines, samples, stride, choice)
                },
            ];
            let mut group = 0;
            while group < 10 {
                functions[group][TxSize::$size as usize] = groups[group];
                group += 1;
            })*
            functions[FROM_ABOVE as usize][TxSize::T4x4 as usize] =
                |lines, samples, stride, choice| {
 predict_4x4(Zone::<0>, lines, samples, stride, choice) };
            functions[BETWEEN as usize][TxSize::T4x4 as usize] =
                |lines, samples, stride, choice| {
 predict_4x4(Zone::<1>, lines, samples, stride, choice) };
            functions[FROM_LEFT as usize][TxSize::T4x4 as usize] =
                |lines, samples, stride, choice| {
 predict_4x4(Zone::<2>, lines, samples, stride, choice) };
            functions
        }};
    }
    functions!(
        T4x4: 4 4, T8x8: 8 8, T16x16: 16 16, T32x32: 32 16, T64x64: 64 16, T4x8: 4 4, T8x4: 8 8,
        T8x16: 8 8, T16x8: 16 16, T16x32: 16 16, T32x16: 32 16, T32x64: 32 16, T64x32: 64 16,
        T4x16: 4 4, T16x4: 16 16, T8x32: 8 8, T32x8: 32 16, T16x64: 16 16, T64x16: 64 16
    )
};

/// The width and height of each size.
static SIZES: [[u8; 2]; 19] = {
    let mut sizes = [[0; 2]; 19];
    let mut i = 0;
    while i < 5 * 5 {
        let (width, height) = (2 + i / 5, 2 + i % 5usize);
        if width.abs_diff(height) <= 2 {
            sizes[TxSize::from_log2(width, height) as usize] = [1 << width, 1 << height];
        }
        i += 1;
    }
    sizes
};

/// How the transforms of a block are predicted in one plane.
pub(crate) struct Way {
    /// For each size of a transform
    functions: &'static [Predict; 19],
    /// Which samples matter that are not next to a transform
    pub needs: Needs,
    angle: u8,
    edges: Edges,
}

/// Samples that are not next to a transform, but go on from there.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Needs {
    Nothing,
    /// Those above and to the right of it.
    Above,
    /// Those below and to the left of it.
    Left,
}

impl Way {
    /// There is none for some modes. Large blocks between two sides are left to the other functions,
    /// and so are blocks where samples are predicted from others in the same block.
    #[inline(always)]
    pub fn new(mode: IntraMode, size: TxSize, edges: Edges) -> Option<Way> {
        let (group, angle) =
            GROUPS[usize::from(mode.mode) % 16][(mode.angle_delta + 3) as usize % 8];
        let is_large = size.width() > 16 || size.height() > 16;
        if mode.filter.is_some() || (group == BETWEEN && is_large) {
            return None;
        }
        let needs = match group {
            FROM_ABOVE => Needs::Above,
            FROM_LEFT => Needs::Left,
            _ => Needs::Nothing,
        };
        Some(Way { functions: &FUNCTIONS[usize::from(group)], needs, angle, edges })
    }

    /// Predicts the samples of a transform. The given ones begin with the one above and to the left of
    /// it. `more` is how many there are behind the ones next to it, on the side that needs more.
    #[inline(always)]
    pub fn predict(
        &self,
        lines: &mut Lines,
        samples: &mut [u8],
        stride: usize,
        size: TxSize,
        more: usize,
    ) {
        let [width, height] = SIZES[size as usize];
        let choice =
            Choice { width, height, angle: self.angle, edges: self.edges, more: more as u8 };
        self.functions[size as usize](lines, samples, stride, choice);
    }
}

/// How many columns go side by side.
struct Columns<const N: usize>;

/// Where the samples of a directional mode come from: above (0), both sides (1) or the left (2).
struct Zone<const Z: usize>;

dispatch! {
    fn predict_smooth[const N: usize](
        columns: Columns<N>, lines: &mut Lines, samples: &mut [u8], stride: usize, choice: Choice,
    ) = smooth_both;

    fn predict_smooth_down[const N: usize](
        columns: Columns<N>, lines: &mut Lines, samples: &mut [u8], stride: usize, choice: Choice,
    ) = smooth_down;

    fn predict_smooth_right[const N: usize](
        columns: Columns<N>, lines: &mut Lines, samples: &mut [u8], stride: usize, choice: Choice,
    ) = smooth_right;

    fn predict_paeth[const N: usize](
        columns: Columns<N>, lines: &mut Lines, samples: &mut [u8], stride: usize, choice: Choice,
    ) = paeth;

    fn predict_from_above[const N: usize](
        columns: Columns<N>, lines: &mut Lines, samples: &mut [u8], stride: usize, choice: Choice,
    ) = from_above;

    /// Predicts a block with up to 16x16 samples from both sides.
    fn predict_between[const N: usize](
        columns: Columns<N>, lines: &mut Lines, samples: &mut [u8], stride: usize, choice: Choice,
    ) = between;

    fn predict_from_left[const N: usize](
        columns: Columns<N>, lines: &mut Lines, samples: &mut [u8], stride: usize, choice: Choice,
    ) = from_left;

    /// Predicts 4x4 samples along a direction. All of them fit in one vector.
    fn predict_4x4[const Z: usize](
        zone: Zone<Z>, lines: &mut Lines, samples: &mut [u8], stride: usize, choice: Choice,
    ) = small;
}

/// Fills a block with the average of the samples around it.
fn fill<const W: usize>(samples: &mut [u8], stride: usize, height: u8) {
    let height = usize::from(height);
    let above: &[u8; W] = first(&samples[1..]);
    let mut sum = above.iter().map(|&sample| u32::from(sample)).sum();
    let left = Rows::<_, 1>::new((&samples[stride..], stride), height);
    for y in 0..height {
        sum += u32::from(left.row(y)[0]);
    }
    let value = average(sum, W + height, W.min(height), 8) as u8;
    let mut output = RowsMut::<_, W>::new((&mut samples[stride + 1..], stride), height);
    for y in 0..height {
        *output.row(y) = [value; W];
    }
}

fn copy_down<const W: usize>(samples: &mut [u8], stride: usize, height: u8) {
    let height = usize::from(height);
    let above = *first::<_, W>(&samples[1..]);
    let mut output = RowsMut::<_, W>::new((&mut samples[stride + 1..], stride), height);
    for y in 0..height {
        *output.row(y) = above;
    }
}

fn copy_right<const W: usize>(samples: &mut [u8], stride: usize, height: u8) {
    let height = usize::from(height);
    let mut rows = RowsAndSide::<_, W>::new((&mut samples[stride..], stride), height, 0);
    for y in 0..height {
        *rows.row(y) = [rows.side(y); W];
    }
}

#[inline(always)]
fn smooth_both<S: Simd, const N: usize>(
    simd: S,
    _: Columns<N>,
    _: &mut Lines,
    samples: &mut [u8],
    stride: usize,
    choice: Choice,
) {
    match N {
        16 => smooth::<_, N, true, true>(simd.eight(), samples, stride, choice),
        _ => smooth::<_, N, true, true>(simd.four(), samples, stride, choice),
    }
}

#[inline(always)]
fn smooth_down<S: Simd, const N: usize>(
    simd: S,
    _: Columns<N>,
    _: &mut Lines,
    samples: &mut [u8],
    stride: usize,
    choice: Choice,
) {
    match N {
        16 => smooth::<_, N, true, false>(simd.eight(), samples, stride, choice),
        _ => smooth::<_, N, true, false>(simd.four(), samples, stride, choice),
    }
}

#[inline(always)]
fn smooth_right<S: Simd, const N: usize>(
    simd: S,
    _: Columns<N>,
    _: &mut Lines,
    samples: &mut [u8],
    stride: usize,
    choice: Choice,
) {
    match N {
        16 => smooth::<_, N, false, true>(simd.eight(), samples, stride, choice),
        _ => smooth::<_, N, false, true>(simd.four(), samples, stride, choice),
    }
}

/// With `DOWN`, this mixes the samples above with the last one to the left. With `RIGHT`, it mixes
/// those to the left with the last one above. With both, the result is the average.
#[inline(always)]
fn smooth<S: Simd, const N: usize, const DOWN: bool, const RIGHT: bool>(
    simd: S,
    samples: &mut [u8],
    stride: usize,
    choice: Choice,
) {
    let (width, height) = (usize::from(choice.width), usize::from(choice.height));
    let (last_above, last_left) = (i16::from(samples[width]), i16::from(samples[height * stride]));
    let (column_weights, row_weights) = (smooth_weights(width), smooth_weights(height));
    // Only one of them has to be rounded up, because the average is.
    let half = if DOWN && RIGHT { 127 } else { 128 };
    let mut x = 0;
    while x < width {
        // All sums are from 0 to 65535. It does not matter that some of their parts are not.
        let above = simd.load_shorts::<_, N>(&samples[1 + x..]) - simd.shorts(last_left);
        let rest_above = simd.shorts(last_left.wrapping_mul(256).wrapping_add(half));
        let weights = simd.load_shorts::<_, N>(&column_weights[x..]);
        let rest_left = (simd.shorts(256) - weights).multiply(simd.shorts(last_above));
        let rest_left = rest_left + simd.shorts(128);
        let mut rows = RowsAndSide::<_, N>::new((&mut samples[stride..], stride), height, x);
        for y in 0..height {
            let down = above.multiply(simd.shorts(row_weights[y])) + rest_above;
            let right = weights.multiply(simd.shorts(rows.side(y).into())) + rest_left;
            let sum = match (DOWN, RIGHT) {
                (true, true) => down.average(right),
                (true, false) => down,
                _ => right,
            };
            sum.shift_right_unsigned(8).store::<_, N>(rows.row(y));
        }
        x += N;
    }
}

#[inline(always)]
fn paeth<S: Simd, const N: usize>(
    simd: S,
    _: Columns<N>,
    _: &mut Lines,
    samples: &mut [u8],
    stride: usize,
    choice: Choice,
) {
    match N {
        16 => closest::<_, N>(simd.eight(), samples, stride, choice),
        _ => closest::<_, N>(simd.four(), samples, stride, choice),
    }
}

/// Takes the sample above, to the left or in the corner, whichever is closest to left + above - corner.
#[inline(always)]
fn closest<S: Simd, const N: usize>(simd: S, samples: &mut [u8], stride: usize, choice: Choice) {
    let (width, height) = (usize::from(choice.width), usize::from(choice.height));
    let corner = simd.shorts(samples[0].into());
    let mut x = 0;
    while x < width {
        let above = simd.load_shorts::<_, N>(&samples[1 + x..]);
        let change = above - corner;
        let to_left = change.abs();
        let mut rows = RowsAndSide::<_, N>::new((&mut samples[stride..], stride), height, x);
        for y in 0..height {
            let left = simd.shorts(rows.side(y).into());
            let other_change = left - corner;
            let (to_above, to_corner) = (other_change.abs(), (change + other_change).abs());
            let others = above.replace(to_above.is_above(to_corner), corner);
            let closest = left.replace(to_left.is_above(to_above.min(to_corner)), others);
            closest.store::<_, N>(rows.row(y));
        }
        x += N;
    }
}

/// What to do with a side of a block: how much to smooth it, from 0 to 3, or whether to use twice as many
/// samples. `size` is the sum of the width and height, and the angle is the one to the side.
#[inline(always)]
const fn preparation(edges: Edges, size: usize, angle: usize) -> (usize, bool) {
    let is_smooth = matches!(edges, Edges::FilteredMore);
    if matches!(edges, Edges::Plain) {
        return (0, false);
    }
    let is_double = angle < 40 && size <= if is_smooth { 8 } else { 16 };
    (edge_strength(size, is_smooth, angle), is_double)
}

/// Applies this to the first line, which goes on with its last sample behind `count` others. Returns the
/// line with the result, and the base 2 logarithm of how many samples there are for each old one.
#[inline(always)]
fn prepare<S: Simd>(
    simd: S,
    [line, result]: &mut [Line; 2],
    count: usize,
    (strength, is_double): (usize, bool),
) -> (&Line, usize) {
    if is_double {
        result.set_corner(simd, line.at(-1)[0]);
        double(simd, line, result);
        result.go_on(simd, 2 * count - 1, 2 * count);
        return (result, 1);
    }
    if strength > 0 {
        result.set_corner(simd, line.at(-1)[0]);
        smooth_line(simd, line, count, strength, result);
        result.go_on(simd, count, count);
        return (result, 0);
    }
    (line, 0)
}

/// Smooths a line.
#[inline(always)]
fn smooth_line<S: Simd>(simd: S, line: &Line, count: usize, strength: usize, result: &mut Line) {
    // The weights for the samples with a distance of 2, 1 and 0
    const WEIGHTS: [[u8; 3]; 4] = [[0, 0, 16], [0, 4, 8], [0, 5, 6], [2, 4, 4]];
    let weights = WEIGHTS[strength % 4];
    let weights = [simd.bytes(weights[0]), simd.bytes(weights[1]), simd.bytes(weights[2])];
    let (zero, round) = (simd.bytes(0), simd.shorts(1 << 11));
    let mut i = 0;
    while i < count {
        let mut around = [zero; 5];
        for k in 0..5 {
            around[k] = simd.load_bytes(line.at((i + k) as isize - 2));
        }
        let [a, b, c, d, e] = around;
        let pairs = [a.interleave(e), b.interleave(d), c.interleave(zero)];
        let mut halves = [simd.shorts(0); 2];
        for k in 0..2 {
            let sum = pairs[0][k].multiply_pairs(weights[0])
                + pairs[1][k].multiply_pairs(weights[1])
                + pairs[2][k].multiply_pairs(weights[2]);
            halves[k] = sum.multiply_high(round);
        }
        S::Bytes::narrow(halves).store_start(&mut result.at_mut(i as isize)[..]);
        i += 16;
    }
}

/// Puts a new sample before each one of a line, which has up to 16 samples.
#[inline(always)]
fn double<S: Simd>(simd: S, line: &Line, result: &mut Line) {
    let mut around = [simd.bytes(0); 4];
    for k in 0..4 {
        around[k] = simd.load_bytes(line.at(k as isize - 2));
    }
    let [a, b, c, d] = around;
    let (inner, outer) = (b.interleave(c), a.interleave(d));
    let (nine, minus_one, round) = (simd.bytes(9), simd.bytes(255), simd.shorts(1 << 11));
    let mut halves = [simd.shorts(0); 2];
    for k in 0..2 {
        let sum = inner[k].multiply_pairs(nine) + outer[k].multiply_pairs(minus_one);
        halves[k] = sum.multiply_high(round);
    }
    let [first, second] = S::Bytes::narrow_and_clamp(halves).interleave(c);
    first.store_start(&mut result.at_mut(-1)[..]);
    second.store_start(&mut result.at_mut(15)[..]);
}

/// The places of 8 pairs of neighbors: those that start at each sample, or at every second one.
static PAIRS: [Aligned<[u8; 16]>; 2] = [
    Aligned([0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8]),
    Aligned([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]),
];

/// Mixes 8 pairs of neighbors. The factors have a sum of 32.
#[inline(always)]
fn mix<S: Simd>(simd: S, samples: &[u8; 16], places: S::Bytes, factors: S::Bytes) -> S::Shorts {
    simd.load_bytes(samples).look_up(places).multiply_pairs(factors)
}

/// The factors for a weight of the second number of each pair, which is below 32.
#[inline(always)]
fn factors<S: Simd>(simd: S, weight: usize) -> S::Bytes {
    S::Bytes::from_shorts(simd.shorts((32 + 255 * weight) as i16))
}

/// Divides sums by 32, and stores `N` of them.
#[inline(always)]
fn store<S: Simd, const N: usize>(simd: S, sums: [S::Shorts; 2], output: &mut [u8; N]) {
    let round = simd.shorts(1 << 10);
    let first = sums[0].multiply_high(round);
    if N == 16 {
        S::Bytes::narrow([first, sums[1].multiply_high(round)]).store_start(&mut output[..]);
    } else {
        first.store::<_, N>(&mut output[..]);
    }
}

/// Follows a direction to the samples above a block. The angle is below 90.
#[inline(always)]
fn from_above<S: Simd, const N: usize>(
    simd: S,
    _: Columns<N>,
    lines: &mut Lines,
    samples: &mut [u8],
    stride: usize,
    choice: Choice,
) {
    if S::IS_PORTABLE {
        return;
    }
    let simd = simd.four();
    let (width, height) = (usize::from(choice.width), usize::from(choice.height));
    let angle = usize::from(choice.angle);
    let (known, count) = (width + usize::from(choice.more), width + height);
    let line = &mut lines.above[0];
    line.set_corner(simd, samples[0]);
    let mut x = 0;
    while x < known {
        simd.load_bytes(&samples[1 + x..]).store_start(&mut line.at_mut(x as isize)[..]);
        x += 16;
    }
    line.go_on(simd, known, count);
    let preparation = preparation(choice.edges, count, 90 - angle);
    let (line, scale) = prepare(simd, &mut lines.above, count, preparation);

    let step = usize::from(DIRECTION_STEPS[angle / 3 % 30]) << scale;
    let places = simd.load_bytes(&PAIRS[scale % 2][..]);
    let mut x = 0;
    while x < width {
        let output = (&mut samples[stride + 1 + x..], stride);
        let mut output = RowsMut::<_, N>::new(output, height);
        let mut position = step;
        for y in 0..height {
            let start = ((x << scale) + position / 64) as isize;
            let factors = factors(simd, position / 2 % 32);
            let mut sums = [mix(simd, line.at(start), places, factors); 2];
            if N == 16 {
                sums[1] = mix(simd, line.at(start + 8), places, factors);
            }
            store(simd, sums, output.row(y));
            position += step;
        }
        x += N;
    }
}

/// Where up to 16 columns find the samples of a row on the left: the position of the first pair for each
/// group of 8 columns, the places of their pairs behind it, and the factors.
struct Places<B> {
    starts: [isize; 2],
    places: [B; 2],
    factors: [B; 2],
}

impl<B: Bytes> Places<B> {
    /// `step` is how far to move for each column, in units of 1/64 sample of the line. No position is
    /// below `lowest`.
    #[inline(always)]
    fn new<S: Simd<Bytes = B, Shorts = B::Shorts>, const N: usize>(
        simd: S,
        x: usize,
        step: isize,
        lowest: isize,
    ) -> Self {
        let mut result =
            Places { starts: [0; 2], places: [simd.bytes(0); 2], factors: [simd.bytes(0); 2] };
        let columns = simd.load_shorts::<_, 8>(&[0i16, 1, 2, 3, 4, 5, 6, 7]);
        for i in 0..N.div_ceil(8) {
            let first = (x + 8 * i + 1) as isize * step;
            let positions = simd.shorts(first as i16) + columns.multiply(simd.shorts(step as i16));
            let start = (first.min(first + 7 * step) >> 6).max(lowest);
            let places = positions.shift_right(6).max(simd.shorts(lowest as i16));
            let places = places - simd.shorts(start as i16);
            let weights = positions.shift_right(1).and(simd.shorts(31));
            // The second place of a pair is the one behind the first, and it is in the upper bits.
            let places = places.multiply(simd.shorts(0x101)) + simd.shorts(0x100);
            let factors = weights.multiply(simd.shorts(255)) + simd.shorts(32);
            result.starts[i] = start;
            result.places[i] = B::from_shorts(places);
            result.factors[i] = B::from_shorts(factors);
        }
        result
    }

    /// Mixes the pairs of a row for one group.
    #[inline(always)]
    fn mix<S: Simd<Bytes = B, Shorts = B::Shorts>>(
        &self,
        simd: S,
        line: &Line,
        row: usize,
        i: usize,
    ) -> B::Shorts {
        let samples = line.at(row as isize + self.starts[i]);
        mix(simd, samples, self.places[i], self.factors[i])
    }
}

/// Copies the samples to the left of a block. They are behind the first one in the array.
#[inline(always)]
fn copy_left(samples: &[u8], stride: usize, count: usize, line: &mut Line) {
    let side = Rows::<_, 1>::new((&samples[stride..], stride), count);
    let output = &mut line.0[START as usize..][..count];
    for y in 0..count {
        output[y] = side.row(y)[0];
    }
}

/// Follows a direction to the samples on the left of a block. The angle is above 180.
#[inline(always)]
fn from_left<S: Simd, const N: usize>(
    simd: S,
    _: Columns<N>,
    lines: &mut Lines,
    samples: &mut [u8],
    stride: usize,
    choice: Choice,
) {
    if S::IS_PORTABLE {
        return;
    }
    let simd = simd.four();
    let (width, height) = (usize::from(choice.width), usize::from(choice.height));
    let angle = usize::from(choice.angle);
    let (known, count) = (height + usize::from(choice.more), height + width);
    let line = &mut lines.left[0];
    line.set_corner(simd, samples[0]);
    copy_left(samples, stride, known, line);
    line.go_on(simd, known, count);
    let preparation = preparation(choice.edges, count, angle - 180);
    let (line, scale) = prepare(simd, &mut lines.left, count, preparation);

    let step = usize::from(DIRECTION_STEPS[(270 - angle) / 3 % 30]) << scale;
    let mut x = 0;
    while x < width {
        let places = Places::new::<_, N>(simd, x, step as isize, 0);
        let output = (&mut samples[stride + 1 + x..], stride);
        let mut output = RowsMut::<_, N>::new(output, height);
        for y in 0..height {
            let mut sums = [places.mix(simd, line, y << scale, 0); 2];
            if N == 16 {
                sums[1] = places.mix(simd, line, y << scale, 1);
            }
            store(simd, sums, output.row(y));
        }
        x += N;
    }
}

/// Follows a direction to the samples above or to the left of a block. The angle is between 90 and 180.
#[inline(always)]
fn between<S: Simd, const N: usize>(
    simd: S,
    _: Columns<N>,
    lines: &mut Lines,
    samples: &mut [u8],
    stride: usize,
    choice: Choice,
) {
    if S::IS_PORTABLE {
        return;
    }
    let simd = simd.four();
    let (width, height) = (N, usize::from(choice.height));
    let (angle, size) = (usize::from(choice.angle), width + height);
    let mut corner = samples[0];
    if choice.edges != Edges::Plain && size >= 24 {
        let others = u32::from(samples[1]) + u32::from(samples[stride]);
        corner = ((others * 5 + u32::from(corner) * 6 + 8) >> 4) as u8;
    }
    let Lines { above, left } = lines;
    above[0].set_corner(simd, corner);
    simd.load_bytes(&samples[1..]).store_start(&mut above[0].at_mut(0)[..]);
    above[0].go_on(simd, width, width);
    let (above, scale) = prepare(simd, above, width, preparation(choice.edges, size, angle - 90));
    left[0].set_corner(simd, corner);
    copy_left(samples, stride, height, &mut left[0]);
    left[0].go_on(simd, height, height);
    let (left, left_scale) =
        prepare(simd, left, height, preparation(choice.edges, size, 180 - angle));

    let step = isize::from(DIRECTION_STEPS[(180 - angle) / 3 % 30] as i16);
    let left_step = isize::from(DIRECTION_STEPS[(angle - 90) / 3 % 30] as i16) << left_scale;
    // Samples on the left of a row are at most one row before the first one.
    let places = Places::new::<_, N>(simd, 0, -left_step, -17);
    let pairs = simd.load_bytes(&PAIRS[scale % 2][..]);
    // Columns take samples from the left if the distance to the one above is larger than this.
    let limits = [
        simd.load_shorts::<_, 8>(&[64i16, 128, 192, 256, 320, 384, 448, 512]),
        simd.load_shorts::<_, 8>(&[576i16, 640, 704, 768, 832, 896, 960, 1024]),
    ];
    let output = (&mut samples[stride + 1..], stride);
    let mut output = RowsMut::<_, N>::new(output, height);
    let mut distance = step;
    for y in 0..height {
        let position = -distance << scale;
        let start = (position >> 6).max(-17);
        let factors = factors(simd, (position >> 1 & 31) as usize);
        let is_left = simd.shorts(distance as i16);
        let mut sums = [simd.shorts(0); 2];
        for i in 0..N.div_ceil(8) {
            let from_above = mix(simd, above.at(start + 8 * i as isize), pairs, factors);
            let from_left = places.mix(simd, left, y << left_scale, i);
            sums[i] = from_above.replace(is_left.is_above(limits[i]), from_left);
        }
        store(simd, sums, output.row(y));
        distance += step;
    }
}

/// How to make 16 numbers from pairs of others: the places of both, and their factors.
#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct Mix {
    places: [[u8; 2]; 16],
    /// Numbers from -128 to 127
    factors: [[u8; 2]; 16],
}

const NO_MIX: Mix = Mix { places: [[0; 2]; 16], factors: [[0; 2]; 16] };

impl Mix {
    /// The sums of the products. Each vector has 8 of them.
    #[inline(always)]
    fn sums<S: Simd>(&self, simd: S, numbers: S::Bytes) -> [S::Shorts; 2] {
        let mut sums = [simd.shorts(0); 2];
        for i in 0..2 {
            let places = simd.load_bytes(&self.places.as_flattened()[16 * i..]);
            let factors = simd.load_bytes(&self.factors.as_flattened()[16 * i..]);
            sums[i] = numbers.look_up(places).multiply_pairs(factors);
        }
        sums
    }
}

/// What to do with the samples on a side of a block with 4x4 others.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Change {
    Nothing,
    Smooth,
    SmoothMore,
    Double,
}

impl Change {
    /// The angle is the one to the side.
    const fn new(edges: Edges, angle: usize) -> Self {
        match preparation(edges, 8, angle) {
            (_, true) => Change::Double,
            (0, _) => Change::Nothing,
            (1, _) => Change::Smooth,
            _ => Change::SmoothMore,
        }
    }

    /// How to make the sample at a position of the changed line. The sums of both pairs are 16 times as
    /// large. Position -1 is the corner, or -2 if there are twice as many samples.
    const fn apply(self, side: Side, position: isize) -> [([u8; 2], [u8; 2]); 2] {
        let position = if position > side.last && !matches!(self, Change::Double) {
            side.last
        } else {
            position
        };
        // The places and their factors
        let (places, factors) = match self {
            Change::Double if position % 2 != 0 => {
                let next = (position + 1) / 2;
                ([next - 1, next, next - 2, next + 1], [9, 9, 255, 255])
            }
            Change::Double => ([position / 2; 4], [16, 0, 0, 0]),
            Change::Smooth if position >= 0 => {
                ([position, position - 1, position + 1, 0], [8, 4, 4, 0])
            }
            Change::SmoothMore if position >= 0 => {
                ([position, position - 1, position + 1, 0], [6, 5, 5, 0])
            }
            _ => ([position; 4], [16, 0, 0, 0]),
        };
        let [a, b, c, d] = places;
        let [e, f, g, h] = factors;
        [([side.place(a), side.place(b)], [e, f]), ([side.place(c), side.place(d)], [g, h])]
    }
}

/// Where the samples on a side are in the vector with all around the block.
#[derive(Clone, Copy)]
struct Side {
    corner: u8,
    /// The place of position 0
    first: u8,
    last: isize,
}

impl Side {
    const fn place(self, position: isize) -> u8 {
        if position < 0 {
            self.corner
        } else if position > self.last {
            self.first + self.last as u8
        } else {
            self.first + position as u8
        }
    }
}

/// The samples above, if there are none from the left. The corner comes first.
const ABOVE_ONLY: Side = Side { corner: 0, first: 1, last: 7 };
/// The same for the left. The corner is behind them.
const LEFT_ONLY: Side = Side { corner: 8, first: 0, last: 7 };
/// Both sides: those to the left, the corner and those above.
const LEFT_OF_BOTH: Side = Side { corner: 8, first: 0, last: 3 };
const ABOVE_OF_BOTH: Side = Side { corner: 8, first: 9, last: 3 };

/// Where position 0 of both changed lines is in the vector with them, if there are both.
const fn starts(left: Change) -> (isize, isize) {
    (if matches!(left, Change::Double) { 10 } else { 8 }, 2)
}

/// How to change the samples around a block: first those with only samples above, by their change, then
/// the same for the left, and then those with both, by the change of those above and to the left.
static CHANGES: [[Mix; 2]; 4 + 4 + 16] = {
    const ALL: [Change; 4] = [Change::Nothing, Change::Smooth, Change::SmoothMore, Change::Double];
    let mut mixes = [[NO_MIX; 2]; 24];
    let mut i = 0;
    while i < 24 * 16 {
        let (index, place) = (i / 16, i % 16);
        let position = place as isize;
        let pairs = match index {
            0..4 => ALL[index].apply(ABOVE_ONLY, position),
            4..8 => ALL[index - 4].apply(LEFT_ONLY, position),
            _ => {
                let (above, left) = (ALL[index / 4 - 2], ALL[index % 4]);
                let (above_start, left_start) = starts(left);
                // The lines do not overlap, as at most one has twice as many samples.
                let before = if matches!(above, Change::Double) { 2 } else { 1 };
                if position >= above_start - before {
                    above.apply(ABOVE_OF_BOTH, position - above_start)
                } else {
                    left.apply(LEFT_OF_BOTH, position - left_start)
                }
            }
        };
        let mut k = 0;
        while k < 2 {
            (mixes[index][k].places[place], mixes[index][k].factors[place]) = pairs[k];
            k += 1;
        }
        i += 1;
    }
    mixes
};

/// The index of an angle in the next tables.
const fn angle_index(angle: u8) -> usize {
    // The lowest one is 36, and the highest one 212.
    (angle as usize / 3).wrapping_sub(12) % 64
}

/// Calls a macro for all directional modes that are not straight, with their angle.
macro_rules! for_all_angles {
    ($angle:ident => $steps:block) => {
        let mut i = 0;
        while i < 8 * 7 {
            let (group, $angle) = GROUPS[mode::V as usize + i / 7][i % 7];
            if group != ABOVE && group != LEFT {
                $steps
            }
            i += 1;
        }
    };
}

/// Which of the changes each angle needs, for each way to use the samples around a block.
static CHANGES_BY_ANGLE: [[u8; 64]; 3] = {
    const ALL: [Edges; 3] = [Edges::Plain, Edges::Filtered, Edges::FilteredMore];
    let mut changes = [[0; 64]; 3];
    let mut k = 0;
    while k < 3 {
        for_all_angles!(angle => {
            let degrees = angle as usize;
            let above = Change::new(ALL[k], degrees.abs_diff(90)) as u8;
            let left = Change::new(ALL[k], degrees.abs_diff(180)) as u8;
            changes[k][angle_index(angle)] = match angle {
                ..90 => above,
                90..180 => 8 + 4 * above + left,
                _ => 4 + left,
            };
        });
        k += 1;
    }
    changes
};

/// How each angle makes 4x4 samples from the changed lines. With the first list, these never have twice as
/// many samples as before. The results are 32 times as large.
static RESULTS: [[Mix; 64]; 2] = {
    let mut mixes = [[NO_MIX; 64]; 2];
    let mut k = 0;
    while k < 2 {
        let edges = if k == 0 { Edges::Plain } else { Edges::Filtered };
        for_all_angles!(angle => {
            let degrees = angle as usize;
            let above = Change::new(edges, degrees.abs_diff(90));
            let left = Change::new(edges, degrees.abs_diff(180));
            let above_scale = matches!(above, Change::Double) as u32;
            let left_scale = matches!(left, Change::Double) as u32;
            let mut place = 0;
            while place < 16 {
                let (y, x) = (place as isize / 4, place as isize % 4);
                // The position of the first sample before the changes, in units of 1/64
                let (start, position, scale) = match degrees {
                    ..90 => {
                        let step = DIRECTION_STEPS[degrees / 3] as isize;
                        (0, 64 * x + (y + 1) * step, above_scale)
                    }
                    90..180 => {
                        let step = DIRECTION_STEPS[(180 - degrees) / 3] as isize;
                        let left_step = DIRECTION_STEPS[(degrees - 90) / 3] as isize;
                        let (above_start, left_start) = starts(left);
                        let position = 64 * x - (y + 1) * step;
                        if position >= -64 {
                            (above_start, position, above_scale)
                        } else {
                            (left_start, 64 * y - (x + 1) * left_step, left_scale)
                        }
                    }
                    _ => {
                        let step = DIRECTION_STEPS[(270 - degrees) / 3] as isize;
                        (0, 64 * y + (x + 1) * step, left_scale)
                    }
                };
                let position = position << scale;
                let first = start + (position >> 6);
                assert!(first >= 0 && first < 15);
                let weight = (position >> 1 & 31) as u8;
                let mix = &mut mixes[k][angle_index(angle)];
                mix.places[place] = [first as u8, first as u8 + 1];
                mix.factors[place] = [32 - weight, weight];
                place += 1;
            }
        });
        k += 1;
    }
    mixes
};

/// Replaces samples that are not known with the last one before them: those above and to the right, and
/// those below and to the left.
static KNOWN: [Aligned<[u8; 16]>; 2] = [
    Aligned([0, 1, 2, 3, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4]),
    Aligned([0, 1, 2, 3, 3, 3, 3, 3, 8, 8, 8, 8, 8, 8, 8, 8]),
];
/// Leaves all samples where they are.
static ALL_KNOWN: Aligned<[u8; 16]> =
    Aligned([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]);

/// The first samples of four rows.
#[inline(always)]
fn four_on_left(samples: &[u8], stride: usize) -> u32 {
    let rows = Rows::<_, 1>::new((samples, stride), 4);
    u32::from_le_bytes([rows.row(0)[0], rows.row(1)[0], rows.row(2)[0], rows.row(3)[0]])
}

#[inline(always)]
fn small<S: Simd, const Z: usize>(
    simd: S,
    _: Zone<Z>,
    _: &mut Lines,
    samples: &mut [u8],
    stride: usize,
    choice: Choice,
) {
    if !S::IS_PORTABLE {
        small_block::<_, Z>(simd.four(), samples, stride, choice);
    }
}

#[inline(always)]
fn small_block<S: Simd, const Z: usize>(
    simd: S,
    samples: &mut [u8],
    stride: usize,
    choice: Choice,
) {
    let around = if Z == 0 {
        simd.load_bytes(samples)
    } else {
        let mut left = u64::from(four_on_left(&samples[stride..], stride));
        if Z == 2 && choice.more > 0 {
            left |= u64::from(four_on_left(&samples[5 * stride..], stride)) << 32;
        }
        simd.bytes_of([left, u64::from_le_bytes(*first(samples))])
    };
    let around = if Z == 1 {
        around
    } else {
        let places = if choice.more == 0 { &KNOWN[Z / 2] } else { &ALL_KNOWN };
        around.look_up(simd.load_bytes(&places[..]))
    };

    let index = angle_index(choice.angle);
    let change = CHANGES_BY_ANGLE[choice.edges as usize][index];
    let change = &CHANGES[usize::from(change) % 24];
    let (mut sums, others) = (change[0].sums(simd, around), change[1].sums(simd, around));
    for i in 0..2 {
        sums[i] = (sums[i] + others[i]).multiply_high(simd.shorts(1 << 11));
    }
    let lines = S::Bytes::narrow_and_clamp(sums);

    let mut sums = RESULTS[usize::from(choice.edges != Edges::Plain)][index].sums(simd, lines);
    for i in 0..2 {
        sums[i] = sums[i].multiply_high(simd.shorts(1 << 10));
    }
    let mut output = RowsMut::<_, 4>::new((&mut samples[stride + 1..], stride), 4);
    S::Bytes::narrow(sums).store_rows(&mut output, 0);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::tests::Random;
    use crate::grid::Grid;
    use crate::predict::intra::{EdgeFilter, IntraPredictor};
    use crate::simd::{has_vectors, with_each_level};

    /// All modes and angles give the same as [`IntraPredictor`].
    #[test]
    fn same_as_with_copies() {
        with_each_level(|| {
            if !has_vectors() {
                return;
            }
            let (mut random, mut lines) = (Random::new(1), Lines::default());
            let sizes = (2..7usize).flat_map(|width| (2..7).map(move |height| (width, height)));
            for (width_log2, height_log2) in
                sizes.filter(|(a, b): &(usize, usize)| a.abs_diff(*b) <= 2)
            {
                let size = TxSize::from_log2(width_log2, height_log2);
                let changes =
                    (0..14 * 7 * 3 * 2).map(|i| ((i / 42) as u8, i / 6 % 7, i / 2 % 3, i % 2));
                for (mode, change, edges, has_more) in changes {
                    let angle_delta = change as i8 - 3;
                    if angle_delta != 0 && !mode::is_directional(mode) {
                        continue;
                    }
                    let mode = IntraMode { mode, angle_delta, filter: None };
                    check(&mut lines, &mut random, size, mode, (edges, has_more > 0));
                }
            }
        });
    }

    fn check(
        lines: &mut Lines,
        random: &mut Random,
        size: TxSize,
        mode: IntraMode,
        (edges, has_more): (usize, bool),
    ) {
        let kind = [Edges::Plain, Edges::Filtered, Edges::FilteredMore][edges];
        let Some(way) = Way::new(mode, size, kind) else {
            assert!(size.width().max(size.height()) > 16);
            return;
        };
        let (width, height) = (size.width(), size.height());
        // There is no more than what the painter promises.
        let (place, factor) = ((3, 5), if has_more { 2 } else { 1 });
        let (rows, columns) = (0..place.0 + height * factor, 0..place.1 + 2 * width);
        let mut samples = Grid::new(rows.clone(), columns.clone(), 0);
        let (base, range) = [(0, 256), (0, 2), (254, 2), (100, 30)][random.below(4)];
        samples.data_mut().fill_with(|| (base + random.below(range)) as u8);
        let mut expected = samples.clone();
        let stride = samples.stride();

        let mut predictor = IntraPredictor::new(size.width_log2(), size.height_log2(), 8);
        predictor.load_edges(&samples, place, width * factor, height * factor);
        let filter = [None, Some(false), Some(true)][edges];
        let filter = filter.map(|is_smooth| EdgeFilter {
            is_smooth,
            visible_width: width,
            visible_height: height,
        });
        predictor.run(mode, || filter, expected.tail_mut(place.0, place.1), stride);

        let more = if has_more { width.min(height) } else { 0 };
        let output = samples.tail_mut(place.0 - 1, place.1 - 1);
        way.predict(lines, output, stride, size, more);
        for y in rows {
            for x in columns.clone() {
                let (result, expected) = (samples[(y, x)], expected[(y, x)]);
                let place = (y as isize - 3, x as isize - 5);
                assert!(
                    result == expected,
                    "{size:?} {mode:?} {edges} {has_more}, {place:?}: {result}, {expected}"
                );
            }
        }
    }
}
