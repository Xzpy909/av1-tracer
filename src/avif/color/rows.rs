//! Rows of samples on their way to red, green and blue, with vector instructions.

use crate::simd::{dispatch, Bytes, Rows, RowsMut, Short, Shorts, Simd};

/// Pixels to convert at a time.
pub(super) const BLOCK: usize = 32;
/// The sum of the weights for two color samples next to a pixel.
pub(super) const WEIGHTS: i16 = 4;

/// The number of bits behind the point in the factors of a [`Matrix`].
const FRACTION: u32 = 13;
/// The same for the samples that they are multiplied with.
const SAMPLE_FRACTION: u32 = 4;
const SHIFT: u32 = FRACTION + SAMPLE_FRACTION;

/// Factors that turn samples into red, green and blue, and also change their bit depth. Samples are
/// measured from the middle of their range, so that 16 bits are enough for them and for the factors.
#[derive(Clone, Copy, Debug)]
pub(super) struct Matrix {
    middle: i16,
    luma: i16,
    /// For red, green and blue: the factors of both color planes.
    chroma: [[i16; 2]; 3],
    /// What the sums of the products need for the middle of luma, and for rounding.
    offset: i32,
    max: i16,
}

impl Matrix {
    /// `weights` are those of the color planes, relative to luma, in a pair for red, green and blue.
    /// The output has at most as many bits as the samples.
    pub fn new(weights: [[f64; 2]; 3], full_range: bool, bit_depth: u8, output_depth: u8) -> Self {
        assert!(output_depth <= bit_depth && bit_depth <= 12);
        let max = (1 << output_depth) - 1;
        let unit = 1 << (bit_depth - 8);
        let (luma_range, chroma_range, lowest) = if full_range {
            let range = (1 << bit_depth) - 1;
            (range, range, 0)
        } else {
            (219 * unit, 224 * unit, 16 * unit)
        };
        let fixed = |factor: f64, range: i32| {
            (factor / f64::from(range) * f64::from(max) * f64::from(1 << FRACTION)).round() as i16
        };
        let luma = fixed(1.0, luma_range);
        let middle = 1 << (bit_depth - 1);
        let from_middle = ((middle - lowest) << SAMPLE_FRACTION) * i32::from(luma);
        Matrix {
            middle: middle as i16,
            luma,
            chroma: weights.map(|pair| pair.map(|weight| fixed(weight, chroma_range))),
            offset: from_middle + (1 << (SHIFT - 1)),
            max: max as i16,
        }
    }
}

/// The color samples for a row of pixels, measured from the middle of their range.
///
/// Without `IS_HALF`, there is one for each pixel, and it has [`SAMPLE_FRACTION`]. Otherwise it is for
/// two pixels, and it is multiplied by [`WEIGHTS`]. There is one more at both ends then.
#[derive(Clone, Copy)]
pub(super) struct Colors<'a, const IS_HALF: bool> {
    pub rows: [&'a [i16]; 2],
    /// How much the color samples count for the first pixel of each pair, and for the second one. Those
    /// for the first pixel belong to the sample before, and to the one of the pair itself. Those for
    /// the second pixel belong to that one, and to the sample after it.
    pub weights: [[i16; 2]; 2],
}

dispatch! {
    /// Mixes two rows of color samples for [`Colors`] where each one is for two pixels.
    pub(super) fn mix_rows[P: Short](
        rows: [&[P]; 2],
        weights: [i16; 2],
        matrix: &Matrix,
        output: &mut [i16],
    ) = mix_samples;

    /// Prepares color samples for [`Colors`] where each one is for one pixel.
    pub(super) fn center[P: Short](row: &[P], matrix: &Matrix, output: &mut [i16]) = center_samples;

    /// Makes rows of red, green and blue. They and the rows of samples have the same length, which is a
    /// multiple of [`BLOCK`].
    pub(super) fn convert[P: Short, T: Short, const IS_HALF: bool](
        luma: &[P],
        colors: Colors<IS_HALF>,
        matrix: &Matrix,
        output: [&mut [T]; 3],
    ) = convert_row;

    /// Makes a row of gray from luma. Red, green and blue that have planes of their own are the same.
    pub(super) fn scale[P: Short, T: Short](
        row: &[P],
        matrix: &Matrix,
        output: &mut [T],
    ) = scale_samples;

    /// Puts the samples of each pixel next to each other. The rows can be longer than needed.
    pub(super) fn join[T: Short, const N: usize](
        channels: [&[T]; N],
        output: &mut [[T; N]],
    ) = join_samples;
}

#[inline(always)]
fn mix_samples<S: Simd, P: Short>(
    _: S,
    [above, below]: [&[P]; 2],
    [first, second]: [i16; 2],
    matrix: &Matrix,
    output: &mut [i16],
) {
    let middle = matrix.middle * WEIGHTS;
    for ((output, above), below) in output.iter_mut().zip(above).zip(below) {
        *output = above.to_i16() * first + below.to_i16() * second - middle;
    }
}

#[inline(always)]
fn center_samples<S: Simd, P: Short>(_: S, row: &[P], matrix: &Matrix, output: &mut [i16]) {
    for (output, sample) in output.iter_mut().zip(row) {
        *output = (sample.to_i16() - matrix.middle) << SAMPLE_FRACTION;
    }
}

#[inline(always)]
fn scale_samples<S: Simd, P: Short, T: Short>(_: S, row: &[P], matrix: &Matrix, output: &mut [T]) {
    let (factor, max) = (i32::from(matrix.luma), i32::from(matrix.max));
    if factor == 1 << FRACTION {
        // The range and the bit depth are right already.
        for (output, sample) in output.iter_mut().zip(row) {
            *output = T::from_i16(sample.to_i16());
        }
        return;
    }
    for (output, sample) in output.iter_mut().zip(row) {
        let sample = i32::from(sample.to_i16() - matrix.middle) << SAMPLE_FRACTION;
        *output = T::from_i16(((sample * factor + matrix.offset) >> SHIFT).clamp(0, max) as i16);
    }
}

#[inline(always)]
fn join_samples<S: Simd, T: Short, const N: usize>(
    _: S,
    channels: [&[T]; N],
    output: &mut [[T; N]],
) {
    for channel in channels {
        assert!(channel.len() >= output.len());
    }
    for (x, pixel) in output.iter_mut().enumerate() {
        for c in 0..N {
            pixel[c] = channels[c][x];
        }
    }
}

#[inline(always)]
fn convert_row<S: Simd, P: Short, T: Short, const IS_HALF: bool>(
    simd: S,
    luma: &[P],
    colors: Colors<IS_HALF>,
    matrix: &Matrix,
    output: [&mut [T]; 3],
) {
    convert_blocks(simd.eight(), luma, colors, matrix, output);
}

/// Two vectors have the numbers for a block. Their order is the one that [`Bytes::widen`] gives: both
/// take 8 from the first half of the block, and then 8 from the second half.
#[inline(always)]
fn convert_blocks<S: Simd, P: Short, T: Short, const IS_HALF: bool>(
    simd: S,
    luma: &[P],
    colors: Colors<IS_HALF>,
    matrix: &Matrix,
    [red, green, blue]: [&mut [T]; 3],
) {
    let count = luma.len() / BLOCK;
    let luma = Blocks::new(luma, count);
    let (first, second) = (colors.rows[0], colors.rows[1]);
    let (half, full) = if IS_HALF { (count, 0) } else { (0, count) };
    let full = [Blocks::new(first, full), Blocks::new(second, full)];
    let half = [HalfBlocks::new(first, half), HalfBlocks::new(second, half)];
    let mut output = [
        RowsMut::<T, BLOCK>::new((red, BLOCK), count),
        RowsMut::<T, BLOCK>::new((green, BLOCK), count),
        RowsMut::<T, BLOCK>::new((blue, BLOCK), count),
    ];

    let [[before, own], [other_own, after]] = colors.weights;
    let weights =
        [[simd.shorts(before), simd.shorts(own)], [simd.shorts(other_own), simd.shorts(after)]];
    let (zero, middle) = (simd.shorts(0), simd.shorts(matrix.middle));
    let unit = simd.shorts(1 << SAMPLE_FRACTION);
    let for_luma = simd.short_pairs(matrix.luma, 0);
    let [red, green, blue] = matrix.chroma;
    let for_chroma = [
        simd.short_pairs(red[0], red[1]),
        simd.short_pairs(green[0], green[1]),
        simd.short_pairs(blue[0], blue[1]),
    ];
    for i in 0..count {
        let luma = luma.load(simd, i);
        let [cb, cr] = if IS_HALF {
            [half[0].load(simd, i, &weights), half[1].load(simd, i, &weights)]
        } else {
            [full[0].load(simd, i), full[1].load(simd, i)]
        };
        let mut rgb = [[zero; 2]; 3];
        for j in 0..2 {
            let luma = (luma[j] - middle).multiply(unit);
            let pairs = [luma.pair(zero), cb[j].pair(cr[j])];
            for c in 0..3 {
                rgb[c][j] = simd.mix(&pairs, &[for_luma, for_chroma[c]], (matrix.offset, SHIFT));
            }
        }
        for c in 0..3 {
            let output = output[c].row(i);
            if T::IS_BYTE {
                S::Bytes::narrow_and_clamp(rgb[c]).store_start(output);
                continue;
            }
            for j in 0..2 {
                let mut halves = RowsMut::<T, 8>::new((&mut output[8 * j..], BLOCK / 2), 2);
                rgb[c][j].clamp(0, matrix.max).store_rows(&mut halves, 0);
            }
        }
    }
}

/// A row with a number for each pixel.
struct Blocks<'a, P> {
    blocks: Rows<'a, P, BLOCK>,
    /// The numbers for the first vector in both halves of each block, and those for the second one.
    parts: [Rows<'a, P, 8>; 2],
}

impl<'a, P: Short> Blocks<'a, P> {
    #[inline(always)]
    fn new(row: &'a [P], count: usize) -> Self {
        let second = row.get(8..).unwrap_or_default();
        Blocks {
            blocks: Rows::new((row, BLOCK), count),
            parts: [
                Rows::new((row, BLOCK / 2), 2 * count),
                Rows::new((second, BLOCK / 2), 2 * count),
            ],
        }
    }

    #[inline(always)]
    fn load<S: Simd>(&self, simd: S, i: usize) -> [S::Shorts; 2] {
        if P::IS_BYTE {
            return simd.load_bytes(self.blocks.row(i)).widen();
        }
        [simd.load_rows(self.parts[0], 2 * i), simd.load_rows(self.parts[1], 2 * i)]
    }
}

/// A row with a number for two pixels, and one more at both ends.
struct HalfBlocks<'a> {
    before: Rows<'a, i16, { BLOCK / 2 }>,
    own: Rows<'a, i16, { BLOCK / 2 }>,
    after: Rows<'a, i16, { BLOCK / 2 }>,
}

impl<'a> HalfBlocks<'a> {
    #[inline(always)]
    fn new(row: &'a [i16], count: usize) -> Self {
        HalfBlocks {
            before: Rows::new((row, BLOCK / 2), count),
            own: Rows::new((&row[1..], BLOCK / 2), count),
            after: Rows::new((&row[2..], BLOCK / 2), count),
        }
    }

    /// Mixes the numbers next to each pixel, see [`Colors::weights`].
    #[inline(always)]
    fn load<S: Simd>(&self, simd: S, i: usize, weights: &[[S::Shorts; 2]; 2]) -> [S::Shorts; 2] {
        let before = simd.load_line(self.before.row(i));
        let own = simd.load_line(self.own.row(i));
        let after = simd.load_line(self.after.row(i));
        let first = before.multiply(weights[0][0]) + own.multiply(weights[0][1]);
        let second = own.multiply(weights[1][0]) + after.multiply(weights[1][1]);
        first.interleave(second)
    }
}
