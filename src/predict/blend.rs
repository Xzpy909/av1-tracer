//! Combining two predictions of a block.

use super::inter::{first_shift, to_i16, BIAS, MAX_SIZE};
use crate::block::{mode, BlockSize};
use crate::sample::Sample;
use crate::simd::{dispatch, Ints, Rows, RowsMut, Shorts, Simd};

/// Weights for the samples of a block, from 0 to 64, in rows of `MAX_SIZE`.
pub(crate) type Mask = [u8; MAX_SIZE * MAX_SIZE];

/// How strongly the prediction with the vector of a neighbor fades out from the edge. The weights
/// of the own prediction for `n` samples start at index `n`, and go up to 64.
const OVERLAP_WEIGHTS: [i16; 64] = [
    0, 0, 45, 64, 39, 50, 59, 64, 36, 42, 48, 53, 57, 61, 64, 64, 34, 37, 40, 43, 46, 49, 52, 54,
    56, 58, 60, 61, 64, 64, 64, 64, 33, 35, 36, 38, 40, 41, 43, 44, 45, 47, 48, 50, 51, 52, 53, 55,
    56, 57, 58, 59, 60, 60, 61, 62, 64, 64, 64, 64, 64, 64, 64, 64,
];

/// The weights of the neighbor's prediction, as parts of 32768.
const OVERLAP_FACTORS: [i16; 64] = {
    let mut factors = [0; 64];
    let mut i = 2;
    while i < 64 {
        factors[i] = (64 - OVERLAP_WEIGHTS[i]) << 9;
        i += 1;
    }
    factors
};

/// How strongly an intra prediction fades out from the edge, for 128 samples.
const INTRA_WEIGHTS: [u8; 128] = [
    60, 58, 56, 54, 52, 50, 48, 47, 45, 44, 42, 41, 39, 38, 37, 35, 34, 33, 32, 31, 30, 29, 28, 27,
    26, 25, 24, 23, 22, 22, 21, 20, 19, 19, 18, 18, 17, 16, 16, 15, 15, 14, 14, 13, 13, 12, 12, 12,
    11, 11, 10, 10, 10, 9, 9, 9, 8, 8, 8, 8, 7, 7, 7, 7, 6, 6, 6, 6, 6, 5, 5, 5, 5, 5, 4, 4, 4, 4,
    4, 4, 4, 4, 3, 3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
];

/// The directions of lines that separate two predictions, by their angle.
const HORIZONTAL: usize = 0;
const VERTICAL: usize = 1;
const OBLIQUE_27: usize = 2;
const OBLIQUE_63: usize = 3;
const OBLIQUE_117: usize = 4;
const OBLIQUE_153: usize = 5;

/// The lines for blocks that are higher than wide, wider than high, and square: a direction, and
/// the position to the right and down in units of 1/8 of the block.
const WEDGES: [[(usize, usize, usize); 16]; 3] = [
    [
        (OBLIQUE_27, 4, 4),
        (OBLIQUE_63, 4, 4),
        (OBLIQUE_117, 4, 4),
        (OBLIQUE_153, 4, 4),
        (HORIZONTAL, 4, 2),
        (HORIZONTAL, 4, 4),
        (HORIZONTAL, 4, 6),
        (VERTICAL, 4, 4),
        (OBLIQUE_27, 4, 2),
        (OBLIQUE_27, 4, 6),
        (OBLIQUE_153, 4, 2),
        (OBLIQUE_153, 4, 6),
        (OBLIQUE_63, 2, 4),
        (OBLIQUE_63, 6, 4),
        (OBLIQUE_117, 2, 4),
        (OBLIQUE_117, 6, 4),
    ],
    [
        (OBLIQUE_27, 4, 4),
        (OBLIQUE_63, 4, 4),
        (OBLIQUE_117, 4, 4),
        (OBLIQUE_153, 4, 4),
        (VERTICAL, 2, 4),
        (VERTICAL, 4, 4),
        (VERTICAL, 6, 4),
        (HORIZONTAL, 4, 4),
        (OBLIQUE_27, 4, 2),
        (OBLIQUE_27, 4, 6),
        (OBLIQUE_153, 4, 2),
        (OBLIQUE_153, 4, 6),
        (OBLIQUE_63, 2, 4),
        (OBLIQUE_63, 6, 4),
        (OBLIQUE_117, 2, 4),
        (OBLIQUE_117, 6, 4),
    ],
    [
        (OBLIQUE_27, 4, 4),
        (OBLIQUE_63, 4, 4),
        (OBLIQUE_117, 4, 4),
        (OBLIQUE_153, 4, 4),
        (HORIZONTAL, 4, 2),
        (HORIZONTAL, 4, 6),
        (VERTICAL, 2, 4),
        (VERTICAL, 6, 4),
        (OBLIQUE_27, 4, 2),
        (OBLIQUE_27, 4, 6),
        (OBLIQUE_153, 4, 2),
        (OBLIQUE_153, 4, 6),
        (OBLIQUE_63, 2, 4),
        (OBLIQUE_63, 6, 4),
        (OBLIQUE_117, 2, 4),
        (OBLIQUE_117, 6, 4),
    ],
];

/// Masks of 64x64 samples for each direction. The lines go through the center.
static WEDGE_MASKS: [[[u8; 64]; 64]; 6] = {
    // The weights around a line, in even rows, odd rows, and for vertical lines. All weights
    // before are 0, and all behind are 64.
    const WEIGHTS: [[u8; 8]; 3] = [
        [1, 4, 11, 27, 46, 58, 62, 63],
        [1, 2, 6, 18, 37, 53, 60, 63],
        [0, 2, 7, 21, 43, 57, 62, 64],
    ];
    const fn weight(kind: usize, position: usize) -> u8 {
        match position {
            0..=27 => 0,
            28..=35 => WEIGHTS[kind][position - 28],
            _ => 64,
        }
    }
    let mut masks = [[[0; 64]; 64]; 6];
    let mut y: usize = 0;
    while y < 64 {
        let mut x: usize = 0;
        while x < 64 {
            // The oblique line moves by one sample every two rows.
            let moved = (x + y.div_ceil(2)).saturating_sub(16);
            let oblique = weight(y % 2, moved);
            let straight = weight(2, x);
            masks[VERTICAL][y][x] = straight;
            masks[HORIZONTAL][x][y] = straight;
            masks[OBLIQUE_63][y][x] = oblique;
            masks[OBLIQUE_27][x][y] = oblique;
            masks[OBLIQUE_117][y][63 - x] = 64 - oblique;
            masks[OBLIQUE_153][63 - x][y] = 64 - oblique;
            x += 1;
        }
        y += 1;
    }
    masks
};

/// Makes a mask that separates two predictions along a line.
pub(crate) fn wedge_mask(mask: &mut Mask, size: BlockSize, index: u8, sign: bool) {
    let (width, height) = (size.width(), size.height());
    let shape = match width.cmp(&height) {
        std::cmp::Ordering::Less => 0,
        std::cmp::Ordering::Greater => 1,
        std::cmp::Ordering::Equal => 2,
    };
    let (direction, x, y) = WEDGES[shape][usize::from(index)];
    let (x, y) = (32 - x * width / 8, 32 - y * height / 8);
    let rows = &WEDGE_MASKS[direction][y..y + height];
    // The first prediction is always used in the upper left corner without the sign.
    let edge = rows[0][x..x + width].iter().chain(rows[1..].iter().map(|row| &row[x]));
    let sum: usize = edge.map(|&weight| usize::from(weight)).sum();
    let count = width + height - 1;
    let is_flipped = (sum + count / 2) / count < 32;
    for (output, row) in mask.chunks_exact_mut(MAX_SIZE).zip(rows) {
        for (output, &weight) in output.iter_mut().zip(&row[x..x + width]) {
            *output = if is_flipped == sign { weight } else { 64 - weight };
        }
    }
}

/// Makes a mask from the difference between two predictions.
pub(crate) fn difference_mask(
    mask: &mut Mask,
    predictions: [&[i16]; 2],
    (width, height): (usize, usize),
    bit_depth: u8,
    inverse: bool,
) {
    let shift = u32::from(bit_depth - 8) + 7 - first_shift(bit_depth);
    let rows = predictions[0].chunks_exact(width).zip(predictions[1].chunks_exact(width));
    for (output, (first, second)) in mask.chunks_exact_mut(MAX_SIZE).zip(rows).take(height) {
        for (output, (&first, &second)) in output.iter_mut().zip(first.iter().zip(second)) {
            let difference = (i32::from(first) - i32::from(second)).abs();
            let difference = (difference + (1 << shift >> 1)) >> shift;
            let weight = (38 + difference / 16).min(64) as u8;
            *output = if inverse { 64 - weight } else { weight };
        }
    }
}

/// The scale of predictions that will be combined, compared to samples.
fn prediction_shift(bit_depth: u8) -> u32 {
    7 - first_shift(bit_depth)
}

dispatch! {
    /// Combines two predictions with the same weights for all samples. The sum of the weights is
    /// 16.
    pub(crate) fn mix[T: Sample](
        predictions: [&[i16]; 2],
        weights: [i32; 2],
        bit_depth: u8,
        output: &mut [T],
        stride: usize,
        width: usize,
    ) = mix_any_width;
}

#[inline(always)]
fn mix_any_width<S: Simd, T: Sample>(
    simd: S,
    predictions: [&[i16]; 2],
    weights: [i32; 2],
    bit_depth: u8,
    output: &mut [T],
    stride: usize,
    width: usize,
) {
    let (four, eight) = (simd.four(), simd.eight());
    match width {
        2 => mix_rows::<_, T, 2>(four, predictions, weights, bit_depth, output, stride, width),
        4 => mix_rows::<_, T, 4>(four, predictions, weights, bit_depth, output, stride, width),
        8 => mix_rows::<_, T, 8>(four, predictions, weights, bit_depth, output, stride, width),
        17.. if S::LANES == 16 => {
            mix_rows::<_, T, 32>(simd, predictions, weights, bit_depth, output, stride, width);
        }
        _ => mix_rows::<_, T, 16>(eight, predictions, weights, bit_depth, output, stride, width),
    }
}

/// Combines `W` samples at a time.
#[inline(always)]
fn mix_rows<S: Simd, T: Sample, const W: usize>(
    simd: S,
    predictions: [&[i16]; 2],
    weights: [i32; 2],
    bit_depth: u8,
    output: &mut [T],
    stride: usize,
    width: usize,
) {
    let max = (1 << bit_depth) - 1;
    let shift = prediction_shift(bit_depth) + 4;
    let offset = simd.ints(16 * BIAS + (1 << shift >> 1));
    let weights = simd.short_pairs(weights[0] as i16, weights[1] as i16);
    let height = predictions[0].len() / width;
    for x in (0..width).step_by(W) {
        let first = Rows::<_, W>::new((&predictions[0][x..], width), height);
        let second = Rows::<_, W>::new((&predictions[1][x..], width), height);
        let mut output = RowsMut::<_, W>::new((&mut output[x..], stride), height);
        for y in 0..height {
            let first = simd.load_shorts::<_, W>(first.row(y));
            let [low, high] = first.interleave(simd.load_shorts::<_, W>(second.row(y)));
            let low = (low.multiply_pairs(weights) + offset).shift_right(shift);
            let high = (high.multiply_pairs(weights) + offset).shift_right(shift);
            low.pack(high).clamp(0, max).store::<_, W>(output.row(y));
        }
    }
}

/// Combines two predictions with a mask, which is made for luma samples.
pub(crate) fn mix_with_mask<T: Sample>(
    predictions: [&[i16]; 2],
    mask: &Mask,
    shifts: (usize, usize),
    bit_depth: u8,
    output: &mut [T],
    stride: usize,
    width: usize,
) {
    let max = (1 << bit_depth) - 1;
    let shift = prediction_shift(bit_depth) + 6;
    let offset = 64 * BIAS + (1 << shift >> 1);
    let rows = predictions[0].chunks_exact(width).zip(predictions[1].chunks_exact(width));
    let mut weights = [0; MAX_SIZE];
    for (y, (output, (first, second))) in output.chunks_mut(stride).zip(rows).enumerate() {
        weights_for_row(mask, y, shifts, &mut weights[..width]);
        let samples = first.iter().zip(second).zip(&weights);
        for (output, ((&first, &second), &weight)) in output.iter_mut().zip(samples) {
            let weight = i16::from(weight);
            let sum =
                i32::from(first) * i32::from(weight) + i32::from(second) * i32::from(64 - weight);
            *output = T::from_i16(to_i16((sum + offset) >> shift).clamp(0, max));
        }
    }
}

/// The weights of a row of samples. For color planes they are averages of the ones for luma.
fn weights_for_row(mask: &Mask, y: usize, shifts: (usize, usize), weights: &mut [u8]) {
    let (shift_x, shift_y) = shifts;
    let first = &mask[(y << shift_y) * MAX_SIZE..][..MAX_SIZE];
    if shift_x == 0 {
        weights.copy_from_slice(&first[..weights.len()]);
        return;
    }
    if shift_y == 0 {
        for (weight, pair) in weights.iter_mut().zip(first.chunks_exact(2)) {
            *weight = (pair[0] + pair[1]).div_ceil(2);
        }
        return;
    }
    let second = &mask[(2 * y + 1) * MAX_SIZE..][..MAX_SIZE];
    let pairs = first.chunks_exact(2).zip(second.chunks_exact(2));
    for (weight, (above, below)) in weights.iter_mut().zip(pairs) {
        let sum = [above[0], above[1], below[0], below[1]].map(u16::from).iter().sum::<u16>();
        *weight = ((sum + 2) >> 2) as u8;
    }
}

/// Mixes an inter prediction into an intra prediction, with a mask that is made for luma samples.
pub(crate) fn mix_intra_with_mask<T: Sample>(
    inter: &[T],
    mask: &Mask,
    shifts: (usize, usize),
    output: &mut [T],
    stride: usize,
    width: usize,
) {
    let mut weights = [0; MAX_SIZE];
    for (y, (output, inter)) in output.chunks_mut(stride).zip(inter.chunks_exact(width)).enumerate()
    {
        weights_for_row(mask, y, shifts, &mut weights[..width]);
        for (output, (&inter, &weight)) in output.iter_mut().zip(inter.iter().zip(&weights)) {
            *output = mix_samples(*output, inter, weight);
        }
    }
}

/// Mixes an inter prediction into an intra prediction, which fades out with the distance from the
/// edge that it comes from.
pub(crate) fn mix_intra<T: Sample>(
    inter: &[T],
    intra_mode: u8,
    output: &mut [T],
    stride: usize,
    (width, height): (usize, usize),
) {
    let scale = MAX_SIZE / width.max(height);
    for (y, (output, inter)) in output.chunks_mut(stride).zip(inter.chunks_exact(width)).enumerate()
    {
        for (x, (output, &inter)) in output.iter_mut().zip(inter).enumerate() {
            let weight = match intra_mode {
                mode::V => INTRA_WEIGHTS[y * scale],
                mode::H => INTRA_WEIGHTS[x * scale],
                mode::SMOOTH => INTRA_WEIGHTS[x.min(y) * scale],
                _ => 32,
            };
            *output = mix_samples(*output, inter, weight);
        }
    }
}

dispatch! {
    /// Mixes the prediction with the vector of the block above into the upper part of a block.
    pub(crate) fn mix_from_above[T: Sample](
        other: &[T],
        output: &mut [T],
        stride: usize,
        size: (usize, usize),
    ) = mix_upper_part;

    /// Mixes the prediction with the vector of the block to the left into the left part of a
    /// block.
    pub(crate) fn mix_from_left[T: Sample](
        other: &[T],
        output: &mut [T],
        stride: usize,
        size: (usize, usize),
    ) = mix_left_part;
}

#[inline(always)]
fn mix_upper_part<S: Simd, T: Sample>(
    simd: S,
    other: &[T],
    output: &mut [T],
    stride: usize,
    size: (usize, usize),
) {
    let (four, eight) = (simd.four(), simd.eight());
    match size.0 {
        4 => mix_edge::<_, T, 4, true>(four, other, output, stride, size),
        8 => mix_edge::<_, T, 8, true>(four, other, output, stride, size),
        _ => mix_edge::<_, T, 16, true>(eight, other, output, stride, size),
    }
}

#[inline(always)]
fn mix_left_part<S: Simd, T: Sample>(
    simd: S,
    other: &[T],
    output: &mut [T],
    stride: usize,
    size: (usize, usize),
) {
    let (four, eight) = (simd.four(), simd.eight());
    match size.0 {
        2 => mix_edge::<_, T, 2, false>(four, other, output, stride, size),
        4 => mix_edge::<_, T, 4, false>(four, other, output, stride, size),
        8 => mix_edge::<_, T, 8, false>(four, other, output, stride, size),
        _ => mix_edge::<_, T, 16, false>(eight, other, output, stride, size),
    }
}

/// Mixes `W` samples at a time. The weights belong to the rows if `IS_ABOVE`, or to the columns.
#[inline(always)]
fn mix_edge<S: Simd, T: Sample, const W: usize, const IS_ABOVE: bool>(
    simd: S,
    other: &[T],
    output: &mut [T],
    stride: usize,
    (width, height): (usize, usize),
) {
    for x in (0..width).step_by(W) {
        let other = Rows::<_, W>::new((&other[x..], width), height);
        let mut output = RowsMut::<_, W>::new((&mut output[x..], stride), height);
        let mut factors = simd.shorts(0);
        if !IS_ABOVE {
            factors = simd.load_shorts::<_, W>(&OVERLAP_FACTORS[width + x..]);
        }
        for y in 0..height {
            if IS_ABOVE {
                factors = simd.shorts(OVERLAP_FACTORS[height + y]);
            }
            let samples = simd.load_shorts::<_, W>(output.row(y));
            let difference = simd.load_shorts::<_, W>(other.row(y)) - samples;
            (samples + difference.multiply_high(factors)).store::<_, W>(output.row(y));
        }
    }
}

/// Mixes two samples. The weight is that of the first, from 0 to 64.
#[inline(always)]
fn mix_samples<T: Sample>(first: T, second: T, weight: u8) -> T {
    let (first, second, weight) = (first.to_i16(), second.to_i16(), i16::from(weight));
    let sum = i32::from(first) * i32::from(weight) + i32::from(second) * i32::from(64 - weight);
    T::from_i16(to_i16((sum + 32) >> 6))
}
