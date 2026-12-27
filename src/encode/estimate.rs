//! Quick estimates of how much it takes to encode differences.

use super::differences::Samples;
use crate::simd::{dispatch, Ints, Rows, Shorts, Simd};

/// Adds up the sizes of the coefficients after a Hadamard transform, which is similar to the real
/// ones, but much faster. The differences between the samples and their prediction are transformed
/// in squares of 8x8, or 4x4 if one of the sides is shorter.
pub(super) fn estimate(
    samples: Samples,
    predicted: Samples,
    size: (usize, usize),
    bit_depth: u8,
) -> f32 {
    if size.0.min(size.1) < 8 {
        let shift = shift(bit_depth);
        return (add_up_small(samples, predicted, size, shift) << shift) as f32 / 4.0;
    }
    let mut squares = [0.0; 64];
    let squares = &mut squares[..size.0 * size.1 / 64];
    estimate_squares(samples, predicted, size.0, bit_depth, squares);
    squares.iter().sum()
}

/// The same for each square of 8x8 samples in a block, row by row.
pub(super) fn estimate_squares(
    samples: Samples,
    predicted: Samples,
    width: usize,
    bit_depth: u8,
    squares: &mut [f32],
) {
    add_up_large(samples, predicted, width, shift(bit_depth), squares);
}

/// By how many bits differences are shortened, because the numbers have only 16 bits.
fn shift(bit_depth: u8) -> u32 {
    u32::from(bit_depth.max(10) - 10)
}

dispatch! {
    /// Gives the average size of the coefficients for each square of 8x8, multiplied by 8.
    fn add_up_large(
        samples: Samples,
        predicted: Samples,
        width: usize,
        shift: u32,
        squares: &mut [f32],
    ) = large_squares_of_any_width;

    /// Gives the sum for all squares of 4x4.
    fn add_up_small(
        samples: Samples,
        predicted: Samples,
        size: (usize, usize),
        shift: u32,
    ) -> u32 = small_squares;
}

#[inline(always)]
fn large_squares_of_any_width<S: Simd>(
    simd: S,
    samples: Samples,
    predicted: Samples,
    width: usize,
    shift: u32,
    squares: &mut [f32],
) {
    match width {
        8 => large_squares::<_, 8>(simd.four(), samples, predicted, width, shift, squares),
        16 => large_squares::<_, 16>(simd.eight(), samples, predicted, width, shift, squares),
        _ if S::LANES == 16 => {
            large_squares::<_, 32>(simd, samples, predicted, width, shift, squares);
        }
        _ => large_squares::<_, 16>(simd.eight(), samples, predicted, width, shift, squares),
    }
}

/// Transforms the squares in `W` columns at a time. Each part of a vector with 128 bits is for one
/// of them.
#[inline(always)]
fn large_squares<S: Simd, const W: usize>(
    simd: S,
    samples: Samples,
    predicted: Samples,
    width: usize,
    shift: u32,
    squares: &mut [f32],
) {
    let ones = simd.short_pairs(1, 1);
    for (y, squares) in squares.chunks_exact_mut(width / 8).enumerate() {
        for (x, squares) in squares.chunks_exact_mut(W / 8).enumerate() {
            let mut rows = subtract::<_, W, 8>(simd, samples, predicted, (x * W, y * 8), shift);
            combine_rows(&mut rows, 4);
            combine_rows(&mut rows, 2);
            combine_rows(&mut rows, 1);
            // This brings the values from both halves of the rows together, and the results next
            // to each other. The third time, it brings together those that are neighbors here.
            for _ in 0..2 {
                interleave_rows(&mut rows);
                combine_rows(&mut rows, 1);
            }
            interleave_rows(&mut rows);
            let mut sum = simd.ints(0);
            for pair in rows.chunks_exact(2) {
                sum = sum + sizes_of_last_step(pair[0], pair[1]).multiply_pairs(ones);
            }
            let mut sums = [0; 16];
            sum.store(&mut sums);
            for (square, sums) in squares.iter_mut().zip(sums.chunks_exact(4)) {
                let sum = (sums[0] + sums[1]) + (sums[2] + sums[3]);
                *square = (sum << shift) as f32 / 4.0;
            }
        }
    }
}

/// Transforms two squares of 4x4 at a time.
#[inline(always)]
fn small_squares<S: Simd>(
    simd: S,
    samples: Samples,
    predicted: Samples,
    (width, height): (usize, usize),
    shift: u32,
) -> u32 {
    let simd = simd.four();
    let ones = simd.short_pairs(1, 1);
    // The second square is next to the first one, or below. If there is only one, it is used twice.
    let (step_x, step_y) = if width > 4 { (4, 0) } else { (0, height.min(8) - 4) };
    let mut sum = simd.ints(0);
    for y in (0..height).step_by(4 + step_y) {
        for x in (0..width).step_by(4 + step_x) {
            let mut rows = subtract::<_, 4, 4>(simd, samples, predicted, (x, y), shift);
            let place = (x + step_x, y + step_y);
            let others = subtract::<_, 4, 4>(simd, samples, predicted, place, shift);
            for i in 0..4 {
                [rows[i], _] = rows[i].interleave(others[i]);
            }
            combine_rows(&mut rows, 2);
            combine_rows(&mut rows, 1);
            interleave_rows(&mut rows);
            combine_rows(&mut rows, 1);
            interleave_rows(&mut rows);
            for pair in rows.chunks_exact(2) {
                sum = sum + sizes_of_last_step(pair[0], pair[1]).multiply_pairs(ones);
            }
        }
    }
    let sum = 2 * sum.sum() as u32;
    if width * height == 16 {
        sum / 2
    } else {
        sum
    }
}

/// The differences between `N` rows of samples and their prediction. Each has `W` samples.
#[inline(always)]
fn subtract<S: Simd, const W: usize, const N: usize>(
    simd: S,
    (samples, stride): Samples,
    (predicted, predicted_stride): Samples,
    (x, y): (usize, usize),
    shift: u32,
) -> [S::Shorts; N] {
    let samples = Rows::<_, W>::new((&samples[y * stride + x..], stride), N);
    let predicted = (&predicted[y * predicted_stride + x..], predicted_stride);
    let predicted = Rows::<_, W>::new(predicted, N);
    let mut differences = [simd.shorts(0); N];
    for (i, difference) in differences.iter_mut().enumerate() {
        let samples = simd.load_shorts::<_, W>(samples.row(i));
        let predicted = simd.load_shorts::<_, W>(predicted.row(i));
        *difference = (samples - predicted).shift_right(shift);
    }
    differences
}

/// Replaces each two rows at a distance with their sum and their difference.
#[inline(always)]
fn combine_rows<V: Shorts, const N: usize>(rows: &mut [V; N], distance: usize) {
    for i in 0..N {
        if i & distance == 0 {
            let (a, b) = (rows[i], rows[i + distance]);
            rows[i] = a + b;
            rows[i + distance] = a - b;
        }
    }
}

/// Takes the values of each two rows in turns.
#[inline(always)]
fn interleave_rows<V: Shorts, const N: usize>(rows: &mut [V; N]) {
    for i in 0..N / 2 {
        [rows[2 * i], rows[2 * i + 1]] = rows[2 * i].interleave(rows[2 * i + 1]);
    }
}

/// The last step would give a + b and a - b. The sum of their sizes is twice the larger one of a
/// and b.
#[inline(always)]
fn sizes_of_last_step<V: Shorts>(a: V, b: V) -> V {
    a.abs().max(b.abs())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The sum of the sizes of all coefficients, computed one by one.
    fn exact(differences: &[i32], width: usize, size: usize) -> f32 {
        let height = differences.len() / width;
        let mut total = 0;
        for (y, x) in (0..height * width).map(|i| (i / width, i % width)) {
            // Each coefficient is a sum with a pattern of signs.
            let mut sum = 0;
            for i in 0..size * size {
                let (row, column) = (i / size, i % size);
                let signs = (row & (y % size)).count_ones() + (column & (x % size)).count_ones();
                let place = (y / size * size + row) * width + x / size * size + column;
                sum += if signs % 2 == 0 { differences[place] } else { -differences[place] };
            }
            total += sum.abs();
        }
        total as f32 / size as f32
    }

    #[test]
    fn matches_exact_sum() {
        let mut random = crate::encode::tests::Random::new(1);
        for (width, height, size) in [(8, 8, 8), (16, 8, 8), (4, 4, 4), (16, 4, 4), (4, 8, 4)] {
            let mut samples = || (0..width * height).map(|_| random.below(1024) as u16).collect();
            let (a, b): (Vec<u16>, Vec<u16>) = (samples(), samples());
            let differences: Vec<i32> =
                a.iter().zip(&b).map(|(&a, &b)| i32::from(a) - i32::from(b)).collect();
            let result = estimate((&a, width), (&b, width), (width, height), 10);
            assert_eq!(result, exact(&differences, width, size), "{width}x{height}");
        }
    }
}
