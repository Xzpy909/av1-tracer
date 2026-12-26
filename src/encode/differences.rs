//! The differences between samples and their prediction.

use crate::simd::{dispatch, Aligned, Floats, Ints, Rows, RowsMut, Shorts, Simd};

/// Samples, and the distance between their rows.
pub(super) type Samples<'a> = (&'a [u16], usize);

dispatch! {
    /// Writes the differences between two blocks of samples, row by row without gaps. Returns the
    /// sum of their squares. Width and height are powers of two from 4 to 64.
    pub(super) fn subtract(
        a: Samples,
        b: Samples,
        size: (usize, usize),
        output: &mut [i16],
    ) -> f32 = subtract_any;

    /// Adds up the squared differences between two areas, where each counts as much as its weight
    /// says. All samples in a part of a certain size, which has 4 or 8 rows and columns, have the
    /// same weight. The area can also be smaller than a part.
    pub(super) fn weighted_error(
        a: Samples,
        b: Samples,
        size: (usize, usize),
        weights: (&[f32], usize),
        part_size: (usize, usize),
    ) -> f32 = weighted_error_any;
}

#[inline(always)]
fn subtract_any<S: Simd>(
    simd: S,
    a: Samples,
    b: Samples,
    (width, height): (usize, usize),
    output: &mut [i16],
) -> f32 {
    match width {
        4 => subtract_rows::<_, 4, 4>(simd.four(), a, b, height, output),
        8 => subtract_rows::<_, 8, 8>(simd.four(), a, b, height, output),
        16 => subtract_rows::<_, 16, 16>(simd.eight(), a, b, height, output),
        32 if S::LANES == 16 => subtract_rows::<_, 32, 32>(simd, a, b, height, output),
        32 => subtract_rows::<_, 32, 16>(simd.eight(), a, b, height, output),
        _ if S::LANES == 16 => subtract_rows::<_, 64, 32>(simd, a, b, height, output),
        _ => subtract_rows::<_, 64, 16>(simd.eight(), a, b, height, output),
    }
}

/// Does the work for rows with `W` samples, `N` at a time.
#[inline(always)]
fn subtract_rows<S: Simd, const W: usize, const N: usize>(
    simd: S,
    a: Samples,
    b: Samples,
    height: usize,
    output: &mut [i16],
) -> f32 {
    let (a, b) = (Rows::<_, W>::new(a, height), Rows::<_, W>::new(b, height));
    let mut output = RowsMut::<_, W>::new((output, W), height);
    let mut total = 0.0;
    // The sum for 64 samples fits into 32 bits.
    let part = (64 / W).min(height);
    for start in (0..height).step_by(part) {
        let mut sum = simd.ints(0);
        for y in start..(start + part).min(height) {
            let (a, b, output) = (a.row(y), b.row(y), output.row(y));
            for x in (0..W).step_by(N) {
                let difference =
                    simd.load_shorts::<_, N>(&a[x..]) - simd.load_shorts::<_, N>(&b[x..]);
                difference.store::<_, N>(&mut output[x..]);
                sum = sum + difference.multiply_pairs(difference);
            }
        }
        total += sum.sum() as u32 as f32;
    }
    total
}

#[inline(always)]
fn weighted_error_any<S: Simd>(
    simd: S,
    (a, a_stride): Samples,
    (b, b_stride): Samples,
    (width, height): (usize, usize),
    (weights, weights_stride): (&[f32], usize),
    part_size: (usize, usize),
) -> f32 {
    let mut total = 0.0;
    let mut x = 0;
    // At most 32 columns at once, because larger parts would round the sum in another way.
    while x < width {
        let (a, b) = ((&a[x..], a_stride), (&b[x..], b_stride));
        let weights = (&weights[x / part_size.0..], weights_stride);
        let area = Area { a, b, height, weights, part_height: part_size.1 };
        let four = simd.four();
        let (count, error) = match (width - x, part_size.0) {
            (32.., 8) if S::LANES == 16 => (32, area.error::<_, 32, 32, 4, 1>(simd)),
            (32.., _) if S::LANES == 16 => (32, area.error::<_, 32, 32, 2, 1>(simd)),
            (32.., 8) => (32, area.error::<_, 32, 16, 4, 2>(simd.eight())),
            (32.., _) => (32, area.error::<_, 32, 16, 2, 2>(simd.eight())),
            (16.., 8) => (16, area.error::<_, 16, 16, 4, 1>(simd.eight())),
            (16.., _) => (16, area.error::<_, 16, 16, 2, 1>(simd.eight())),
            (8.., 8) => (8, area.error::<_, 8, 8, 4, 1>(four)),
            (8.., _) => (8, area.error::<_, 8, 8, 2, 1>(four)),
            (4.., _) => (4, area.error::<_, 4, 4, 4, 1>(four)),
            (count, _) => (count, area.error_of_few(count)),
        };
        total += error;
        x += count;
    }
    total
}

/// An area of up to 32 columns in which errors have different weights.
struct Area<'a> {
    a: Samples<'a>,
    b: Samples<'a>,
    height: usize,
    weights: (&'a [f32], usize),
    /// So many rows have the same weights.
    part_height: usize,
}

impl Area<'_> {
    /// The weighted error of `W` columns, which are in `COUNT` vectors with `N` samples. Each
    /// weight counts for `GROUP` pairs of samples.
    #[inline(always)]
    fn error<S: Simd, const W: usize, const N: usize, const GROUP: usize, const COUNT: usize>(
        &self,
        simd: S,
    ) -> f32 {
        let (a, b) = (Rows::<_, W>::new(self.a, self.height), Rows::new(self.b, self.height));
        let mut totals = [simd.floats(0.0); COUNT];
        for start in (0..self.height).step_by(self.part_height) {
            let mut sums = [simd.ints(0); COUNT];
            for y in start..(start + self.part_height).min(self.height) {
                let (a, b): (_, &[u16; W]) = (a.row(y), b.row(y));
                for i in 0..COUNT {
                    let [a, b] = [a, b].map(|row| simd.load_shorts::<_, N>(&row[i * N..]));
                    sums[i] = sums[i] + (a - b).multiply_pairs(a - b);
                }
            }
            let weights = &self.weights.0[start / self.part_height * self.weights.1..];
            for i in 0..COUNT {
                let weights = simd.repeat_floats::<GROUP>(&weights[i * (S::LANES / GROUP)..]);
                totals[i] = totals[i] + simd.floats_from_ints(sums[i]) * weights;
            }
        }
        // The order of this sum is the same for all vectors.
        let mut parts = Aligned([0.0; 16]);
        for i in 0..COUNT {
            totals[i].store(&mut parts[i * S::LANES..]);
        }
        let mut count = W / 2;
        while count > 1 {
            count /= 2;
            for i in 0..count {
                parts[i] += parts[count + i];
            }
        }
        parts[0]
    }

    /// The same for less than 4 columns.
    fn error_of_few(&self, width: usize) -> f32 {
        let mut total = 0.0;
        for start in (0..self.height).step_by(self.part_height) {
            let mut sum = 0;
            for y in start..(start + self.part_height).min(self.height) {
                for x in 0..width {
                    let [a, b] =
                        [self.a, self.b].map(|(row, stride)| i32::from(row[y * stride + x]));
                    sum += (a - b).pow(2);
                }
            }
            total += sum as f32 * self.weights.0[start / self.part_height * self.weights.1];
        }
        total
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::tests::Random;
    use crate::simd::with_all_vectors;

    #[test]
    fn differences_and_squares_are_exact() {
        let mut random = Random::new(1);
        let mut samples = || (0..70 * 64).map(|_| random.below(4096) as u16).collect::<Vec<_>>();
        let (a, b) = (samples(), samples());
        for width in [4, 8, 16, 32, 64] {
            for height in [4, 8, 16, 32, 64] {
                let mut expected = Vec::new();
                for y in 0..height {
                    let rows = a[y * 70..].iter().zip(&b[y * 65..]).take(width);
                    expected.extend(rows.map(|(&a, &b)| a as i16 - b as i16));
                }
                with_all_vectors!(check_with([(&a, 70), (&b, 65)], (width, height), &expected));
            }
        }
    }

    /// Sums of weighted errors are rounded, but this must be the same for all vectors.
    #[test]
    fn weighted_errors_are_the_same() {
        let mut random = Random::new(1);
        let mut samples = || (0..210 * 40).map(|_| random.below(1024) as u16).collect::<Vec<_>>();
        let (a, b) = (samples(), samples());
        let weights: Vec<f32> = (0..60 * 10).map(|i| 0.1 + (i * 7 % 60) as f32 / 9.0).collect();
        for part_size in [(4, 4), (8, 4), (4, 8), (8, 8)] {
            for size in [(200, 40), (128, 16), (64, 33), (63, 8), (37, 24), (8, 8), (3, 5)] {
                let mut expected = 0.0;
                for y in 0..size.1 {
                    for x in 0..size.0 {
                        let difference = f64::from(a[y * 205 + x]) - f64::from(b[y * 210 + x]);
                        let weight = weights[y / part_size.1 * 55 + x / part_size.0];
                        expected += difference.powi(2) * f64::from(weight);
                    }
                }
                let samples = [(&a[..], 205), (&b[..], 210)];
                let area = (samples, size, (&weights[..], 55), part_size);
                let sum = weighted_error(samples[0], samples[1], size, area.2, part_size);
                assert!((f64::from(sum) / expected - 1.0).abs() < 1e-5, "{sum}, {expected}");
                with_all_vectors!(check_error(area, sum));
            }
        }
    }

    type WeightedArea<'a> = ([Samples<'a>; 2], (usize, usize), (&'a [f32], usize), (usize, usize));

    fn check_error<S: Simd>(simd: S, area: WeightedArea, expected: f32) {
        let ([a, b], size, weights, part_size) = area;
        assert_eq!(weighted_error_any(simd, a, b, size, weights, part_size), expected, "{size:?}");
    }

    fn check_with<S: Simd>(simd: S, [a, b]: [Samples; 2], size: (usize, usize), expected: &[i16]) {
        let mut output = vec![0; expected.len()];
        let sum = subtract_any(simd, a, b, size, &mut output);
        assert_eq!(output, expected);
        let squares = expected
            .chunks(64)
            .map(|part| part.iter().map(|&value| i64::from(value).pow(2)).sum::<i64>() as f32);
        assert_eq!(sum, squares.sum::<f32>());
    }
}
