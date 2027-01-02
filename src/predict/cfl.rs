//! Predicting color samples from the luma samples at the same place.

use crate::block::{BlockSize, TxSize};
use crate::grid::Grid;
use crate::header::FrameSize;
use crate::sample::Sample;
use crate::simd::{dispatch, Ints, Rows, RowsMut, Shorts, Simd};

/// By how much luma samples differ from their average, for the area of a color transform.
pub(crate) struct LumaChanges {
    /// Row after row, in units of 1/8.
    values: [i16; 32 * 32],
    width: usize,
    height: usize,
}

impl Default for LumaChanges {
    fn default() -> Self {
        LumaChanges { values: [0; 32 * 32], width: 4, height: 4 }
    }
}

/// Where the luma samples of a block end. Behind the last transform that starts inside the frame,
/// there are none. The place of the block is in units of 4 luma samples.
pub(crate) fn luma_end(
    (row, column): (usize, usize),
    size: BlockSize,
    tx_size: TxSize,
    frame_size: &FrameSize,
) -> (usize, usize) {
    let end = |start: usize, count: usize, step: usize, limit: usize| {
        (start + (limit - start).div_ceil(step) * step).min(start + count) * 4
    };
    (
        end(row, size.height4(), tx_size.height4(), frame_size.mi_rows),
        end(column, size.width4(), tx_size.width4(), frame_size.mi_cols),
    )
}

impl LumaChanges {
    /// Looks at the luma samples for an area of a color plane, whose place is in units of 4
    /// samples of that plane. `end` is where the luma samples end.
    pub fn update<T: Sample>(
        &mut self,
        luma: &Grid<T>,
        (row, column): (usize, usize),
        size: TxSize,
        (shift_x, shift_y): (usize, usize),
        end: (usize, usize),
    ) {
        (self.width, self.height) = (size.width(), size.height());
        let (width, height) = (self.width, self.height);
        let count = |start: usize, end: usize, shift: usize, limit: usize| {
            (end >> shift).saturating_sub(start * 4).clamp(1, limit)
        };
        let (rows, columns) =
            (count(row, end.0, shift_y, height), count(column, end.1, shift_x, width));
        if (rows, columns) == (height, width) && shift_x == shift_y {
            let first = luma.tail((row * 4) << shift_y, (column * 4) << shift_x);
            let (samples, output) = ((first, luma.stride()), &mut self.values[..width * height]);
            find_changes(samples, shift_x > 0, (width, height), output);
            return;
        }
        let mut sum = 0;
        for y in 0..rows {
            let luma_row = |y: usize| {
                let start = (column * 4) << shift_x;
                luma.row(y, start..start + (columns << shift_x))
            };
            let first = (row * 4 + y) << shift_y;
            let (upper, lower) = (luma_row(first), luma_row(first + shift_y));
            let output = &mut self.values[y * width..][..width];
            // Samples count twice where there is only one row or column of them.
            if shift_x > 0 {
                let pairs = upper.chunks_exact(2).zip(lower.chunks_exact(2));
                for (value, (upper, lower)) in output.iter_mut().zip(pairs) {
                    let samples = [upper[0], upper[1], lower[0], lower[1]].map(T::to_i16);
                    *value = samples.iter().sum::<i16>() << 1;
                }
            } else {
                for (value, (upper, lower)) in output.iter_mut().zip(upper.iter().zip(lower)) {
                    *value = (upper.to_i16() + lower.to_i16()) << 2;
                }
            }
            // Behind the end, the last one is repeated.
            let last = output[columns - 1];
            output[columns..].fill(last);
            sum += output.iter().map(|&value| i32::from(value)).sum::<i32>();
        }
        for y in rows..height {
            self.values.copy_within((rows - 1) * width..rows * width, y * width);
        }
        if rows < height {
            let last = &self.values[(rows - 1) * width..rows * width];
            sum += last.iter().map(|&value| i32::from(value)).sum::<i32>() * (height - rows) as i32;
        }
        let area_log2 = size.width_log2() + size.height_log2();
        let average = ((sum + (1 << area_log2 >> 1)) >> area_log2) as i16;
        self.values[..width * height].iter_mut().for_each(|value| *value -= average);
    }

    /// The differences row after row, in units of 1/8.
    pub fn values(&self) -> &[i16] {
        &self.values[..self.width * self.height]
    }

    /// Changes color samples by `alpha` / 8 times the difference.
    pub fn add<T: Sample>(&self, alpha: i8, output: &mut [T], stride: usize, bit_depth: u8) {
        add_changes((self.values(), self.width), alpha, output, stride, bit_depth);
    }
}

dispatch! {
    /// Finds out by how much samples differ from their average, in units of 1/8. The planes have the
    /// same size, or `is_half` is set for color planes with half the width and height of luma.
    fn find_changes[T: Sample](
        samples: (&[T], usize), is_half: bool, size: (usize, usize), output: &mut [i16],
    ) = find_in_any_width;

    /// Adds `alpha` / 64 times the values to samples. The number after them is their width.
    fn add_changes[T: Sample](
        values: (&[i16], usize), alpha: i8, output: &mut [T], stride: usize, bit_depth: u8,
    ) = add_any_width;
}

#[inline(always)]
fn find_in_any_width<S: Simd, T: Sample>(
    simd: S,
    samples: (&[T], usize),
    is_half: bool,
    (width, height): (usize, usize),
    output: &mut [i16],
) {
    let (eight, size) = (simd.eight(), (width, height));
    let sum = match (is_half, width) {
        (true, 4) => load_squares::<_, 4>(samples, output),
        (true, 8) => load_squares::<_, 8>(samples, output),
        // Luma has at most 32 columns.
        (true, _) => load_squares::<_, 16>(samples, output),
        (false, 4) => load_columns::<_, T, 4>(eight, samples, size, output),
        (false, 8) => load_columns::<_, T, 8>(eight, samples, size, output),
        (false, 32..) if S::LANES == 16 => load_columns::<_, T, 32>(simd, samples, size, output),
        (false, _) => load_columns::<_, T, 16>(eight, samples, size, output),
    };
    let count = (width * height) as i32;
    let average = eight.shorts(((sum + count / 2) / count) as i16);
    // The smallest areas have 16 samples.
    for values in output.chunks_exact_mut(16) {
        (eight.load_shorts::<_, 16>(values) - average).store::<_, 16>(values);
    }
}

/// Puts samples into the output in units of 1/8, for `W` columns at a time. Returns the sum of all
/// of them.
#[inline(always)]
fn load_columns<S: Simd, T: Sample, const W: usize>(
    simd: S,
    (samples, stride): (&[T], usize),
    (width, height): (usize, usize),
    output: &mut [i16],
) -> i32 {
    let mut sum = simd.ints(0);
    for x in (0..width).step_by(W) {
        let samples = Rows::<_, W>::new((&samples[x..], stride), height);
        let mut output = RowsMut::<_, W>::new((&mut output[x..], width), height);
        let mut add = |samples: S::Shorts| {
            sum = sum + samples.multiply_pairs(simd.shorts(1));
            samples.multiply(simd.shorts(8))
        };
        if W < 16 {
            for y in (0..height).step_by(16 / W) {
                add(simd.load_rows(samples, y)).store_rows(&mut output, y);
            }
        } else {
            for y in 0..height {
                add(simd.load_shorts::<_, W>(samples.row(y))).store::<_, W>(output.row(y));
            }
        }
    }
    8 * sum.sum()
}

/// The same for the average of two samples in two rows each. The output has `W` columns.
#[inline(always)]
fn load_squares<T: Sample, const W: usize>(
    (samples, stride): (&[T], usize),
    output: &mut [i16],
) -> i32 {
    let mut sum = 0;
    for (y, output) in output.as_chunks_mut::<W>().0.iter_mut().enumerate() {
        let row = |y: usize| samples[y * stride..].as_chunks::<2>().0.first_chunk::<W>();
        let (Some(upper), Some(lower)) = (row(2 * y), row(2 * y + 1)) else {
            unreachable!("luma has twice as many rows and columns");
        };
        for x in 0..W {
            let ([a, b], [c, d]) = (upper[x], lower[x]);
            output[x] = (a.to_i16() + b.to_i16() + c.to_i16() + d.to_i16()) << 1;
        }
        for value in output {
            sum += i32::from(*value);
        }
    }
    sum
}

#[inline(always)]
fn add_any_width<S: Simd, T: Sample>(
    simd: S,
    values: (&[i16], usize),
    alpha: i8,
    output: &mut [T],
    stride: usize,
    bit_depth: u8,
) {
    match values.1 {
        4 => add_columns::<_, T, 4>(simd.eight(), values, alpha, output, stride, bit_depth),
        8 => add_columns::<_, T, 8>(simd.eight(), values, alpha, output, stride, bit_depth),
        32.. if S::LANES == 16 => {
            add_columns::<_, T, 32>(simd, values, alpha, output, stride, bit_depth);
        }
        _ => add_columns::<_, T, 16>(simd.eight(), values, alpha, output, stride, bit_depth),
    }
}

/// Changes `W` columns at a time.
#[inline(always)]
fn add_columns<S: Simd, T: Sample, const W: usize>(
    simd: S,
    (values, width): (&[i16], usize),
    alpha: i8,
    output: &mut [T],
    stride: usize,
    bit_depth: u8,
) {
    let max = (1 << bit_depth) - 1;
    let height = values.len() / width;
    let factor = simd.shorts(i16::from(alpha.unsigned_abs()) << 9);
    let sign = simd.shorts(alpha.signum().into());
    let change = |samples: S::Shorts, values: S::Shorts| {
        // Rounded to the nearest number, and away from zero in the middle
        let change = values.abs().multiply_high(factor).negate_with(values).negate_with(sign);
        (samples + change).clamp(0, max)
    };
    for x in (0..width).step_by(W) {
        let values = Rows::<_, W>::new((&values[x..], width), height);
        let mut output = RowsMut::<_, W>::new((&mut output[x..], stride), height);
        if W < 16 {
            for y in (0..height).step_by(16 / W) {
                let samples = simd.load_rows(output.as_rows(), y);
                change(samples, simd.load_rows(values, y)).store_rows(&mut output, y);
            }
        } else {
            for y in 0..height {
                let samples = simd.load_shorts::<_, W>(output.row(y));
                let values = simd.load_shorts::<_, W>(values.row(y));
                change(samples, values).store::<_, W>(output.row(y));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::tests::Random;
    use crate::simd::with_all_vectors;

    /// Luma samples have up to 12 bits, and `alpha` is at most 16.
    #[test]
    fn vectors_give_the_same_samples() {
        let mut random = Random::new(1);
        for (bit_depth, is_half) in [(8, false), (10, false), (12, false), (8, true), (12, true)] {
            for size in [(4, 4), (4, 16), (8, 4), (16, 8), (16, 16), (32, 32)] {
                if is_half && size.0 == 32 {
                    continue;
                }
                let count = size.0 * size.1;
                let mut samples = |count: usize| -> Vec<u16> {
                    // Some of them have the lowest and the highest possible values.
                    let max = (1 << bit_depth) - 1;
                    let sample = |value: usize| value.saturating_sub(100).min(max) as u16;
                    (0..count).map(|_| sample(random.below(max + 200))).collect()
                };
                let (luma, color) = (samples(count << (2 * usize::from(is_half))), samples(count));
                let value = |i: usize| match is_half {
                    false => 8 * i32::from(luma[i]),
                    true => {
                        let first = i / size.0 * size.0 * 4 + i % size.0 * 2;
                        let places = [first, first + 1, first + 2 * size.0, first + 2 * size.0 + 1];
                        places.map(|place| 2 * i32::from(luma[place])).iter().sum()
                    }
                };
                let average =
                    ((0..count).map(value).sum::<i32>() + count as i32 / 2) / count as i32;
                let changes: Vec<i32> = (0..count).map(|i| value(i) - average).collect();
                for alpha in [-16, -7, 1, 16] {
                    let change = |(&sample, &change): (&u16, &i32)| {
                        let product = change * i32::from(alpha);
                        let change = ((product.abs() + 32) >> 6) * product.signum();
                        (i32::from(sample) + change).clamp(0, (1 << bit_depth) - 1) as u16
                    };
                    let expected: Vec<u16> = color.iter().zip(&changes).map(change).collect();
                    let color = (&color[..], alpha, bit_depth);
                    with_all_vectors!(check((&luma, is_half), size, color, &expected));
                }
            }
        }
    }

    fn check<S: Simd>(
        simd: S,
        (luma, is_half): (&[u16], bool),
        size: (usize, usize),
        (color, alpha, bit_depth): (&[u16], i8, u8),
        expected: &[u16],
    ) {
        let mut values = vec![0; color.len()];
        let stride = size.0 << usize::from(is_half);
        find_in_any_width(simd, (luma, stride), is_half, size, &mut values);
        let mut output = color.to_vec();
        add_any_width(simd, (&values, size.0), alpha, &mut output, size.0, bit_depth);
        assert_eq!(output, expected, "{size:?} with {alpha} and {bit_depth} bits");
    }
}
