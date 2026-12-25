//! Forward transforms: they turn differences from the predicted samples into coefficients.
//!
//! Each of them does the steps of the inverse transform from the last one to the first, and every
//! step backwards. The steps are only rotations, sums and differences, so this is easy.
//!
//! The numbers are floating point numbers, which are fast on all processors and exact enough.
//! Adding and multiplying them gives the same results everywhere.

use crate::block::TxSize;
use crate::transform::{Kernel, TxType, ADST_ORDER, ANGLES, COSINES};
use std::f32::consts::SQRT_2;

/// Transforms blocks, and has room for the results.
pub(super) struct ForwardTransform {
    size: TxSize,
    /// Which kernels have been used for the columns.
    done: [bool; 4],
    /// The results for each type, one after the other. The most are needed for 12 types with 16x16
    /// samples.
    coefficients: Box<[f32; 12 * 16 * 16]>,
    /// The same after only the columns have been transformed, for each kernel. The most are needed
    /// for 2 kernels with 32x32 samples, and for half of the coefficients of 64x64.
    between: Box<[f32; 2 * 32 * 32]>,
}

/// What the results have to be multiplied by, depending on the number of samples in the block. The
/// index is the base 2 logarithm of that, minus 4.
const SCALES: [f32; 9] =
    [4.0, 2.0 * SQRT_2, 2.0, SQRT_2, 1.0, 0.5 * SQRT_2, 0.5, 0.25 * SQRT_2, 0.25];

impl Default for ForwardTransform {
    fn default() -> Self {
        ForwardTransform {
            size: TxSize::T4x4,
            done: [false; 4],
            coefficients: Box::new([0.0; 12 * 16 * 16]),
            between: Box::new([0.0; 2 * 32 * 32]),
        }
    }
}

impl ForwardTransform {
    /// Prepares to transform another block.
    pub fn start(&mut self, size: TxSize) {
        self.size = size;
        self.done = [false; 4];
    }

    /// Transforms the differences of the block, which are given row after row, in a certain way.
    /// `number` is the place for the results, which are the coefficients. They come column after
    /// column, without those for high frequencies that AV1 does not store. The columns are as high
    /// as the block, but at most 32. The numbers are 8 times as large as those of a transform that
    /// keeps the sum of the squares.
    pub fn run(&mut self, kind: TxType, differences: &[i16], number: usize) -> &mut [f32] {
        let (width, height) = (self.size.width(), self.size.height());
        let coded_height = height.min(32);
        let length = width * coded_height;
        let coded_length = width.min(32) * coded_height;
        let (columns, rows) = kind.kernels();
        // Several types share the same transform of the columns.
        let slot = match columns {
            Kernel::Dct => 0,
            Kernel::Identity => 1,
            Kernel::Adst => 2,
            Kernel::FlipAdst | Kernel::WalshHadamard => 3,
        };
        let between = &mut self.between[slot * length..][..length];
        if !std::mem::replace(&mut self.done[slot], true) {
            transform_all_columns(columns, differences, (width, height), between);
        }
        let results = &mut self.coefficients[number * coded_length..][..coded_length];
        transform_all_rows(rows, between, (width, height), results);
        results
    }

    /// The results for the type with a certain number.
    pub fn results(&self, number: usize) -> &[f32] {
        let length = self.size.width().min(32) * self.size.height().min(32);
        &self.coefficients[number * length..][..length]
    }
}

fn transform_all_columns(
    kernel: Kernel,
    differences: &[i16],
    (width, height): (usize, usize),
    output: &mut [f32],
) {
    match (height, width) {
        (4, 4) => transform_columns::<4, 4>(kernel, differences, width, output),
        (8, 4) => transform_columns::<8, 4>(kernel, differences, width, output),
        (16, 4) => transform_columns::<16, 4>(kernel, differences, width, output),
        (4, _) => transform_columns::<4, 8>(kernel, differences, width, output),
        (8, _) => transform_columns::<8, 8>(kernel, differences, width, output),
        (16, _) => transform_columns::<16, 8>(kernel, differences, width, output),
        (32, _) => transform_columns::<32, 8>(kernel, differences, width, output),
        _ => transform_columns::<64, 8>(kernel, differences, width, output),
    }
}

fn transform_all_rows(
    kernel: Kernel,
    input: &[f32],
    (width, height): (usize, usize),
    output: &mut [f32],
) {
    let scale = SCALES[(width.ilog2() + height.ilog2()) as usize - 4];
    let height = height.min(32);
    match (width, height) {
        (4, 4) => transform_rows::<4, 4>(kernel, input, height, scale, output),
        (8, 4) => transform_rows::<8, 4>(kernel, input, height, scale, output),
        (16, 4) => transform_rows::<16, 4>(kernel, input, height, scale, output),
        (4, _) => transform_rows::<4, 8>(kernel, input, height, scale, output),
        (8, _) => transform_rows::<8, 8>(kernel, input, height, scale, output),
        (16, _) => transform_rows::<16, 8>(kernel, input, height, scale, output),
        (32, _) => transform_rows::<32, 8>(kernel, input, height, scale, output),
        _ => transform_rows::<64, 8>(kernel, input, height, scale, output),
    }
}

/// Transforms all columns, `L` at a time. The results are stored column after column.
fn transform_columns<const N: usize, const L: usize>(
    kernel: Kernel,
    input: &[i16],
    width: usize,
    output: &mut [f32],
) {
    let coded_height = N.min(32);
    for x in (0..width).step_by(L) {
        let mut values = [[0.0; L]; N];
        for (y, row) in input.chunks_exact(width).take(N).enumerate() {
            let y = if kernel == Kernel::FlipAdst { N - 1 - y } else { y };
            for (value, &difference) in values[y].iter_mut().zip(&row[x..x + L]) {
                *value = f32::from(difference);
            }
        }
        apply(kernel, &mut values);
        let columns = &mut output[x * coded_height..(x + L) * coded_height];
        for (y, values) in values[..coded_height].iter().enumerate() {
            for (column, &value) in columns.chunks_exact_mut(coded_height).zip(values) {
                column[y] = value;
            }
        }
    }
}

/// Transforms all rows, `L` at a time. The input and the results are stored column after column.
fn transform_rows<const N: usize, const L: usize>(
    kernel: Kernel,
    input: &[f32],
    height: usize,
    scale: f32,
    output: &mut [f32],
) {
    for y in (0..height).step_by(L) {
        let mut values = [[0.0; L]; N];
        for (x, column) in input.chunks_exact(height).take(N).enumerate() {
            let x = if kernel == Kernel::FlipAdst { N - 1 - x } else { x };
            values[x].copy_from_slice(&column[y..y + L]);
        }
        apply(kernel, &mut values);
        for (column, values) in output.chunks_exact_mut(height).zip(&values) {
            for (result, &value) in column[y..y + L].iter_mut().zip(values) {
                *result = value * scale;
            }
        }
    }
}

#[inline(always)]
fn apply<const N: usize, const L: usize>(kernel: Kernel, values: &mut [[f32; L]; N]) {
    match kernel {
        Kernel::Dct => dct(values),
        Kernel::Adst | Kernel::FlipAdst if N == 4 => adst4(values),
        Kernel::Adst | Kernel::FlipAdst => adst(values),
        Kernel::Identity => identity(values),
        // Lossless blocks have their own forward transform.
        Kernel::WalshHadamard => {}
    }
}

/// The cosine and sine for an angle from 0 to 128, where 128 is half a turn.
#[inline(always)]
fn cos_sin(angle: usize) -> (f32, f32) {
    let cosine = |angle: usize| f32::from(COSINES[angle]) / 4096.0;
    let cos = if angle <= 64 { cosine(angle) } else { -cosine(128 - angle) };
    (cos, cosine(angle.abs_diff(64)))
}

/// Rotates the point (`values[a]`, `values[b]`) back by an angle.
#[inline(always)]
fn rotate_back<const L: usize>(values: &mut [[f32; L]], a: usize, b: usize, angle: usize) {
    let (cos, sin) = cos_sin(angle);
    let (x, y) = (values[a], values[b]);
    for i in 0..L {
        values[a][i] = x[i] * cos + y[i] * sin;
        values[b][i] = y[i] * cos - x[i] * sin;
    }
}

/// Undoes a rotation after which the two results changed places.
#[inline(always)]
fn swap_and_rotate_back<const L: usize>(values: &mut [[f32; L]], a: usize, b: usize, angle: usize) {
    values.swap(a, b);
    rotate_back(values, a, b, angle);
}

/// Replaces `values[a]` with the sum and `values[b]` with the difference of both.
#[inline(always)]
fn butterfly<const L: usize>(values: &mut [[f32; L]], a: usize, b: usize) {
    let (x, y) = (values[a], values[b]);
    for i in 0..L {
        values[a][i] = x[i] + y[i];
        values[b][i] = x[i] - y[i];
    }
}

#[inline(always)]
fn dct<const N: usize, const L: usize>(values: &mut [[f32; L]; N]) {
    // Each step halves the size. The first half goes on as the transform of half the size.
    let mut half = N / 2;
    while half >= 4 {
        for i in 0..half {
            butterfly(values, i, 2 * half - 1 - i);
        }
        dct_second_half(&mut values[half..2 * half]);
        half /= 2;
    }
    // The transform for 4 values
    butterfly(values, 1, 2);
    butterfly(values, 0, 3);
    rotate_back(values, 2, 3, 48);
    swap_and_rotate_back(values, 0, 1, 32);
    let results = *values;
    for (i, value) in values.iter_mut().enumerate() {
        *value = results[i.reverse_bits() >> (usize::BITS - N.ilog2())];
    }
}

#[inline(always)]
fn dct_second_half<const L: usize>(values: &mut [[f32; L]]) {
    let size = values.len();
    let mut group = size / 2;
    while group >= 2 {
        // In each pair of groups, the values in the middle are rotated. Their partners are at the
        // same distance from the end.
        let pairs = size / (4 * group);
        for i in 0..size / 2 {
            let position = i % (2 * group);
            if position < group / 2 || position >= group + group / 2 {
                continue;
            }
            let angle = match pairs {
                0 => 32,
                _ if position < group => usize::from(ANGLES[pairs + i / (2 * group)]),
                _ => usize::from(ANGLES[pairs + i / (2 * group)]) + 64,
            };
            swap_and_rotate_back(values, size - 1 - i, i, angle);
        }
        for start in (group..size).step_by(2 * group) {
            for i in 0..group / 2 {
                butterfly(values, start + group - 1 - i, start + i);
            }
        }
        for start in (0..size).step_by(2 * group) {
            for i in 0..group / 2 {
                butterfly(values, start + i, start + group - 1 - i);
            }
        }
        group /= 2;
    }
    for i in 0..size / 2 {
        rotate_back(values, i, size - 1 - i, usize::from(ANGLES[size / 2 + i]));
    }
}

#[inline(always)]
fn adst4<const N: usize, const L: usize>(values: &mut [[f32; L]; N]) {
    const FACTORS: [f32; 4] = [1321.0 / 4096.0, 2482.0 / 4096.0, 3344.0 / 4096.0, 3803.0 / 4096.0];
    let [f1, f2, f3, f4] = FACTORS;
    for i in 0..L {
        let [a, b, c, d] = [0, 1, 2, 3].map(|j| values[j][i]);
        values[0][i] = a * f1 + b * f2 + c * f3 + d * f4;
        values[1][i] = (a + b - d) * f3;
        values[2][i] = a * f4 - b * f1 - c * f3 + d * f2;
        values[3][i] = a * f2 - b * f4 + c * f3 - d * f1;
    }
}

/// The ADST for 8 or 16 values.
#[inline(always)]
fn adst<const N: usize, const L: usize>(values: &mut [[f32; L]; N]) {
    if N != 8 && N != 16 {
        // There is no such transform.
        return;
    }
    let input = *values;
    for (i, (value, to)) in input.iter().zip(ADST_ORDER).enumerate() {
        values[to * N / 16] = if i % 2 == 1 { value.map(|v| -v) } else { *value };
    }
    for start in (0..N).step_by(4) {
        swap_and_rotate_back(values, start + 2, start + 3, 32);
        butterfly(values, start + 1, start + 3);
        butterfly(values, start, start + 2);
    }
    for start in (0..N).step_by(8) {
        swap_and_rotate_back(values, start + 7, start + 6, 16);
        swap_and_rotate_back(values, start + 4, start + 5, 48);
    }
    if N == 16 {
        for i in [0, 1, 2, 3, 8, 9, 10, 11] {
            butterfly(values, i, i + 4);
        }
        swap_and_rotate_back(values, 15, 14, 40);
        swap_and_rotate_back(values, 13, 12, 8);
        swap_and_rotate_back(values, 10, 11, 24);
        swap_and_rotate_back(values, 8, 9, 56);
    }
    for i in 0..N / 2 {
        butterfly(values, i, N / 2 + i);
    }
    for i in 0..N / 2 {
        swap_and_rotate_back(values, 2 * i, 2 * i + 1, 64 - 32 / N - i * 128 / N);
    }
    let results = *values;
    for (i, result) in results.into_iter().enumerate() {
        values[if i % 2 == 0 { N - 1 - i } else { i - 1 }] = result;
    }
}

/// Only scales the values.
#[inline(always)]
fn identity<const N: usize, const L: usize>(values: &mut [[f32; L]; N]) {
    let scale = match N {
        4 => SQRT_2,
        8 => 2.0,
        16 => 2.0 * SQRT_2,
        _ => 4.0,
    };
    values.iter_mut().flatten().for_each(|value| *value *= scale);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::tests::Random;
    use crate::transform::{Coefficients, Transform};
    use std::f64::consts::PI;

    /// Transforms each unit vector and compares the results with the exact ones.
    fn check<const N: usize>(kernel: Kernel, exact: impl Fn(usize, usize) -> f64) {
        for i in 0..N {
            let mut values = [[0.0; 4]; N];
            values[i] = [1000.0, -1.0, 0.0, 255.0];
            let input = values[i];
            apply(kernel, &mut values);
            for (k, row) in values.iter().enumerate() {
                for (&result, input) in row.iter().zip(input) {
                    let expected = f64::from(input) * exact(i, k);
                    let error = (f64::from(result) - expected).abs();
                    assert!(error < 1.0, "{kernel:?} {N}: {k} of {i}: {result}, {expected}");
                }
            }
        }
    }

    #[test]
    fn dct_matches_formula() {
        fn exact(n: usize) -> impl Fn(usize, usize) -> f64 {
            move |i, k| match k {
                0 => 0.5f64.sqrt(),
                _ => ((2 * i + 1) as f64 * k as f64 * PI / (2 * n) as f64).cos(),
            }
        }
        check::<4>(Kernel::Dct, exact(4));
        check::<8>(Kernel::Dct, exact(8));
        check::<16>(Kernel::Dct, exact(16));
        check::<32>(Kernel::Dct, exact(32));
        check::<64>(Kernel::Dct, exact(64));
    }

    #[test]
    fn adst_matches_formula() {
        fn exact(n: usize) -> impl Fn(usize, usize) -> f64 {
            move |i, k| ((2 * i + 1) as f64 * (2 * k + 1) as f64 * PI / (4 * n) as f64).sin()
        }
        check::<8>(Kernel::Adst, exact(8));
        check::<16>(Kernel::Adst, exact(16));
        check::<4>(Kernel::Adst, |i, k| {
            let scale = 8f64.sqrt() / 3.0;
            scale * ((i + 1) as f64 * (2 * k + 1) as f64 * PI / 9.0).sin()
        });
    }

    /// Without a quantizer, the decoder gets the same samples back.
    #[test]
    fn inverse_transform_undoes_it() {
        use TxType::*;
        let kinds = [
            DctDct,
            AdstDct,
            DctAdst,
            AdstAdst,
            FlipAdstDct,
            DctFlipAdst,
            FlipAdstFlipAdst,
            AdstFlipAdst,
            FlipAdstAdst,
            Identity,
            VDct,
            HDct,
            VAdst,
            HAdst,
            VFlipAdst,
            HFlipAdst,
        ];
        let mut random = Random::new(1);
        let mut forward = ForwardTransform::default();
        let sizes = (2..=6).flat_map(|width| (2..=6).map(move |height| (width, height)));
        for (width_log2, height_log2) in sizes.filter(|(w, h): &(usize, usize)| w.abs_diff(*h) <= 2)
        {
            let size = TxSize::from_log2(width_log2, height_log2);
            let (width, height) = (size.width(), size.height());
            // The largest transforms have only one type.
            let kinds = if width.max(height) == 64 { &kinds[..1] } else { &kinds };
            for &kind in kinds {
                let (columns, rows) = kind.kernels();
                let fits = |kernel, length| match kernel {
                    Kernel::Dct => true,
                    Kernel::Identity => length <= 32,
                    _ => length <= 16,
                };
                if !fits(columns, height) || !fits(rows, width) {
                    continue;
                }
                // The largest transforms only keep low frequencies, so their input is smooth.
                let has_noise = width.max(height) < 64;
                let differences: Vec<i16> = (0..width * height)
                    .map(|i| {
                        let (x, y) = ((i % width) as i32, (i / width) as i32);
                        let noise = if has_noise { random.below(400) as i32 - 200 } else { 0 };
                        (noise + 3 * x - 2 * y + 20) as i16
                    })
                    .collect();
                let mut coefficients = Coefficients::default();
                let shift = [0, 0, 0, 0, 0, 1, 1, 2, 2][width_log2 + height_log2 - 4];
                forward.start(size);
                let results = forward.run(kind, &differences, 0);
                for (value, result) in coefficients.values.iter_mut().zip(results) {
                    *value = (*result / (1 << shift) as f32).round() as i32;
                }
                let mut output = vec![512; width * height];
                let transform = Transform {
                    size,
                    kind,
                    lossless: false,
                    columns: width.min(32),
                    rows: height.min(32),
                    bit_depth: 10,
                };
                transform.add(&mut coefficients, &mut output, width);
                for (sample, difference) in output.into_iter().zip(differences) {
                    let error = i32::from(sample) - 512 - i32::from(difference);
                    assert!(error.abs() <= 1, "{size:?} {kind:?}: {sample} for {difference}");
                }
            }
        }
    }
}
