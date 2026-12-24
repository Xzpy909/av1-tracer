//! Inverse transforms: they turn coefficients into differences from the predicted samples.
//!
//! Several rows or columns are transformed side by side. `L` is how many, and `N` is how many
//! values each of them has.

use crate::block::TxSize;

/// The transform type of a block. The first part of a name is for columns, the second for rows.
/// `V` and `H` types transform in one direction only.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum TxType {
    #[default]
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
}

/// The transform of a row or column.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kernel {
    Dct,
    Adst,
    /// An ADST whose results are in reverse order.
    FlipAdst,
    Identity,
    /// The transform for lossless blocks, which divides its input by 4 for rows.
    WalshHadamard,
}

impl TxType {
    /// The transforms for columns and for rows.
    pub fn kernels(self) -> (Kernel, Kernel) {
        use Kernel::*;
        match self {
            TxType::DctDct => (Dct, Dct),
            TxType::AdstDct => (Adst, Dct),
            TxType::DctAdst => (Dct, Adst),
            TxType::AdstAdst => (Adst, Adst),
            TxType::FlipAdstDct => (FlipAdst, Dct),
            TxType::DctFlipAdst => (Dct, FlipAdst),
            TxType::FlipAdstFlipAdst => (FlipAdst, FlipAdst),
            TxType::AdstFlipAdst => (Adst, FlipAdst),
            TxType::FlipAdstAdst => (FlipAdst, Adst),
            TxType::Identity => (Identity, Identity),
            TxType::VDct => (Dct, Identity),
            TxType::HDct => (Identity, Dct),
            TxType::VAdst => (Adst, Identity),
            TxType::HAdst => (Identity, Adst),
            TxType::VFlipAdst => (FlipAdst, Identity),
            TxType::HFlipAdst => (Identity, FlipAdst),
        }
    }
}

/// The coefficients of one block, and room for values between the two passes.
pub(crate) struct Coefficients {
    /// Column after column. Only the first 32 rows and columns can have coefficients.
    pub values: Box<[i32; 32 * 32]>,
    between: Box<[i32; 64 * 32]>,
}

impl Default for Coefficients {
    fn default() -> Self {
        Coefficients { values: Box::new([0; 32 * 32]), between: Box::new([0; 64 * 32]) }
    }
}

/// How to transform a block.
pub(crate) struct Transform {
    pub size: TxSize,
    pub kind: TxType,
    pub lossless: bool,
    /// Only the first columns and rows, as many as given here, have coefficients.
    pub columns: usize,
    pub rows: usize,
    pub bit_depth: u8,
}

/// One pass over all rows or columns.
struct Pass {
    kernel: Kernel,
    /// Results are divided by a power of two.
    shift: u32,
    /// Values are kept within this many bits, sign included.
    range: u32,
    bit_depth: u8,
}

impl Transform {
    /// Adds the transformed coefficients to the samples in `output`, and clears them.
    pub fn add(&self, coefficients: &mut Coefficients, output: &mut [u16], stride: usize) {
        let Coefficients { values, between } = coefficients;
        let between = &mut between[..];
        let (width, height) = (self.size.width(), self.size.height());
        let coded_height = height.min(32);
        let column_range = (u32::from(self.bit_depth) + 6).max(16);
        if self.kind == TxType::DctDct && self.columns == 1 && self.rows == 1 && !self.lossless {
            let value = self.constant(values[0], column_range);
            values[0] = 0;
            add_constant(value, output, stride, width, height, self.bit_depth);
            return;
        }
        let (columns, rows) = if self.lossless {
            (Kernel::WalshHadamard, Kernel::WalshHadamard)
        } else {
            self.kind.kernels()
        };
        let pass = Pass {
            kernel: rows,
            shift: if self.lossless { 0 } else { row_shift(self.size) },
            range: u32::from(self.bit_depth) + 8,
            bit_depth: self.bit_depth,
        };
        let input = Input {
            columns: &mut values[..self.columns * coded_height],
            height: coded_height,
            rows: self.rows,
            scale: self.size.width_log2().abs_diff(self.size.height_log2()) == 1,
        };
        match (width, height) {
            (4, 4) => transform_rows::<4, 4>(&pass, input, column_range, between),
            (8, 4) => transform_rows::<8, 4>(&pass, input, column_range, between),
            (16, 4) => transform_rows::<16, 4>(&pass, input, column_range, between),
            (4, _) => transform_rows::<4, 8>(&pass, input, column_range, between),
            (8, _) => transform_rows::<8, 8>(&pass, input, column_range, between),
            (16, _) => transform_rows::<16, 8>(&pass, input, column_range, between),
            (32, _) => transform_rows::<32, 8>(&pass, input, column_range, between),
            _ => transform_rows::<64, 8>(&pass, input, column_range, between),
        }
        let pass = Pass {
            kernel: columns,
            shift: if self.lossless { 0 } else { 4 },
            range: column_range,
            bit_depth: self.bit_depth,
        };
        let input = &between[..width * self.rows];
        match (height, width) {
            (4, 4) => transform_columns::<4, 4>(&pass, input, width, output, stride),
            (8, 4) => transform_columns::<8, 4>(&pass, input, width, output, stride),
            (16, 4) => transform_columns::<16, 4>(&pass, input, width, output, stride),
            (4, _) => transform_columns::<4, 8>(&pass, input, width, output, stride),
            (8, _) => transform_columns::<8, 8>(&pass, input, width, output, stride),
            (16, _) => transform_columns::<16, 8>(&pass, input, width, output, stride),
            (32, _) => transform_columns::<32, 8>(&pass, input, width, output, stride),
            _ => transform_columns::<64, 8>(&pass, input, width, output, stride),
        }
    }

    /// If only the first coefficient is there, all differences are the same.
    fn constant(&self, coefficient: i32, column_range: u32) -> i32 {
        let scale = |value: i32| round(value.wrapping_mul(2896), 12);
        let mut value = coefficient;
        if self.size.width_log2().abs_diff(self.size.height_log2()) == 1 {
            value = scale(value);
        }
        value = clamp_bits(round(scale(value), row_shift(self.size)), column_range);
        round(scale(value), 4)
    }
}

fn add_constant(
    value: i32,
    output: &mut [u16],
    stride: usize,
    width: usize,
    height: usize,
    bit_depth: u8,
) {
    let max = (1 << bit_depth) - 1;
    for row in output.chunks_mut(stride).take(height) {
        for sample in &mut row[..width] {
            *sample = (i32::from(*sample) + value).clamp(0, max) as u16;
        }
    }
}

/// How much results are scaled down after the rows.
fn row_shift(size: TxSize) -> u32 {
    [0, 0, 1, 1, 2, 1, 2, 1, 2][size.width_log2() + size.height_log2() - 4]
}

fn round(value: i32, shift: u32) -> i32 {
    value.wrapping_add((1 << shift) >> 1) >> shift
}

fn clamp_bits(value: i32, bits: u32) -> i32 {
    value.clamp(-1 << (bits - 1), (1 << (bits - 1)) - 1)
}

struct Input<'a> {
    columns: &'a mut [i32],
    height: usize,
    rows: usize,
    /// Blocks whose sides differ by a factor of two are scaled by the square root of 1/2.
    scale: bool,
}

fn transform_rows<const N: usize, const L: usize>(
    pass: &Pass,
    input: Input,
    result_range: u32,
    output: &mut [i32],
) {
    for y in (0..input.rows).step_by(L) {
        let mut values = [[0; L]; N];
        for (value, column) in values.iter_mut().zip(input.columns.chunks_exact(input.height)) {
            value.copy_from_slice(&column[y..y + L]);
            if input.scale {
                for value in value {
                    *value = round(value.wrapping_mul(2896), 12);
                }
            }
        }
        pass.kernel.apply(&mut values, pass.range, 2);
        let rows = &mut output[y * N..(y + L) * N];
        for (x, values) in values.iter().enumerate() {
            let x = if pass.kernel == Kernel::FlipAdst { N - 1 - x } else { x };
            for (row, &value) in rows.chunks_exact_mut(N).zip(values) {
                row[x] = clamp_bits(round(value, pass.shift), result_range);
            }
        }
    }
    input.columns.fill(0);
}

fn transform_columns<const N: usize, const L: usize>(
    pass: &Pass,
    input: &[i32],
    width: usize,
    output: &mut [u16],
    stride: usize,
) {
    let max = (1 << pass.bit_depth) - 1;
    for x in (0..width).step_by(L) {
        let mut values = [[0; L]; N];
        for (value, row) in values.iter_mut().zip(input.chunks_exact(width)) {
            value.copy_from_slice(&row[x..x + L]);
        }
        pass.kernel.apply(&mut values, pass.range, 0);
        for (y, values) in values.iter().enumerate() {
            let y = if pass.kernel == Kernel::FlipAdst { N - 1 - y } else { y };
            let samples = &mut output[y * stride + x..][..L];
            for (sample, &value) in samples.iter_mut().zip(values) {
                let value = i32::from(*sample).wrapping_add(round(value, pass.shift));
                *sample = value.clamp(0, max) as u16;
            }
        }
    }
}

impl Kernel {
    #[inline(always)]
    fn apply<const N: usize, const L: usize>(
        self,
        values: &mut [[i32; L]; N],
        range: u32,
        lossless_shift: u32,
    ) {
        match self {
            Kernel::Dct => dct(values, range),
            Kernel::Adst | Kernel::FlipAdst if N == 4 => adst4(values),
            Kernel::Adst | Kernel::FlipAdst => adst(values, range),
            Kernel::Identity => identity(values),
            Kernel::WalshHadamard => walsh_hadamard(values, lossless_shift),
        }
    }
}

/// 4096 times the cosine of `i` / 128 half turns.
pub(crate) const COSINES: [i16; 65] = [
    4096, 4095, 4091, 4085, 4076, 4065, 4052, 4036, 4017, 3996, 3973, 3948, 3920, 3889, 3857, 3822,
    3784, 3745, 3703, 3659, 3612, 3564, 3513, 3461, 3406, 3349, 3290, 3229, 3166, 3102, 3035, 2967,
    2896, 2824, 2751, 2675, 2598, 2520, 2440, 2359, 2276, 2191, 2106, 2019, 1931, 1842, 1751, 1660,
    1567, 1474, 1380, 1285, 1189, 1092, 995, 897, 799, 700, 601, 501, 401, 301, 201, 101, 0,
];

/// The cosine and sine for an angle from 0 to 128.
#[inline(always)]
fn cos_sin(angle: usize) -> (i32, i32) {
    let sin = i32::from(COSINES[angle.abs_diff(64)]);
    let cos =
        if angle <= 64 { i32::from(COSINES[angle]) } else { -i32::from(COSINES[128 - angle]) };
    (cos, sin)
}

/// Rotates the point (`values[a]`, `values[b]`) by an angle.
#[inline(always)]
fn rotate<const L: usize>(values: &mut [[i32; L]], a: usize, b: usize, angle: usize) {
    let (cos, sin) = cos_sin(angle);
    let (x, y) = (values[a], values[b]);
    let (mut rotated_x, mut rotated_y) = ([0; L], [0; L]);
    for i in 0..L {
        rotated_x[i] = round(x[i].wrapping_mul(cos).wrapping_sub(y[i].wrapping_mul(sin)), 12);
        rotated_y[i] = round(x[i].wrapping_mul(sin).wrapping_add(y[i].wrapping_mul(cos)), 12);
    }
    values[a] = rotated_x;
    values[b] = rotated_y;
}

/// Like `rotate`, but the two results change places.
#[inline(always)]
fn rotate_and_swap<const L: usize>(values: &mut [[i32; L]], a: usize, b: usize, angle: usize) {
    rotate(values, a, b, angle);
    values.swap(a, b);
}

/// Replaces `values[a]` with the sum and `values[b]` with the difference of both.
#[inline(always)]
fn butterfly<const L: usize>(values: &mut [[i32; L]], a: usize, b: usize, range: u32) {
    let (x, y) = (values[a], values[b]);
    let (mut sum, mut difference) = ([0; L], [0; L]);
    for i in 0..L {
        sum[i] = clamp_bits(x[i].wrapping_add(y[i]), range);
        difference[i] = clamp_bits(x[i].wrapping_sub(y[i]), range);
    }
    values[a] = sum;
    values[b] = difference;
}

/// The angles used by the DCT, for 1, 2, 4, 8 and 16 rotations. The ones for `n` rotations start
/// at index `n`.
pub(crate) const ANGLES: [u8; 32] = [
    0, 48, 56, 24, 60, 28, 44, 12, 62, 30, 46, 14, 54, 22, 38, 6, 63, 31, 47, 15, 55, 23, 39, 7,
    59, 27, 43, 11, 51, 19, 35, 3,
];

#[inline(always)]
fn dct<const N: usize, const L: usize>(values: &mut [[i32; L]; N], range: u32) {
    let input = *values;
    for (i, value) in values.iter_mut().enumerate() {
        *value = input[i.reverse_bits() >> (usize::BITS - N.ilog2())];
    }
    // The transform for 4 values
    rotate_and_swap(values, 0, 1, 32);
    rotate(values, 2, 3, 48);
    butterfly(values, 0, 3, range);
    butterfly(values, 1, 2, range);
    // Each step doubles the size. The first half is the transform of half the size.
    let mut half = 4;
    while half < N {
        dct_second_half(&mut values[half..2 * half], range);
        for i in 0..half {
            butterfly(values, i, 2 * half - 1 - i, range);
        }
        half *= 2;
    }
}

#[inline(always)]
fn dct_second_half<const L: usize>(values: &mut [[i32; L]], range: u32) {
    let size = values.len();
    for i in 0..size / 2 {
        rotate(values, i, size - 1 - i, usize::from(ANGLES[size / 2 + i]));
    }
    let mut group = 2;
    while group < size {
        for start in (0..size).step_by(2 * group) {
            for i in 0..group / 2 {
                butterfly(values, start + i, start + group - 1 - i, range);
            }
        }
        for start in (group..size).step_by(2 * group) {
            for i in 0..group / 2 {
                butterfly(values, start + group - 1 - i, start + i, range);
            }
        }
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
            rotate_and_swap(values, size - 1 - i, i, angle);
        }
        group *= 2;
    }
}

#[inline(always)]
fn adst4<const N: usize, const L: usize>(values: &mut [[i32; L]; N]) {
    for i in 0..L {
        let [a, b, c, d] = [0, 1, 2, 3].map(|j| values[j][i]);
        let times = |value: i32, factor: i32| value.wrapping_mul(factor);
        let first = times(a, 1321).wrapping_add(times(c, 3803)).wrapping_add(times(d, 2482));
        let second = times(a, 2482).wrapping_sub(times(c, 1321)).wrapping_sub(times(d, 3803));
        let third = times(b, 3344);
        values[0][i] = round(first.wrapping_add(third), 12);
        values[1][i] = round(second.wrapping_add(third), 12);
        values[2][i] = round(times(a.wrapping_sub(c).wrapping_add(d), 3344), 12);
        values[3][i] = round(first.wrapping_add(second).wrapping_sub(third), 12);
    }
}

/// Where the last step of the ADST for 16 values takes its results from.
pub(crate) const ADST_ORDER: [usize; 16] = [0, 8, 12, 4, 6, 14, 10, 2, 3, 11, 15, 7, 5, 13, 9, 1];

/// The ADST for 8 or 16 values.
#[inline(always)]
fn adst<const N: usize, const L: usize>(values: &mut [[i32; L]; N], range: u32) {
    if N != 8 && N != 16 {
        // There is no such transform.
        return;
    }
    let input = *values;
    for (i, value) in values.iter_mut().enumerate() {
        *value = input[if i % 2 == 0 { N - 1 - i } else { i - 1 }];
    }
    for i in 0..N / 2 {
        rotate_and_swap(values, 2 * i, 2 * i + 1, 64 - 32 / N - i * 128 / N);
    }
    for i in 0..N / 2 {
        butterfly(values, i, N / 2 + i, range);
    }
    if N == 16 {
        rotate_and_swap(values, 8, 9, 56);
        rotate_and_swap(values, 10, 11, 24);
        rotate_and_swap(values, 13, 12, 8);
        rotate_and_swap(values, 15, 14, 40);
        for i in [0, 1, 2, 3, 8, 9, 10, 11] {
            butterfly(values, i, i + 4, range);
        }
    }
    for start in (0..N).step_by(8) {
        rotate_and_swap(values, start + 4, start + 5, 48);
        rotate_and_swap(values, start + 7, start + 6, 16);
    }
    for start in (0..N).step_by(4) {
        butterfly(values, start, start + 2, range);
        butterfly(values, start + 1, start + 3, range);
        rotate_and_swap(values, start + 2, start + 3, 32);
    }
    let input = *values;
    for (i, (value, from)) in values.iter_mut().zip(ADST_ORDER).enumerate() {
        *value = input[from * N / 16];
        if i % 2 == 1 {
            value.iter_mut().for_each(|v| *v = -*v);
        }
    }
}

/// Only scales the values.
#[inline(always)]
fn identity<const N: usize, const L: usize>(values: &mut [[i32; L]; N]) {
    for value in values.iter_mut().flatten() {
        let v = *value;
        *value = match N {
            4 => v.wrapping_add(round(v.wrapping_mul(1697), 12)),
            8 => v.wrapping_mul(2),
            16 => v.wrapping_mul(2).wrapping_add(round(v.wrapping_mul(3394), 12)),
            _ => v.wrapping_mul(4),
        };
    }
}

#[inline(always)]
fn walsh_hadamard<const N: usize, const L: usize>(values: &mut [[i32; L]; N], shift: u32) {
    for i in 0..L {
        let [mut a, mut c, mut d, mut b] = [0, 1, 2, 3].map(|j| values[j][i] >> shift);
        a = a.wrapping_add(c);
        d = d.wrapping_sub(b);
        let e = a.wrapping_sub(d) >> 1;
        b = e.wrapping_sub(b);
        c = e.wrapping_sub(c);
        a = a.wrapping_sub(b);
        d = d.wrapping_add(c);
        for (j, value) in [a, b, c, d].into_iter().enumerate() {
            values[j][i] = value;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    /// Transforms each basis vector and compares the results with the exact ones.
    fn check<const N: usize>(kernel: Kernel, exact: impl Fn(usize, usize) -> f64) {
        for k in 0..N {
            let mut values = [[0; 4]; N];
            values[k] = [20000, -20000, 1000, 7];
            let input = values[k];
            kernel.apply(&mut values, 18, 0);
            for (i, row) in values.iter().enumerate() {
                for (result, input) in row.iter().zip(input) {
                    let expected = f64::from(input) * exact(i, k);
                    let error = (f64::from(*result) - expected).abs();
                    assert!(error < 12.0, "{kernel:?} {N}: value {i} of {k}: {result}, {expected}");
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

    #[test]
    fn identity_scales() {
        fn exact(scale: f64) -> impl Fn(usize, usize) -> f64 {
            move |i, k| if i == k { scale } else { 0.0 }
        }
        check::<4>(Kernel::Identity, exact(2f64.sqrt()));
        check::<8>(Kernel::Identity, exact(2.0));
        check::<16>(Kernel::Identity, exact(8f64.sqrt()));
        check::<32>(Kernel::Identity, exact(4.0));
    }

    /// The shortcut for blocks with a single coefficient gives the same result as the transform.
    #[test]
    fn constant_blocks() {
        for width in 2..=6usize {
            for height in 2..=6usize {
                if width.abs_diff(height) > 2 {
                    continue;
                }
                let size = TxSize::from_log2(width, height);
                for value in [-30000, -513, -1, 1, 7, 300, 4097, 32767] {
                    let mut results = [1, 2].map(|columns| {
                        let mut coefficients = Coefficients::default();
                        coefficients.values[0] = value;
                        let mut output = vec![512; 64 * 64];
                        let transform = Transform {
                            size,
                            kind: TxType::DctDct,
                            lossless: false,
                            columns,
                            rows: 1,
                            bit_depth: 10,
                        };
                        transform.add(&mut coefficients, &mut output, 64);
                        assert!(coefficients.values.iter().all(|&v| v == 0));
                        output
                    });
                    let other = results[1].split_off(0);
                    assert!(results[0] == other, "{size:?} with {value}");
                }
            }
        }
    }
}
