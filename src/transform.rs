//! Inverse transforms: they turn coefficients into differences from the predicted samples.
//!
//! Several rows or columns are transformed side by side, as many as there are numbers in a vector.
//! `N` is how many values each of them has.

use crate::block::TxSize;
use crate::sample::Sample;
use crate::simd::{dispatch, Aligned, Ints, Rows, RowsMut, Shorts, Simd};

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
    pub values: Box<Aligned<[i32; 32 * 32]>>,
    between: Box<Aligned<[i32; 64 * 32]>>,
    /// What to add to the samples, row after row.
    differences: Box<Aligned<[i16; 64 * 64]>>,
}

impl Default for Coefficients {
    fn default() -> Self {
        Coefficients {
            values: Box::new(Aligned([0; 32 * 32])),
            between: Box::new(Aligned([0; 64 * 32])),
            differences: Box::new(Aligned([0; 64 * 64])),
        }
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
}

impl Transform {
    /// Adds the transformed coefficients to the samples in `output`, and clears them.
    pub fn add<T: Sample>(&self, coefficients: &mut Coefficients, output: &mut [T], stride: usize) {
        let Coefficients { values, between, differences } = coefficients;
        let between = &mut between[..];
        let (width, height) = (self.size.width(), self.size.height());
        let coded_height = height.min(32);
        let column_range = (u32::from(self.bit_depth) + 6).max(16);
        if self.kind == TxType::DctDct && self.columns == 1 && self.rows == 1 && !self.lossless {
            let value = self.constant(values[0], column_range);
            values[0] = 0;
            add_constant(value, output, stride, (width, height), self.bit_depth);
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
        };
        let input = Input {
            columns: &mut values[..self.columns * coded_height],
            height: coded_height,
            rows: self.rows,
            scale: self.size.width_log2().abs_diff(self.size.height_log2()) == 1,
        };
        transform_rows(&pass, input, (width, height), column_range, between);
        let pass =
            Pass { kernel: columns, shift: if self.lossless { 0 } else { 4 }, range: column_range };
        let input = &between[..width * self.rows];
        let differences = &mut differences[..width * height];
        transform_columns(&pass, input, (width, height), differences);
        add_differences(differences, width, output, stride, self.bit_depth);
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

dispatch! {
    /// Transforms the rows of a block. The results are stored row after row.
    fn transform_rows(
        pass: &Pass, input: Input, size: (usize, usize), result_range: u32, output: &mut [i32],
    ) = rows_of_any_width;

    /// Transforms the columns of a block. The results are stored row after row.
    fn transform_columns(
        pass: &Pass, input: &[i32], size: (usize, usize), output: &mut [i16],
    ) = columns_of_any_height;

    /// Adds differences to the samples of a block.
    fn add_differences[T: Sample](
        differences: &[i16], width: usize, output: &mut [T], stride: usize, bit_depth: u8,
    ) = add_any_width;

    /// Adds the same number to all samples of a block.
    fn add_constant[T: Sample](
        value: i32, output: &mut [T], stride: usize, size: (usize, usize), bit_depth: u8,
    ) = add_constant_with_vectors;
}

#[inline(always)]
fn rows_of_any_width<S: Simd>(
    simd: S,
    pass: &Pass,
    input: Input,
    (width, height): (usize, usize),
    result_range: u32,
    output: &mut [i32],
) {
    let (four, eight) = (simd.four(), simd.eight());
    match (width, height) {
        (4, _) => rows::<_, 4>(four, pass, input, result_range, output),
        (8, 4) => rows::<_, 8>(four, pass, input, result_range, output),
        (16, 4) => rows::<_, 16>(four, pass, input, result_range, output),
        (8, _) => rows::<_, 8>(eight, pass, input, result_range, output),
        (16, 8) => rows::<_, 16>(eight, pass, input, result_range, output),
        (32, 8) => rows::<_, 32>(eight, pass, input, result_range, output),
        (16, _) => rows::<_, 16>(simd, pass, input, result_range, output),
        (32, _) => rows::<_, 32>(simd, pass, input, result_range, output),
        _ => rows::<_, 64>(simd, pass, input, result_range, output),
    }
}

#[inline(always)]
fn columns_of_any_height<S: Simd>(
    simd: S,
    pass: &Pass,
    input: &[i32],
    (width, height): (usize, usize),
    output: &mut [i16],
) {
    let (four, eight) = (simd.four(), simd.eight());
    match (height, width) {
        (4, 4) => columns::<_, 4>(four, pass, input, width, output),
        (4, _) => columns::<_, 4>(eight, pass, input, width, output),
        (8, 4) => columns::<_, 8>(four, pass, input, width, output),
        (16, 4) => columns::<_, 16>(four, pass, input, width, output),
        (8, 8) => columns::<_, 8>(eight, pass, input, width, output),
        (16, 8) => columns::<_, 16>(eight, pass, input, width, output),
        (32, 8) => columns::<_, 32>(eight, pass, input, width, output),
        (8, _) => columns::<_, 8>(simd, pass, input, width, output),
        (16, _) => columns::<_, 16>(simd, pass, input, width, output),
        (32, _) => columns::<_, 32>(simd, pass, input, width, output),
        _ => columns::<_, 64>(simd, pass, input, width, output),
    }
}

/// Transforms all rows that are not zero, as many at a time as there are numbers in a vector.
#[inline(always)]
fn rows<S: Simd, const N: usize>(
    simd: S,
    pass: &Pass,
    input: Input,
    result_range: u32,
    output: &mut [i32],
) {
    for y in (0..input.rows).step_by(S::LANES) {
        let mut values = [simd.ints(0); N];
        for (value, column) in values.iter_mut().zip(input.columns.chunks_exact(input.height)) {
            *value = simd.load_ints(&column[y..]);
            if input.scale {
                *value = round_all(*value * 2896, 12);
            }
        }
        pass.kernel.apply(&mut values, pass.range, 2);
        let mut results = values;
        for (x, value) in values.into_iter().enumerate() {
            let x = if pass.kernel == Kernel::FlipAdst { N - 1 - x } else { x };
            results[x] = clamp_all(round_all(value, pass.shift), result_range);
        }
        for (i, columns) in results.chunks_exact_mut(S::LANES).enumerate() {
            Ints::transpose(columns);
            for (row, values) in columns.iter().enumerate() {
                values.store(&mut output[(y + row) * N + i * S::LANES..]);
            }
        }
    }
    input.columns.fill(0);
}

/// Transforms all columns, as many at a time as there are numbers in a vector.
#[inline(always)]
fn columns<S: Simd, const N: usize>(
    simd: S,
    pass: &Pass,
    input: &[i32],
    width: usize,
    output: &mut [i16],
) {
    for x in (0..width).step_by(S::LANES) {
        let mut values = [simd.ints(0); N];
        for (value, row) in values.iter_mut().zip(input.chunks_exact(width)) {
            *value = simd.load_ints(&row[x..]);
        }
        pass.kernel.apply(&mut values, pass.range, 0);
        for (y, &value) in values.iter().enumerate() {
            let y = if pass.kernel == Kernel::FlipAdst { N - 1 - y } else { y };
            round_all(value, pass.shift).store_shorts(&mut output[y * width + x..]);
        }
    }
}

#[inline(always)]
fn add_any_width<S: Simd, T: Sample>(
    simd: S,
    differences: &[i16],
    width: usize,
    output: &mut [T],
    stride: usize,
    bit_depth: u8,
) {
    let block = (differences, width);
    match width {
        4 => add_columns::<_, T, 4>(simd.eight(), block, output, stride, bit_depth),
        8 => add_columns::<_, T, 8>(simd.eight(), block, output, stride, bit_depth),
        32.. if S::LANES == 16 => add_columns::<_, T, 32>(simd, block, output, stride, bit_depth),
        _ => add_columns::<_, T, 16>(simd.eight(), block, output, stride, bit_depth),
    }
}

/// Adds the differences for `W` columns at a time.
#[inline(always)]
fn add_columns<S: Simd, T: Sample, const W: usize>(
    simd: S,
    (differences, width): (&[i16], usize),
    output: &mut [T],
    stride: usize,
    bit_depth: u8,
) {
    let max = (1 << bit_depth) - 1;
    let height = differences.len() / width;
    for x in (0..width).step_by(W) {
        let differences = Rows::<_, W>::new((&differences[x..], width), height);
        let mut output = RowsMut::<_, W>::new((&mut output[x..], stride), height);
        if W < 16 {
            for y in (0..height).step_by(16 / W) {
                let differences = simd.load_rows(differences, y).clamp(-max, max);
                let sum = simd.load_rows(output.as_rows(), y) + differences;
                sum.clamp(0, max).store_rows(&mut output, y);
            }
            continue;
        }
        for y in 0..height {
            let differences = simd.load_shorts::<_, W>(differences.row(y)).clamp(-max, max);
            let sum = simd.load_shorts::<_, W>(output.row(y)) + differences;
            sum.clamp(0, max).store::<_, W>(output.row(y));
        }
    }
}

#[inline(always)]
fn add_constant_with_vectors<S: Simd, T: Sample>(
    simd: S,
    value: i32,
    output: &mut [T],
    stride: usize,
    (width, height): (usize, usize),
    bit_depth: u8,
) {
    // Vectors are only here for their instructions, which the compiler uses for this loop.
    let _ = simd;
    let max = (1 << bit_depth) - 1;
    let value = value.clamp(-max, max) as i16;
    for row in output.chunks_mut(stride).take(height) {
        for sample in &mut row[..width] {
            *sample = T::from_i16((sample.to_i16() + value).clamp(0, max as i16));
        }
    }
}

/// Divides by a power of two.
#[inline(always)]
fn round_all<I: Ints>(values: I, shift: u32) -> I {
    values.offset((1 << shift) >> 1).shift_right(shift)
}

/// Keeps values within some bits, sign included.
#[inline(always)]
fn clamp_all<I: Ints>(values: I, bits: u32) -> I {
    values.clamp(-1 << (bits - 1), (1 << (bits - 1)) - 1)
}

impl Kernel {
    #[inline(always)]
    fn apply<I: Ints, const N: usize>(self, values: &mut [I; N], range: u32, lossless_shift: u32) {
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
fn rotate<I: Ints>(values: &mut [I], a: usize, b: usize, angle: usize) {
    (values[a], values[b]) = rotated(values[a], values[b], angle);
}

/// Like `rotate`, but the two results change places.
#[inline(always)]
fn rotate_and_swap<I: Ints>(values: &mut [I], a: usize, b: usize, angle: usize) {
    (values[b], values[a]) = rotated(values[a], values[b], angle);
}

#[inline(always)]
fn rotated<I: Ints>(x: I, y: I, angle: usize) -> (I, I) {
    let (cos, sin) = cos_sin(angle);
    (round_all(x * cos - y * sin, 12), round_all(x * sin + y * cos, 12))
}

/// Replaces `values[a]` with the sum and `values[b]` with the difference of both.
#[inline(always)]
fn butterfly<I: Ints>(values: &mut [I], a: usize, b: usize, range: u32) {
    let (x, y) = (values[a], values[b]);
    values[a] = clamp_all(x + y, range);
    values[b] = clamp_all(x - y, range);
}

/// The angles used by the DCT, for 1, 2, 4, 8 and 16 rotations. The ones for `n` rotations start
/// at index `n`.
pub(crate) const ANGLES: [u8; 32] = [
    0, 48, 56, 24, 60, 28, 44, 12, 62, 30, 46, 14, 54, 22, 38, 6, 63, 31, 47, 15, 55, 23, 39, 7,
    59, 27, 43, 11, 51, 19, 35, 3,
];

#[inline(always)]
fn dct<I: Ints, const N: usize>(values: &mut [I; N], range: u32) {
    // The bits of the indices are in reverse order.
    let input = *values;
    for (value, &from) in values.iter_mut().zip(&const { reversed_bits::<N>() }) {
        *value = input[usize::from(from)];
    }
    // The transform for 4 values
    rotate_and_swap(values, 0, 1, 32);
    rotate(values, 2, 3, 48);
    butterfly(values, 0, 3, range);
    butterfly(values, 1, 2, range);
    // Each step doubles the size. The sizes are constants, so that the compiler can work out all
    // indices and angles.
    if N >= 8 {
        double_dct::<I, 4>(values, range);
    }
    if N >= 16 {
        double_dct::<I, 8>(values, range);
    }
    if N >= 32 {
        double_dct::<I, 16>(values, range);
    }
    if N == 64 {
        double_dct::<I, 32>(values, range);
    }
}

/// The numbers up to `N`, with their bits in reverse order.
pub(crate) const fn reversed_bits<const N: usize>() -> [u8; N] {
    let mut numbers = [0; N];
    let mut i = 0;
    while i < N {
        numbers[i] = (i.reverse_bits() >> (usize::BITS - N.ilog2())) as u8;
        i += 1;
    }
    numbers
}

/// Makes a DCT for twice as many values as `HALF`. The first half is the transform of half the
/// size.
#[inline(always)]
fn double_dct<I: Ints, const HALF: usize>(values: &mut [I], range: u32) {
    let second = &mut values[HALF..2 * HALF];
    for i in 0..HALF / 2 {
        rotate(second, i, HALF - 1 - i, usize::from(ANGLES[HALF / 2 + i]));
    }
    mix_groups::<I, HALF, 2>(second, range);
    if HALF >= 8 {
        mix_groups::<I, HALF, 4>(second, range);
    }
    if HALF >= 16 {
        mix_groups::<I, HALF, 8>(second, range);
    }
    if HALF == 32 {
        mix_groups::<I, HALF, 16>(second, range);
    }
    for i in 0..HALF {
        butterfly(values, i, 2 * HALF - 1 - i, range);
    }
}

/// A step for the second half of a DCT, which consists of `SIZE` values in groups of `GROUP`.
#[inline(always)]
fn mix_groups<I: Ints, const SIZE: usize, const GROUP: usize>(values: &mut [I], range: u32) {
    for group in 0..SIZE / GROUP {
        let (first, last) = (group * GROUP, (group + 1) * GROUP - 1);
        for i in 0..GROUP / 2 {
            if group % 2 == 0 {
                butterfly(values, first + i, last - i, range);
            } else {
                butterfly(values, last - i, first + i, range);
            }
        }
    }
    // In each pair of groups, the values in the middle are rotated. Their partners are at the same
    // distance from the end.
    let pairs = SIZE / (4 * GROUP);
    for i in 0..SIZE / 2 {
        let position = i % (2 * GROUP);
        if position < GROUP / 2 || position >= GROUP + GROUP / 2 {
            continue;
        }
        let angle = match pairs {
            0 => 32,
            _ if position < GROUP => usize::from(ANGLES[pairs + i / (2 * GROUP)]),
            _ => usize::from(ANGLES[pairs + i / (2 * GROUP)]) + 64,
        };
        rotate_and_swap(values, SIZE - 1 - i, i, angle);
    }
}

#[inline(always)]
fn adst4<I: Ints, const N: usize>(values: &mut [I; N]) {
    let [a, b, c, d] = [values[0], values[1], values[2], values[3]];
    let first = a * 1321 + c * 3803 + d * 2482;
    let second = a * 2482 - c * 1321 - d * 3803;
    let third = b * 3344;
    values[0] = round_all(first + third, 12);
    values[1] = round_all(second + third, 12);
    values[2] = round_all((a - c + d) * 3344, 12);
    values[3] = round_all(first + second - third, 12);
}

/// Where the last step of the ADST for 16 values takes its results from.
pub(crate) const ADST_ORDER: [usize; 16] = [0, 8, 12, 4, 6, 14, 10, 2, 3, 11, 15, 7, 5, 13, 9, 1];

/// The ADST for 8 or 16 values.
#[inline(always)]
fn adst<I: Ints, const N: usize>(values: &mut [I; N], range: u32) {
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
            *value = -*value;
        }
    }
}

/// Only scales the values.
#[inline(always)]
fn identity<I: Ints, const N: usize>(values: &mut [I; N]) {
    for value in values {
        let v = *value;
        *value = match N {
            4 => v + round_all(v * 1697, 12),
            8 => v * 2,
            16 => v * 2 + round_all(v * 3394, 12),
            _ => v * 4,
        };
    }
}

#[inline(always)]
fn walsh_hadamard<I: Ints, const N: usize>(values: &mut [I; N], shift: u32) {
    let mut a = values[0].shift_right(shift);
    let mut c = values[1].shift_right(shift);
    let mut d = values[2].shift_right(shift);
    let mut b = values[3].shift_right(shift);
    a = a + c;
    d = d - b;
    let e = (a - d).shift_right(1);
    b = e - b;
    c = e - c;
    (values[0], values[1], values[2], values[3]) = (a - b, b, c, d + c);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simd::with_all_vectors;
    use std::f64::consts::PI;
    use std::marker::PhantomData;

    /// Transforms each basis vector and compares the results with the exact ones.
    fn check<const N: usize>(kernel: Kernel, exact: impl Fn(usize, usize) -> f64) {
        with_all_vectors!(check_with(PhantomData::<[(); N]>, kernel, &exact));
    }

    fn check_with<S: Simd, const N: usize>(
        simd: S,
        _: PhantomData<[(); N]>,
        kernel: Kernel,
        exact: &impl Fn(usize, usize) -> f64,
    ) {
        for k in 0..N {
            let mut values = [simd.ints(0); N];
            let input = [20000, -20000, 1000, 7].repeat(4);
            values[k] = simd.load_ints(&input);
            kernel.apply(&mut values, 18, 0);
            for (i, row) in values.iter().enumerate() {
                let mut results = vec![0; S::LANES];
                row.store(&mut results);
                for (result, &input) in results.iter().zip(&input) {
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
                        let mut output = vec![512u16; 64 * 64];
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
