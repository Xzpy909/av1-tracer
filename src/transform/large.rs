//! Transforms with 32-bit numbers, for the few blocks that need them, and for lossless blocks.

use super::numbers::{limit, round, Large};
use super::{Input, Length, Output, Pass};
use crate::sample::{AnySamples, Sample};
use crate::simd::{dispatch, Ints, Simd};
use std::ops::Range;

dispatch! {
    /// Transforms some rows of a block. The results are stored row after row.
    pub(super) fn transform_rows[const N: usize](
        length: Length<N>, pass: &Pass, input: &Input, numbers: Range<usize>, output: &mut [i32],
    ) = rows_of_any_height;

    /// Transforms the columns of a block, and adds the results to the samples.
    pub(super) fn transform_columns[const N: usize](
        length: Length<N>, pass: &Pass, input: &[i32], output: &mut Output,
    ) = columns_of_any_width;

    /// Transforms a lossless block of 4x4 samples, and adds the results to them.
    pub(super) fn transform_lossless(
        coefficients: &[i32], range: u32, output: &mut Output,
    ) = lossless;
}

#[inline(always)]
fn rows_of_any_height<S: Simd, const N: usize>(
    simd: S,
    _: Length<N>,
    pass: &Pass,
    input: &Input,
    numbers: Range<usize>,
    output: &mut [i32],
) {
    if uses_four::<S, N>(input.height) {
        rows::<_, N>(simd.four(), pass, input, numbers, output);
    } else {
        rows::<_, N>(simd.eight(), pass, input, numbers, output);
    }
}

/// Whether vectors have only 4 numbers for a block with `N` numbers in one direction, and as many as
/// given here in the other one. Larger vectors than those with 8 would save little time for the few
/// blocks that need this, and the program would be larger.
#[inline(always)]
fn uses_four<S: Simd, const N: usize>(other: usize) -> bool {
    let has_eight = !S::IS_PORTABLE && !S::Eight::IS_TWICE;
    !has_eight || N == 4 || (N <= 16 && other == 4)
}

/// Only the first half of 64 numbers can be other than zero. This can also be so in smaller blocks, but
/// then it is not worth more code.
#[inline(always)]
fn part<const N: usize>() -> usize {
    if N == 64 {
        2
    } else {
        1
    }
}

/// Transforms as many rows at a time as there are numbers in a vector.
#[inline(always)]
fn rows<S: Simd, const N: usize>(
    simd: S,
    pass: &Pass,
    input: &Input,
    numbers: Range<usize>,
    output: &mut [i32],
) {
    let zero = Large(simd.ints(0));
    for y in numbers.step_by(S::LANES) {
        let mut values = [zero; N];
        let columns = input.columns.chunks_exact(input.height).take(pass.filled);
        for (value, column) in values.iter_mut().zip(columns) {
            *value = Large(simd.load_ints(&column[y..]));
            if input.scale {
                *value = Large(round(value.0 * 2896, 12));
            }
        }
        pass.kernel.apply::<_, N>(part::<N>(), &mut values, zero, pass.range);
        for (i, values) in values.chunks_exact(S::LANES).enumerate() {
            let mut columns = [zero.0; 8];
            let columns = &mut columns[..S::LANES];
            for (column, value) in columns.iter_mut().zip(values) {
                *column = limit(round(value.0, pass.shift), pass.result_range);
            }
            Ints::transpose(columns);
            for (row, values) in columns.iter().enumerate() {
                values.store(&mut output[(y + row) * N + i * S::LANES..]);
            }
        }
    }
}

#[inline(always)]
fn columns_of_any_width<S: Simd, const N: usize>(
    simd: S,
    _: Length<N>,
    pass: &Pass,
    input: &[i32],
    output: &mut Output,
) {
    if uses_four::<S, N>(output.width) {
        columns::<_, N>(simd.four(), pass, input, output);
    } else {
        columns::<_, N>(simd.eight(), pass, input, output);
    }
}

/// Transforms as many columns at a time as there are numbers in a vector.
#[inline(always)]
fn columns<S: Simd, const N: usize>(simd: S, pass: &Pass, input: &[i32], output: &mut Output) {
    let zero = Large(simd.ints(0));
    for x in (0..output.width).step_by(S::LANES) {
        let mut values = [zero; N];
        // The other rows still have numbers of earlier blocks.
        let rows = input.chunks_exact(output.width).take(pass.filled);
        for (value, row) in values.iter_mut().zip(rows) {
            *value = Large(simd.load_ints(&row[x..]));
        }
        pass.kernel.apply::<_, N>(part::<N>(), &mut values, zero, pass.range);
        for (y, value) in values.iter().enumerate() {
            add_row::<S>(round(value.0, pass.shift), output, y * output.stride + x);
        }
    }
}

/// Adds numbers to the samples at a place.
#[inline(always)]
fn add_row<S: Simd>(values: S::Ints, output: &mut Output, start: usize) {
    match &mut output.samples {
        AnySamples::Bytes(samples) => {
            add_to_samples::<S, _>(values, &mut samples[start..], output.max)
        }
        AnySamples::Shorts(samples) => {
            add_to_samples::<S, _>(values, &mut samples[start..], output.max)
        }
    }
}

#[inline(always)]
fn add_to_samples<S: Simd, T: Sample>(values: S::Ints, samples: &mut [T], max: i16) {
    let mut differences = [0; 8];
    values.store_shorts(&mut differences);
    for (sample, &difference) in samples[..S::LANES].iter_mut().zip(&differences) {
        *sample = T::from_i16(sample.to_i16().saturating_add(difference).clamp(0, max));
    }
}

#[inline(always)]
fn lossless<S: Simd>(simd: S, coefficients: &[i32], range: u32, output: &mut Output) {
    let simd = simd.four();
    let mut values = [simd.ints(0); 4];
    for (value, column) in values.iter_mut().zip(coefficients.chunks_exact(4)) {
        *value = simd.load_ints(column).shift_right(2);
    }
    walsh_hadamard(&mut values);
    for value in &mut values {
        *value = limit(*value, range);
    }
    Ints::transpose(&mut values);
    walsh_hadamard(&mut values);
    for (y, value) in values.into_iter().enumerate() {
        add_row::<S::Four>(value, output, y * output.stride);
    }
}

#[inline(always)]
fn walsh_hadamard<I: Ints>(values: &mut [I; 4]) {
    let [mut a, mut c, mut d, mut b] = *values;
    a = a + c;
    d = d - b;
    let middle = (a - d).shift_right(1);
    b = middle - b;
    c = middle - c;
    *values = [a - b, b, c, d + c];
}
