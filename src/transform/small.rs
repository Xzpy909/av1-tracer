//! Transforms with 16-bit numbers, which are fast because many of them fit into a vector.
//!
//! No number in an 8-bit video may need more, and neither may those of the columns with 10 bits. The
//! rows can have larger ones then, but hardly ever do.

use super::kernels::scale;
use super::numbers::{Full, Small, Spread};
use super::{large, Input, Kernel, Length, Output, Pass, TxType};
use crate::sample::AnySamples;
use crate::simd::{dispatch, Rows, RowsMut, Simd};

dispatch! {
    /// Transforms the rows of a block, and clears the coefficients. The results are stored row after
    /// row. `large` has room for those of rows with larger numbers.
    pub(super) fn transform_rows[const N: usize](
        length: Length<N>, pass: &Pass, input: &mut Input, output: &mut [i16], large: &mut [i32],
    ) = rows_of_any_height;

    /// Transforms the columns of a block, and adds the results to the samples.
    pub(super) fn transform_columns[const N: usize](
        length: Length<N>, pass: &Pass, input: &[i16], output: &mut Output,
    ) = columns_of_any_width;

    /// Does both for the most common blocks: those with 4x4 or 8x8 samples and no other kernels than
    /// DCT and ADST. Otherwise, and if a number needs more than 16 bits, this returns false.
    pub(super) fn transform_square[const N: usize](
        length: Length<N>, kind: TxType, input: &mut [i32], output: &mut Output,
    ) -> bool = square_of_any_size;

    /// Adds the same number to all samples of a block.
    pub(super) fn add_constant(
        value: i16, height: usize, output: &mut Output,
    ) = add_constant_to_any_width;
}

#[inline(always)]
fn rows_of_any_height<S: Simd, const N: usize>(
    simd: S,
    _: Length<N>,
    pass: &Pass,
    input: &mut Input,
    output: &mut [i16],
    large: &mut [i32],
) {
    if S::IS_PORTABLE {
        // The compiler makes better code for the transforms with large numbers.
        return;
    }
    let (four, eight) = (simd.four(), simd.eight());
    match input.height.min(N) {
        4 if N <= 16 => rows::<Spread<_>, N, 4>(four, pass, input, output, large),
        _ if S::IS_TWICE => rows::<Full<_>, N, 8>(four, pass, input, output, large),
        8 if N >= 8 && N <= 32 => rows::<Spread<_>, N, 8>(eight, pass, input, output, large),
        _ if N >= 16 => rows::<Full<_>, N, 16>(eight, pass, input, output, large),
        _ => {}
    }
}

/// Transforms all rows that are needed, `L` at a time.
#[inline(always)]
fn rows<V: Small, const N: usize, const L: usize>(
    simd: V::Simd,
    pass: &Pass,
    input: &mut Input,
    output: &mut [i16],
    large: &mut [i32],
) {
    let (zero, part) = (V::repeat(simd, 0), pass.part(N));
    for y in (0..input.needed).step_by(L) {
        let output = &mut output[y * N..];
        if y >= input.rows {
            output[..L * N].fill(0);
            continue;
        }
        let (mut values, mut sum) = ([zero; N], zero);
        let columns = Rows::<_, L>::new((&input.columns[y..], input.height), N.min(32));
        for quarter in 0..4 {
            if quarter * part >= 4 {
                break;
            }
            for x in quarter * N / 4..(quarter + 1) * N / 4 {
                values[x] = V::load_ints(simd, columns.row(x));
                if input.limit < i16::MAX {
                    sum = sum.add_absolute(values[x]);
                }
            }
        }
        let is_small = input.limit == i16::MAX || sum.is_below(input.limit);
        if !is_small {
            large::transform_rows(Length::<N>, pass, input, y..y + L, large);
            for (value, &result) in output[..L * N].iter_mut().zip(&large[y * N..]) {
                *value = result as i16;
            }
        }
        let columns = (&mut input.columns[y..], input.height);
        let mut columns = RowsMut::<_, L>::new(columns, N.min(32));
        for x in 0..(N / part).min(32) {
            V::clear(simd, columns.row(x));
        }
        if !is_small {
            continue;
        }
        if input.scale {
            for value in &mut values {
                *value = value.scale(2896);
            }
        }
        pass.kernel.apply::<V, N>(part, &mut values, zero, pass.range);
        if pass.shift > 0 {
            for value in &mut values {
                *value = value.divide(pass.shift);
            }
        }
        for (x, values) in values.chunks_exact_mut(L).enumerate() {
            let values: &mut [V; L] = values.try_into().expect("there are so many");
            V::transpose(values);
            let mut output = RowsMut::<_, L>::new((&mut output[x * L..], N), L);
            for y in 0..L {
                values[y].store(output.row(y));
            }
        }
    }
}

#[inline(always)]
fn columns_of_any_width<S: Simd, const N: usize>(
    simd: S,
    _: Length<N>,
    pass: &Pass,
    input: &[i16],
    output: &mut Output,
) {
    if S::IS_PORTABLE {
        return;
    }
    let (four, eight) = (simd.four(), simd.eight());
    match output.width {
        4 if N <= 16 => columns::<Spread<_>, N, 4>(four, pass, input, output),
        _ if S::IS_TWICE => columns::<Full<_>, N, 8>(four, pass, input, output),
        8 if N <= 32 => columns::<Spread<_>, N, 8>(eight, pass, input, output),
        32.. if S::LANES == 16 && N >= 16 => columns::<Full<_>, N, 32>(simd, pass, input, output),
        _ => columns::<Full<_>, N, 16>(eight, pass, input, output),
    }
}

/// Transforms all columns, `L` at a time.
#[inline(always)]
fn columns<V: Small, const N: usize, const L: usize>(
    simd: V::Simd,
    pass: &Pass,
    input: &[i16],
    output: &mut Output,
) {
    let (zero, part) = (V::repeat(simd, 0), pass.part(N));
    for x in (0..output.width).step_by(L) {
        let (input, height) = (&input[x..], N.min(32));
        let rows = Rows::<_, L>::new((input, output.width), height);
        if pass.kernel == Kernel::Identity {
            // Rows with zeros stay as they are.
            for y in 0..pass.filled {
                let value = scale::<V, N>(V::load(simd, rows.row(y)), pass.range);
                add_rows::<V, L>(&[value.divide(4)], output, (x, y));
            }
            continue;
        }
        let mut values = [zero; N];
        for quarter in 0..4 {
            if quarter * part >= 4 {
                break;
            }
            for y in quarter * N / 4..(quarter + 1) * N / 4 {
                values[y] = V::load(simd, rows.row(y));
            }
        }
        pass.kernel.apply::<V, N>(part, &mut values, zero, pass.range);
        for value in &mut values {
            *value = value.divide(4);
        }
        add_rows::<V, L>(&values, output, (x, 0));
    }
}

/// Adds rows of numbers to the samples at a place.
#[inline(always)]
fn add_rows<V: Small, const L: usize>(values: &[V], output: &mut Output, (x, y): (usize, usize)) {
    let (start, stride) = (y * output.stride + x, output.stride);
    match &mut output.samples {
        AnySamples::Bytes(samples) => {
            let mut samples = RowsMut::<_, L>::new((&mut samples[start..], stride), values.len());
            for (y, value) in values.iter().enumerate() {
                value.add_to(samples.row(y), output.max);
            }
        }
        AnySamples::Shorts(samples) => {
            let mut samples = RowsMut::<_, L>::new((&mut samples[start..], stride), values.len());
            for (y, value) in values.iter().enumerate() {
                value.add_to(samples.row(y), output.max);
            }
        }
    }
}

#[inline(always)]
fn square_of_any_size<S: Simd, const N: usize>(
    simd: S,
    _: Length<N>,
    kind: TxType,
    input: &mut [i32],
    output: &mut Output,
) -> bool {
    match N {
        _ if S::IS_PORTABLE => false,
        4 => square::<Spread<_>, N>(simd.four(), kind, input, output),
        8 if S::IS_TWICE => square::<Full<_>, N>(simd.four(), kind, input, output),
        8 => square::<Spread<_>, N>(simd.eight(), kind, input, output),
        _ => false,
    }
}

/// Transforms a block with as many rows and columns as there are numbers in a vector. They stay in
/// registers, because all steps are known.
#[inline(always)]
fn square<V: Small, const N: usize>(
    simd: V::Simd,
    kind: TxType,
    input: &mut [i32],
    output: &mut Output,
) -> bool {
    let (columns, rows) = kind.kernels();
    let is_common = |kernel| matches!(kernel, Kernel::Dct | Kernel::Adst);
    if !is_common(columns) || !is_common(rows) {
        return false;
    }
    let zero = V::repeat(simd, 0);
    let (mut values, mut sum) = ([zero; N], zero);
    let mut input = RowsMut::<_, N>::new((input, N), N);
    for x in 0..N {
        values[x] = V::load_ints(simd, input.row(x));
    }
    if output.max > 255 {
        for x in 0..N {
            sum = sum.add_absolute(values[x]);
        }
        if !sum.is_below(rows.limit(N)) {
            return false;
        }
    }
    for x in 0..N {
        V::clear(simd, input.row(x));
    }
    for is_second in [false, true] {
        if [rows, columns][usize::from(is_second)] == Kernel::Dct {
            Kernel::Dct.apply::<V, N>(1, &mut values, zero, 16);
        } else {
            Kernel::Adst.apply::<V, N>(1, &mut values, zero, 16);
        }
        if is_second || N == 8 {
            for value in &mut values {
                *value = value.divide(if is_second { 4 } else { 1 });
            }
        }
        if !is_second {
            V::transpose(&mut values);
        }
    }
    add_rows::<V, N>(&values, output, (0, 0));
    true
}

#[inline(always)]
fn add_constant_to_any_width<S: Simd>(simd: S, value: i16, height: usize, output: &mut Output) {
    let (four, eight) = (simd.four(), simd.eight());
    match output.width {
        4 => add_constant_to_columns::<Full<_>, 4>(four, value, height, output),
        8 => add_constant_to_columns::<Full<_>, 8>(four, value, height, output),
        _ => add_constant_to_columns::<Full<_>, 16>(eight, value, height, output),
    }
}

/// Adds a number to all samples, `L` columns at a time.
#[inline(always)]
fn add_constant_to_columns<V: Small, const L: usize>(
    simd: V::Simd,
    value: i16,
    height: usize,
    output: &mut Output,
) {
    let value = V::repeat(simd, value);
    for x in (0..output.width).step_by(L) {
        for y in (0..height).step_by(4) {
            add_rows::<V, L>(&[value; 4], output, (x, y));
        }
    }
}
