//! Transforms with 16-bit numbers, which are fast because many of them fit into a vector.
//!
//! No number in an 8-bit video may need more, and neither may those of the columns with 10 bits. The
//! rows can have larger ones then, but hardly ever do.
//!
//! Each step is a function of its own. It works with a strip of `L` rows or columns side by side: for
//! each place in a row or column, the numbers of all of them are next to each other. Rows and columns
//! use the same functions, so the code is small, and the numbers stay in memory between the steps.

use super::kernels::{adst, adst4, dct, reversed_bits, scale, second_half};
use super::numbers::{Full, Numbers, Small, Spread};
use super::{Kernel, Output, Transform, TxSize};
use crate::sample::AnySamples;
use crate::simd::{dispatch, Aligned, Rows, RowsMut, Short, Simd};

/// The results of a step, for up to 64 numbers in each of up to 32 rows or columns.
pub(super) type Strip = Aligned<[i16; 64 * 32]>;

/// How many rows or columns there are side by side, how many numbers each of them has, and that only
/// the first `N / PART` can be other than zero.
struct Shape<const L: usize, const N: usize, const PART: usize>;

/// The width and height of a block.
struct Size<const W: usize, const H: usize>;

/// The number of rows and columns of a square block, and whether these have the kernel ADST.
struct Adst<const N: usize, const ROWS: bool, const COLUMNS: bool>;

/// What else a step does with its numbers.
#[derive(Clone, Copy)]
struct Extras {
    /// Replaces the input with zeros.
    clear: bool,
    /// Turns the order of the results around.
    flip: bool,
}

/// Transforms a strip. The second argument is the distance between two numbers of a row or column in
/// the input.
type Step = fn(&mut [i16], usize, Extras, &mut Strip);

dispatch! {
    fn apply_dct[const L: usize, const N: usize, const PART: usize](
        shape: Shape<L, N, PART>, input: &mut [i16], stride: usize, extras: Extras,
        output: &mut Strip,
    ) = dct_step;

    /// Makes a DCT of twice the size. `output` has the results of `N / 2` numbers, for which every
    /// second one was used. This adds the others, which are the input.
    fn double_dct[const L: usize, const N: usize, const PART: usize](
        shape: Shape<L, N, PART>, input: &mut [i16], stride: usize, extras: Extras,
        output: &mut Strip,
    ) = double_dct_step;

    fn apply_adst[const L: usize, const N: usize, const PART: usize](
        shape: Shape<L, N, PART>, input: &mut [i16], stride: usize, extras: Extras,
        output: &mut Strip,
    ) = adst_step;

    fn apply_identity[const L: usize, const N: usize, const PART: usize](
        shape: Shape<L, N, PART>, input: &mut [i16], stride: usize, extras: Extras,
        output: &mut Strip,
    ) = identity_step;

    /// Divides `L * L` numbers by a power of two, and turns rows into columns.
    fn turn[const L: usize](
        shape: Shape<L, L, 1>, input: &[i16], shift: u32, output: &mut [i16], stride: usize,
    ) = turn_step;

    /// Divides the numbers of a strip by 16, and adds the first rows of it to those of the samples.
    fn add_strip[const L: usize](
        shape: Shape<L, L, 1>, input: &Strip, height: usize, output: &mut Output, x: usize,
    ) = add_step;

    /// Multiplies numbers by the square root of 1/2.
    fn scale_down(values: &mut [i16]) = scale_step;

    /// Turns the coefficients of some columns into numbers with 16 bits. Returns false if a row can
    /// need larger ones, because the sum of its absolute values is not below a limit.
    pub(super) fn narrow(
        values: &[i32], height: usize, limit: i16, output: &mut [i16],
    ) -> bool = narrow_columns;

    /// Transforms a block with any kernels.
    fn transform_block[const W: usize, const H: usize](
        size: Size<W, H>, transform: Transform, input: &mut [i16; 1024], room: &mut Room,
        output: &mut Output,
    ) = block_of_size;

    /// Transforms a block with 4x4 or 8x8 samples. The kernels for the rows and for the columns are
    /// ADST or DCT. All numbers stay in registers, because all steps are known.
    fn transform_square[const N: usize, const ROWS: bool, const COLUMNS: bool](
        kernels: Adst<N, ROWS, COLUMNS>, input: &mut [i16; 1024], output: &mut Output,
    ) = square_of_any_size;

    /// Adds the same number to all samples of a block.
    pub(super) fn add_constant(
        value: i16, height: usize, output: &mut Output,
    ) = add_constant_to_any_width;
}

/// Calls a function with the vectors for `L` numbers.
macro_rules! with_vectors {
    ($simd:ident: $S:ident, $L:ident, $function:ident::<$($generic:tt),*>($($argument:expr),*)) => {
        match $L {
            _ if $S::IS_PORTABLE => {}
            4 => $function::<Spread<_>, 4, $($generic),*>($simd.four(), $($argument),*),
            8 if $S::IS_TWICE => {
                $function::<Full<_>, 8, $($generic),*>($simd.four(), $($argument),*)
            }
            8 => $function::<Spread<_>, 8, $($generic),*>($simd.eight(), $($argument),*),
            _ if $S::IS_TWICE => {}
            16 => $function::<Full<_>, 16, $($generic),*>($simd.eight(), $($argument),*),
            _ if $S::LANES < 16 => {}
            _ => $function::<Full<_>, 32, $($generic),*>($simd, $($argument),*),
        }
    };
}

#[inline(always)]
fn dct_step<S: Simd, const L: usize, const N: usize, const PART: usize>(
    simd: S,
    _: Shape<L, N, PART>,
    input: &mut [i16],
    stride: usize,
    extras: Extras,
    output: &mut Strip,
) {
    with_vectors!(simd: S, L, dct_of_strip::<N, PART>(input, stride, extras, output))
}

#[inline(always)]
fn dct_of_strip<V: Small, const L: usize, const N: usize, const PART: usize>(
    simd: V::Simd,
    input: &mut [i16],
    stride: usize,
    extras: Extras,
    output: &mut Strip,
) {
    let mut input = RowsMut::<_, L>::new((input, stride), N / PART);
    let zero = V::repeat(simd, 0);
    let mut values = [zero; N];
    for i in 0..N / PART {
        values[i] = V::load(simd, input.row(i));
    }
    if extras.clear {
        for i in 0..N / PART {
            zero.store(input.row(i));
        }
    }
    dct::<V, N, PART>(&mut values, 16);
    for i in 0..N {
        values[i].store::<L>(line(output, i));
    }
}

/// The numbers at one place of all rows or columns.
#[inline(always)]
fn line<const L: usize>(strip: &mut Strip, i: usize) -> &mut [i16; L] {
    (&mut strip[i * L..][..L]).try_into().expect("there are so many")
}

#[inline(always)]
fn double_dct_step<S: Simd, const L: usize, const N: usize, const PART: usize>(
    simd: S,
    _: Shape<L, N, PART>,
    input: &mut [i16],
    stride: usize,
    extras: Extras,
    output: &mut Strip,
) {
    match N {
        32 => {
            with_vectors!(simd: S, L, second_half_of_strip::<16, N, PART>(input, stride, extras, output))
        }
        _ => {
            with_vectors!(simd: S, L, second_half_of_strip::<32, N, PART>(input, stride, extras, output))
        }
    }
}

#[inline(always)]
fn second_half_of_strip<
    V: Small,
    const L: usize,
    const HALF: usize,
    const N: usize,
    const PART: usize,
>(
    simd: V::Simd,
    input: &mut [i16],
    stride: usize,
    extras: Extras,
    output: &mut Strip,
) {
    let mut input = RowsMut::<_, L>::new((input, stride), HALF / PART);
    let zero = V::repeat(simd, 0);
    let mut values = [zero; HALF];
    let order = &const { reversed_bits::<N>() };
    for i in 0..HALF {
        let from = usize::from(order[HALF + i % HALF]) / 2;
        if from < HALF / PART {
            values[i] = V::load(simd, input.row(from));
        }
    }
    if extras.clear {
        for i in 0..HALF / PART {
            zero.store(input.row(i));
        }
    }
    second_half::<V, N, PART, HALF>(&mut values, 16);
    for i in 0..HALF {
        let (first, second) = (V::load(simd, line::<L>(output, i)), values[HALF - 1 - i]);
        first.add(second, 16).store::<L>(line(output, i));
        first.subtract(second, 16).store::<L>(line(output, N - 1 - i));
    }
}

#[inline(always)]
fn adst_step<S: Simd, const L: usize, const N: usize, const PART: usize>(
    simd: S,
    _: Shape<L, N, PART>,
    input: &mut [i16],
    stride: usize,
    extras: Extras,
    output: &mut Strip,
) {
    with_vectors!(simd: S, L, adst_of_strip::<N, PART>(input, stride, extras, output))
}

#[inline(always)]
fn adst_of_strip<V: Small, const L: usize, const N: usize, const PART: usize>(
    simd: V::Simd,
    input: &mut [i16],
    stride: usize,
    extras: Extras,
    output: &mut Strip,
) {
    let mut input = RowsMut::<_, L>::new((input, stride), N / PART);
    let zero = V::repeat(simd, 0);
    let mut values = [zero; N];
    for i in 0..N / PART {
        values[i] = V::load(simd, input.row(i));
    }
    if extras.clear {
        for i in 0..N / PART {
            zero.store(input.row(i));
        }
    }
    if N == 4 {
        adst4(&mut values);
    } else {
        adst::<V, N, PART>(&mut values, zero, 16);
    }
    if extras.flip {
        for i in 0..N {
            values[i].store::<L>(line(output, N - 1 - i));
        }
    } else {
        for i in 0..N {
            values[i].store::<L>(line(output, i));
        }
    }
}

#[inline(always)]
fn identity_step<S: Simd, const L: usize, const N: usize, const PART: usize>(
    simd: S,
    _: Shape<L, N, PART>,
    input: &mut [i16],
    stride: usize,
    extras: Extras,
    output: &mut Strip,
) {
    with_vectors!(simd: S, L, identity_of_strip::<N, PART>(input, stride, extras, output))
}

#[inline(always)]
fn identity_of_strip<V: Small, const L: usize, const N: usize, const PART: usize>(
    simd: V::Simd,
    input: &mut [i16],
    stride: usize,
    extras: Extras,
    output: &mut Strip,
) {
    let mut input = RowsMut::<_, L>::new((input, stride), N / PART);
    let zero = V::repeat(simd, 0);
    for i in 0..N / PART {
        let row = input.row(i);
        let value = V::load(simd, row);
        if extras.clear {
            zero.store(row);
        }
        scale::<V, N>(value, 16).store::<L>(line(output, i));
    }
    for i in N / PART..N {
        zero.store::<L>(line(output, i));
    }
}

fn dct_32<const L: usize, const PART: usize>(
    input: &mut [i16],
    stride: usize,
    extras: Extras,
    output: &mut Strip,
) {
    apply_dct(Shape::<L, 16, PART>, input, 2 * stride, extras, output);
    double_dct(Shape::<L, 32, PART>, &mut input[stride..], 2 * stride, extras, output);
}

fn dct_64<const L: usize, const PART: usize>(
    input: &mut [i16],
    stride: usize,
    extras: Extras,
    output: &mut Strip,
) {
    dct_32::<L, PART>(input, 2 * stride, extras, output);
    double_dct(Shape::<L, 64, PART>, &mut input[stride..], 2 * stride, extras, output);
}

/// The functions for a number of rows or columns side by side: for each length from 4 to 64 and each
/// kernel, those for all numbers and for the first half and quarter of them.
const fn steps<const L: usize>() -> [[[Step; 3]; 3]; 5] {
    macro_rules! each_part {
        ($function:ident $length:literal: $($part:literal)*) => {
            [$(|input, stride, extras, output| {
                $function(Shape::<L, $length, $part>, input, stride, extras, output)
            }),*]
        };
    }
    let none: [Step; 3] = [|_, _, _, _| (), |_, _, _, _| (), |_, _, _, _| ()];
    [
        [
            each_part!(apply_dct 4: 1 1 1),
            each_part!(apply_adst 4: 1 1 1),
            each_part!(apply_identity 4: 1 1 1),
        ],
        [
            each_part!(apply_dct 8: 1 2 2),
            each_part!(apply_adst 8: 1 1 1),
            each_part!(apply_identity 8: 1 1 1),
        ],
        [
            each_part!(apply_dct 16: 1 2 4),
            each_part!(apply_adst 16: 1 2 2),
            each_part!(apply_identity 16: 1 1 1),
        ],
        [
            [dct_32::<L, 1>, dct_32::<L, 2>, dct_32::<L, 4>],
            none,
            each_part!(apply_identity 32: 1 1 1),
        ],
        [[dct_64::<L, 2>, dct_64::<L, 2>, dct_64::<L, 4>], none, none],
    ]
}

static STEPS: [[[[Step; 3]; 3]; 5]; 4] = [steps::<4>(), steps::<8>(), steps::<16>(), steps::<32>()];

/// Room for the numbers between the steps.
pub(super) struct Room {
    results: Strip,
    /// The input of the columns, in strips with up to 32 rows each.
    strips: Aligned<[i16; 64 * 32]>,
}

impl Default for Room {
    fn default() -> Self {
        Room { results: Aligned([0; 64 * 32]), strips: Aligned([0; 64 * 32]) }
    }
}

#[cfg(test)]
impl Room {
    pub fn fill(&mut self, value: i16) {
        self.results.fill(value);
        self.strips.fill(value);
    }
}

/// Transforms the coefficients of a block, adds the results to the samples, and clears them.
type Block = fn(Transform, &mut [i16; 1024], &mut Room, &mut Output);

/// The functions for each size: those for the first four types of transforms, and one for all others.
static BLOCKS: [[Block; 5]; 19] = {
    macro_rules! any {
        ($($width:literal $height:literal),*) => {[$({
            let block: Block = |transform, input, room, output| {
                transform_block(Size::<$width, $height>, transform, input, room, output)
            };
            [block; 5]
        }),*]};
    }
    macro_rules! square {
        ($n:literal $(, $rows:literal $columns:literal)*) => {[
            $(|_, input, _, output| transform_square(Adst::<$n, $rows, $columns>, input, output),)*
            |transform, input, room, output| {
                transform_block(Size::<$n, $n>, transform, input, room, output)
            },
        ]};
    }
    let mut blocks = any!(
        4 4, 8 8, 16 16, 32 32, 64 64, 4 8, 8 4, 8 16, 16 8, 16 32, 32 16, 32 64, 64 32, 4 16, 16 4, 8 32,
        32 8, 16 64, 64 16
    );
    blocks[TxSize::T4x4 as usize] = square!(4, false false, false true, true false, true true);
    blocks[TxSize::T8x8 as usize] = square!(8, false false, false true, true false, true true);
    blocks
};

/// Transforms a block, adds the results to the samples and clears the coefficients.
#[inline]
pub(super) fn transform(
    transform: Transform,
    input: &mut [i16; 1024],
    room: &mut Room,
    output: &mut Output,
) {
    BLOCKS[transform.size as usize][(transform.kind as usize).min(4)](
        transform, input, room, output,
    )
}

#[inline(always)]
fn block_of_size<S: Simd, const W: usize, const H: usize>(
    _: S,
    _: Size<W, H>,
    transform: Transform,
    input: &mut [i16; 1024],
    room: &mut Room,
    output: &mut Output,
) {
    if S::IS_PORTABLE {
        return;
    }
    let Room { results, strips } = room;
    let (width, height) = (W.min(32), H.min(32));
    // How many rows and columns there are side by side
    let most = if S::IS_TWICE { 8 } else { 16 };
    let lanes = W.min(H).min(most);
    let strip = if S::LANES == 16 && W >= 32 && H >= 16 { 32 } else { W.min(most) };
    let (filled, filled_rows) = (transform.columns.into(), transform.rows.into());
    let (filled, filled_rows) = (width.min(filled), height.min(filled_rows));
    if W == 2 * H || H == 2 * W {
        scale_down(&mut input[..(filled * height).next_multiple_of(8)]);
    }
    let (columns_kernel, rows_kernel) = transform.kind.kernels();
    let (step, extras) = find_step::<W>(&STEPS[lanes.ilog2() as usize - 2], rows_kernel, filled);
    let (next_step, next_extras) =
        find_step::<H>(&STEPS[strip.ilog2() as usize - 2], columns_kernel, filled_rows);
    let needed = if columns_kernel == Kernel::Dct { H / part::<H>(filled_rows) } else { height };
    let shift = [0, 0, 1, 1, 2, 1, 2, 1, 2][W.ilog2() as usize + H.ilog2() as usize - 4];
    let mut y = 0;
    while y < needed {
        if y < filled_rows {
            step(&mut input[y..], height, Extras { clear: true, ..extras }, results);
        }
        let mut x = 0;
        while x < W {
            let output = &mut strips[x / strip * strip * 32 + y * strip + x % strip..];
            if y >= filled_rows {
                output[..lanes * strip].fill(0);
                x += strip;
                continue;
            }
            let input = &results[x * lanes..];
            match lanes {
                4 => turn(Shape::<4, 4, 1>, input, shift, output, strip),
                8 => turn(Shape::<8, 8, 1>, input, shift, output, strip),
                _ => turn(Shape::<16, 16, 1>, input, shift, output, strip),
            }
            x += lanes;
        }
        y += lanes;
    }
    let mut x = 0;
    while x < W {
        next_step(&mut strips[x * 32..], strip, next_extras, results);
        match strip {
            4 => add_strip(Shape::<4, 4, 1>, results, H, output, x),
            8 => add_strip(Shape::<8, 8, 1>, results, H, output, x),
            16 => add_strip(Shape::<16, 16, 1>, results, H, output, x),
            _ => add_strip(Shape::<32, 32, 1>, results, H, output, x),
        }
        x += strip;
    }
}

/// If this is 2 or 4, only the first half or quarter of `N` numbers can be other than zero, as the
/// first `filled` can be.
#[inline(always)]
fn part<const N: usize>(filled: usize) -> usize {
    match filled {
        _ if 4 * filled <= N => 4,
        _ if 2 * filled <= N || N == 64 => 2,
        _ => 1,
    }
}

/// The function for rows or columns with `N` numbers.
#[inline(always)]
fn find_step<const N: usize>(
    steps: &[[[Step; 3]; 3]; 5],
    kernel: Kernel,
    filled: usize,
) -> (Step, Extras) {
    let index = [0, 1, 1, 2][kernel as usize];
    let steps = &steps[N.ilog2() as usize - 2][index];
    (steps[part::<N>(filled) / 2], Extras { clear: false, flip: kernel == Kernel::FlipAdst })
}

#[inline(always)]
fn turn_step<S: Simd, const L: usize>(
    simd: S,
    _: Shape<L, L, 1>,
    input: &[i16],
    shift: u32,
    output: &mut [i16],
    stride: usize,
) {
    match L {
        _ if S::IS_PORTABLE => {}
        4 => turn_block::<Spread<_>, 4>(simd.four(), input, shift, output, stride),
        8 => turn_block::<Full<_>, 8>(simd.four(), input, shift, output, stride),
        _ if S::IS_TWICE => {}
        _ => turn_block::<Full<_>, 16>(simd.eight(), input, shift, output, stride),
    }
}

#[inline(always)]
fn turn_block<V: Small, const L: usize>(
    simd: V::Simd,
    input: &[i16],
    shift: u32,
    output: &mut [i16],
    stride: usize,
) {
    let input = Rows::<_, L>::new((input, L), L);
    let mut output = RowsMut::<_, L>::new((output, stride), L);
    let mut values = [V::repeat(simd, 0); L];
    for i in 0..L {
        values[i] = V::load(simd, input.row(i));
    }
    // Only small blocks do not need this.
    if L > 4 || shift > 0 {
        for i in 0..L {
            values[i] = values[i].divide(shift);
        }
    }
    V::transpose(&mut values);
    for i in 0..L {
        values[i].store(output.row(i));
    }
}

#[inline(always)]
fn add_step<S: Simd, const L: usize>(
    simd: S,
    _: Shape<L, L, 1>,
    input: &Strip,
    height: usize,
    output: &mut Output,
    x: usize,
) {
    let (stride, max) = (output.stride, output.max);
    match &mut output.samples {
        AnySamples::Bytes(samples) => {
            let samples = (&mut samples[x..], stride);
            add_lines::<S, _, L>(simd, input, height, samples, max)
        }
        AnySamples::Shorts(samples) => {
            let samples = (&mut samples[x..], stride);
            add_lines::<S, _, L>(simd, input, height, samples, max)
        }
    }
}

#[inline(always)]
fn add_lines<S: Simd, T: Short, const L: usize>(
    simd: S,
    input: &Strip,
    height: usize,
    samples: (&mut [T], usize),
    max: i16,
) {
    match L {
        _ if S::IS_PORTABLE => {}
        4 => add_lines_of::<Full<_>, T, 4>(simd.four(), input, height, samples, max),
        8 => add_lines_of::<Full<_>, T, 8>(simd.four(), input, height, samples, max),
        _ if S::IS_TWICE => {}
        16 => add_lines_of::<Full<_>, T, 16>(simd.eight(), input, height, samples, max),
        _ if S::LANES < 16 => {}
        _ => add_lines_of::<Full<_>, T, 32>(simd, input, height, samples, max),
    }
}

#[inline(always)]
fn add_lines_of<V: Small, T: Short, const L: usize>(
    simd: V::Simd,
    input: &Strip,
    height: usize,
    samples: (&mut [T], usize),
    max: i16,
) {
    let input = Rows::<_, L>::new((&input[..], L), height);
    let mut samples = RowsMut::<_, L>::new(samples, height);
    for y in 0..height {
        V::load(simd, input.row(y)).divide(4).add_to(samples.row(y), max);
    }
}

#[inline(always)]
fn scale_step<S: Simd>(simd: S, values: &mut [i16]) {
    if S::IS_PORTABLE {
        return;
    }
    let simd = simd.four();
    for values in values.as_chunks_mut::<8>().0 {
        Full::load(simd, values).scale(2896).store(values);
    }
}

#[inline(always)]
fn narrow_columns<S: Simd>(
    simd: S,
    values: &[i32],
    height: usize,
    limit: i16,
    output: &mut [i16],
) -> bool {
    match height {
        _ if S::IS_PORTABLE => false,
        4 => narrow_rows::<Spread<_>, 4>(simd.four(), values, height, limit, output),
        8 => narrow_rows::<Full<_>, 8>(simd.four(), values, height, limit, output),
        _ if S::IS_TWICE => narrow_rows::<Full<_>, 8>(simd.four(), values, height, limit, output),
        _ => narrow_rows::<Full<_>, 16>(simd.eight(), values, height, limit, output),
    }
}

/// Does this for `L` rows at a time.
#[inline(always)]
fn narrow_rows<V: Small, const L: usize>(
    simd: V::Simd,
    values: &[i32],
    height: usize,
    limit: i16,
    output: &mut [i16],
) -> bool {
    let width = values.len() / height;
    for y in (0..height).step_by(L) {
        let input = Rows::<_, L>::new((&values[y..], height), width);
        let mut output = RowsMut::<_, L>::new((&mut output[y..], height), width);
        let mut sum = V::repeat(simd, 0);
        for x in 0..width {
            let value = V::load_ints(simd, input.row(x));
            sum = sum.add_absolute(value);
            value.store(output.row(x));
        }
        if !sum.is_below(limit) {
            return false;
        }
    }
    true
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
fn square_of_any_size<S: Simd, const N: usize, const ROWS: bool, const COLUMNS: bool>(
    simd: S,
    _: Adst<N, ROWS, COLUMNS>,
    input: &mut [i16; 1024],
    output: &mut Output,
) {
    match N {
        _ if S::IS_PORTABLE => {}
        4 => square::<Spread<_>, N, ROWS, COLUMNS>(simd.four(), input, output),
        _ if S::IS_TWICE => square::<Full<_>, N, ROWS, COLUMNS>(simd.four(), input, output),
        _ => square::<Spread<_>, N, ROWS, COLUMNS>(simd.eight(), input, output),
    }
}

#[inline(always)]
fn square<V: Small, const N: usize, const ROWS: bool, const COLUMNS: bool>(
    simd: V::Simd,
    input: &mut [i16; 1024],
    output: &mut Output,
) {
    let zero = V::repeat(simd, 0);
    let mut values = [zero; N];
    let mut input = RowsMut::<_, N>::new((input, N), N);
    for x in 0..N {
        values[x] = V::load(simd, input.row(x));
        zero.store(input.row(x));
    }
    for is_second in [false, true] {
        if is_second {
            if N == 8 {
                for value in &mut values {
                    *value = value.divide(1);
                }
            }
            V::transpose(&mut values);
        }
        match [ROWS, COLUMNS][usize::from(is_second)] {
            false => dct::<V, N, 1>(&mut values, 16),
            true if N == 4 => adst4(&mut values),
            true => adst::<V, N, 1>(&mut values, zero, 16),
        }
    }
    for value in &mut values {
        *value = value.divide(4);
    }
    add_rows::<V, N>(&values, output, (0, 0));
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
