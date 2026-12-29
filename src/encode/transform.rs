//! Forward transforms: they turn differences from the predicted samples into coefficients.
//!
//! Each of them does the steps of the inverse transform from the last one to the first, and every
//! step backwards. The steps are only rotations, sums and differences, so this is easy.
//!
//! The numbers are floating point numbers, which are fast on all processors and exact enough.
//! Adding and multiplying them gives the same results everywhere.

use super::quantizer::logarithms;
use crate::block::TxSize;
use crate::simd::{dispatch, Aligned, Floats, Ints, Lines, LinesMut, Simd};
use crate::transform::{reversed_bits, Kernel, TxType, ADST_ORDER, ANGLES, COSINES};
use std::f32::consts::SQRT_2;

/// Transforms blocks, and has room for the results. Blocks with up to 16 rows and columns can be
/// transformed with all types at once.
pub(super) struct ForwardTransform {
    size: TxSize,
    /// The block after only its columns have been transformed. For all types at once, each column
    /// comes four times, for each of the `KERNELS`.
    between: Box<Aligned<[f32; 2 * 32 * 32]>>,
    /// The coefficients with each of the `KERNELS` for the rows. They have the same order.
    all: Box<Aligned<[[f32; ALL_COLUMNS]; 4]>>,
    /// The coefficients of some types, one after the other.
    results: Box<Aligned<[f32; RESULTS * 32 * 32]>>,
}

/// The largest number of types that there can be results for.
const RESULTS: usize = 5;

/// What types of transforms consist of. Wherever there is something for each of these kernels, it
/// has this order.
const KERNELS: [Kernel; 4] = [Kernel::Dct, Kernel::Adst, Kernel::FlipAdst, Kernel::Identity];

/// Some of the `KERNELS`, with one bit for each.
pub(super) type KernelSet = u8;

/// The largest number of coefficients in a block with all of the `KERNELS`.
const ALL_COLUMNS: usize = 4 * 16 * 16;

/// Something for all pairs of `KERNELS`. The first index is the one for the columns, and the second
/// index is the one for the rows.
pub(super) type ForPairs<T> = [[T; 4]; 4];

/// How to transform the rows of a block with several types at once.
struct AllWays<'a> {
    /// For each kernel for the rows, the ones for the columns that are needed.
    wanted: [KernelSet; 4],
    /// What to multiply the coefficients by, if there is a matrix. The first three of the `KERNELS`
    /// for the rows need this.
    matrix: Option<&'a [f32]>,
    /// The factor for estimates with `logarithms`.
    factor: f32,
}

/// The types of transforms.
pub(super) const KINDS: ForPairs<TxType> = {
    use TxType::*;
    [
        [DctDct, DctAdst, DctFlipAdst, VDct],
        [AdstDct, AdstAdst, AdstFlipAdst, VAdst],
        [FlipAdstDct, FlipAdstAdst, FlipAdstFlipAdst, VFlipAdst],
        [HDct, HAdst, HFlipAdst, Identity],
    ]
};

/// What the results have to be multiplied by, depending on the number of samples in the block. The
/// index is the base 2 logarithm of that, minus 4.
const SCALES: [f32; 9] =
    [4.0, 2.0 * SQRT_2, 2.0, SQRT_2, 1.0, 0.5 * SQRT_2, 0.5, 0.25 * SQRT_2, 0.25];

impl Default for ForwardTransform {
    fn default() -> Self {
        ForwardTransform {
            size: TxSize::T4x4,
            between: Box::new(Aligned([0.0; 2 * 32 * 32])),
            all: Box::new(Aligned([[0.0; ALL_COLUMNS]; 4])),
            results: Box::new(Aligned([0.0; RESULTS * 32 * 32])),
        }
    }
}

impl ForwardTransform {
    /// Prepares to transform another block.
    pub fn start(&mut self, size: TxSize) {
        self.size = size;
    }

    /// Transforms the differences of the block, which are given row after row, in a certain way.
    /// `number` is the place for the results, below `RESULTS`. These are the coefficients. They
    /// come column after column, without those for high frequencies that AV1 does not store. The
    /// columns are as high as the block, but at most 32. The numbers are 8 times as large as those
    /// of a transform that keeps the sum of the squares.
    pub fn run(&mut self, kind: TxType, differences: &[i16], number: usize) -> &mut [f32] {
        let size = (self.size.width(), self.size.height());
        let (columns, rows) = kind.kernels();
        transform_columns(columns, differences, size, &mut self.between[..]);
        let length = self.coded_length();
        let results = &mut self.results[number * length..][..length];
        transform_rows(rows, &self.between[..], size, results);
        results
    }

    /// The results with a certain number.
    pub fn results(&self, number: usize) -> &[f32] {
        let length = self.coded_length();
        &self.results[number * length..][..length]
    }

    fn coded_length(&self) -> usize {
        self.size.width().min(32) * self.size.height().min(32)
    }

    /// Estimates what it costs to transform an area with a DCT for each square in it. The squares
    /// have 4, 8, 16 or 32 rows. Gives the results of `add_up_logarithms` with the given factor,
    /// row after row. The differences come row after row too.
    pub fn estimate_squares(
        &mut self,
        differences: &[i16],
        size: (usize, usize),
        height: usize,
        factor: f32,
        estimates: &mut [i32],
    ) {
        estimate_dcts(differences, size, height, factor, &mut self.between[..], estimates);
    }

    /// Starts to transform the block with several types. These are the kernels for the columns.
    pub fn start_all(&mut self, kernels: KernelSet, differences: &[i16]) {
        let size = (self.size.width(), self.size.height());
        transform_columns_all_ways(kernels, differences, size, &mut self.between[..]);
    }

    /// Goes on with the rows. `wanted` says for each kernel for the rows which ones for the columns
    /// are needed. Adds the estimates of `add_up_logarithms` with the given factor. If there is a
    /// matrix, the coefficients are multiplied by its numbers, which come column after column.
    pub fn finish_all(
        &mut self,
        wanted: [KernelSet; 4],
        matrix: Option<&[f32]>,
        factor: f32,
        estimates: &mut ForPairs<i32>,
    ) {
        let size = (self.size.width(), self.size.height());
        let ways = AllWays { wanted, matrix, factor };
        transform_rows_all_ways(&ways, &self.between[..], size, &mut self.all[..], estimates);
    }

    /// Takes the coefficients for one of these types as the results with a number.
    pub fn take(&mut self, kind: TxType, number: usize) {
        let height = self.size.height();
        let length = self.coded_length();
        let results = &mut self.results[number * length..][..length];
        let (columns, rows) = kind.kernels();
        let all = &self.all[rows as usize][columns as usize * height..];
        match height {
            4 => take_columns::<4>(all, results),
            8 => take_columns::<8>(all, results),
            _ => take_columns::<16>(all, results),
        }
    }
}

/// Takes the columns for one of the `KERNELS`.
fn take_columns<const HEIGHT: usize>(all: &[f32], output: &mut [f32]) {
    for (output, column) in output.chunks_exact_mut(HEIGHT).zip(all.chunks(4 * HEIGHT)) {
        output.copy_from_slice(&column[..HEIGHT]);
    }
}

dispatch! {
    /// Transforms the columns of a block. The results are stored column after column.
    fn transform_columns(
        kernel: Kernel, input: &[i16], size: (usize, usize), output: &mut [f32],
    ) = columns_of_any_height;

    /// Transforms the rows of a block. The input and the results are stored column after column.
    fn transform_rows(
        kernel: Kernel, input: &[f32], size: (usize, usize), output: &mut [f32],
    ) = rows_of_any_width;

    /// Transforms each square of an area with a DCT, and adds up estimates. `between` is room for a
    /// row of squares.
    fn estimate_dcts(
        input: &[i16],
        size: (usize, usize),
        height: usize,
        factor: f32,
        between: &mut [f32],
        estimates: &mut [i32],
    ) = squares_of_any_size;

    /// Transforms the columns with several kernels.
    fn transform_columns_all_ways(
        kernels: KernelSet, input: &[i16], size: (usize, usize), output: &mut [f32],
    ) = columns_all_ways;

    /// Transforms the rows with several kernels, and adds up estimates.
    fn transform_rows_all_ways(
        ways: &AllWays<'_>,
        input: &[f32],
        size: (usize, usize),
        output: &mut [[f32; ALL_COLUMNS]],
        estimates: &mut ForPairs<i32>,
    ) = rows_all_ways;
}

#[inline(always)]
fn columns_of_any_height<S: Simd>(
    simd: S,
    kernel: Kernel,
    input: &[i16],
    (width, height): (usize, usize),
    output: &mut [f32],
) {
    let kernels = 1 << kernel as u8;
    match height {
        32 if width == 8 => columns::<_, 32, 1>(simd.eight(), kernels, input, width, output),
        32 => columns::<_, 32, 1>(simd, kernels, input, width, output),
        64 => columns::<_, 64, 1>(simd, kernels, input, width, output),
        _ => short_columns::<_, 1>(simd, kernels, input, (width, height), output),
    }
}

#[inline(always)]
fn columns_all_ways<S: Simd>(
    simd: S,
    kernels: KernelSet,
    input: &[i16],
    size: (usize, usize),
    output: &mut [f32],
) {
    short_columns::<_, 4>(simd, kernels, input, size, output);
}

#[inline(always)]
fn short_columns<S: Simd, const PLACES: usize>(
    simd: S,
    kernels: KernelSet,
    input: &[i16],
    (width, height): (usize, usize),
    output: &mut [f32],
) {
    let (four, eight) = (simd.four(), simd.eight());
    match (height, width) {
        (4, _) => columns::<_, 4, PLACES>(four, kernels, input, width, output),
        (8, 4) => columns::<_, 8, PLACES>(four, kernels, input, width, output),
        (_, 4) => columns::<_, 16, PLACES>(four, kernels, input, width, output),
        (8, _) => columns::<_, 8, PLACES>(eight, kernels, input, width, output),
        (_, 8) => columns::<_, 16, PLACES>(eight, kernels, input, width, output),
        _ => columns::<_, 16, PLACES>(simd, kernels, input, width, output),
    }
}

#[inline(always)]
fn rows_of_any_width<S: Simd>(
    simd: S,
    kernel: Kernel,
    input: &[f32],
    (width, height): (usize, usize),
    output: &mut [f32],
) {
    let scale = SCALES[(width.ilog2() + height.ilog2()) as usize - 4];
    let (four, eight) = (simd.four(), simd.eight());
    match (width, height) {
        (4, 4 | 8) => rows::<_, 4>(four, kernel, input, height, scale, output),
        (4, _) => rows::<_, 4>(eight, kernel, input, height, scale, output),
        (8, 4) => rows::<_, 8>(four, kernel, input, height, scale, output),
        (16, 4) => rows::<_, 16>(four, kernel, input, height, scale, output),
        (8, 8) => rows::<_, 8>(eight, kernel, input, height, scale, output),
        (16, 8) => rows::<_, 16>(eight, kernel, input, height, scale, output),
        (32, 8) => rows::<_, 32>(eight, kernel, input, height, scale, output),
        (8, _) => rows::<_, 8>(simd, kernel, input, height, scale, output),
        (16, _) => rows::<_, 16>(simd, kernel, input, height.min(32), scale, output),
        (32, _) => rows::<_, 32>(simd, kernel, input, height.min(32), scale, output),
        _ => rows::<_, 64>(simd, kernel, input, height.min(32), scale, output),
    }
}

#[inline(always)]
fn squares_of_any_size<S: Simd>(
    simd: S,
    input: &[i16],
    size: (usize, usize),
    height: usize,
    factor: f32,
    between: &mut [f32],
    estimates: &mut [i32],
) {
    let factor = factor * SCALES[2 * height.ilog2() as usize - 4];
    let (four, eight) = (simd.four(), simd.eight());
    match height {
        4 => estimated_squares::<_, 4>(four, input, size, factor, between, estimates),
        8 => estimated_squares::<_, 8>(eight, input, size, factor, between, estimates),
        16 => estimated_squares::<_, 16>(simd, input, size, factor, between, estimates),
        _ => estimated_squares::<_, 32>(simd, input, size, factor, between, estimates),
    }
}

#[inline(always)]
fn estimated_squares<S: Simd, const N: usize>(
    simd: S,
    input: &[i16],
    (width, height): (usize, usize),
    factor: f32,
    between: &mut [f32],
    estimates: &mut [i32],
) {
    let rows = input.chunks(N * width).zip(estimates.chunks_mut(width / N));
    for (input, estimates) in rows.take(height / N) {
        columns::<_, N, 1>(simd, 1 << Kernel::Dct as u8, input, width, between);
        for (square, estimate) in between.chunks_exact(N * N).zip(estimates) {
            let mut sum = simd.ints(0);
            for y in (0..N).step_by(S::LANES) {
                for values in transform_part::<_, N>(simd, Kernel::Dct, &square[y..], N) {
                    sum = sum + logarithms(simd, values * factor);
                }
            }
            *estimate = sum.sum();
        }
    }
}

#[inline(always)]
fn rows_all_ways<S: Simd>(
    simd: S,
    ways: &AllWays<'_>,
    input: &[f32],
    (width, height): (usize, usize),
    output: &mut [[f32; ALL_COLUMNS]],
    estimates: &mut ForPairs<i32>,
) {
    let scale = SCALES[(width.ilog2() + height.ilog2()) as usize - 4];
    match width {
        4 => estimated_rows::<_, 4>(simd, ways, input, height, scale, output, estimates),
        8 => estimated_rows::<_, 8>(simd, ways, input, height, scale, output, estimates),
        _ => estimated_rows::<_, 16>(simd, ways, input, height, scale, output, estimates),
    }
}

/// Transforms all columns with some kernels, as many at a time as there are numbers in a vector.
/// The results are stored column after column. Each of them has `PLACES` places for different
/// kernels: either 1, or one for each of the `KERNELS`.
#[inline(always)]
fn columns<S: Simd, const N: usize, const PLACES: usize>(
    simd: S,
    kernels: KernelSet,
    input: &[i16],
    width: usize,
    output: &mut [f32],
) {
    let coded_height = N.min(32);
    let stride = PLACES * coded_height;
    for x in (0..width).step_by(S::LANES) {
        let input = Lines::new((&input[x..], width), S::LANES, N);
        let mut differences = [simd.floats(0.0); N];
        for (y, differences) in differences.iter_mut().enumerate() {
            *differences = simd.floats_from_shorts(input.line(y));
        }
        for (place, kernel) in KERNELS.into_iter().enumerate() {
            if kernels >> place & 1 == 0 {
                continue;
            }
            let mut values = differences;
            transform(kernel, &mut values);
            let start = x * stride + place % PLACES * coded_height;
            let output = (&mut output[start..], stride);
            let mut output = LinesMut::new(output, coded_height, S::LANES);
            for (i, rows) in values[..coded_height].chunks_exact_mut(S::LANES).enumerate() {
                Floats::transpose(rows);
                for (column, values) in rows.iter().enumerate() {
                    values.store(&mut output.line(column)[i * S::LANES..]);
                }
            }
        }
    }
}

/// Transforms all rows, as many at a time as there are numbers in a vector. The input and the
/// results are stored column after column.
#[inline(always)]
fn rows<S: Simd, const N: usize>(
    simd: S,
    kernel: Kernel,
    input: &[f32],
    height: usize,
    scale: f32,
    output: &mut [f32],
) {
    for y in (0..height).step_by(S::LANES) {
        let values = transform_part::<_, N>(simd, kernel, &input[y..], height);
        let mut output = LinesMut::new((&mut output[y..], height), S::LANES, N.min(32));
        for (x, &values) in values[..N.min(32)].iter().enumerate() {
            (values * scale).store(output.line(x));
        }
    }
}

/// Transforms the first rows. `stride` is the distance between columns.
#[inline(always)]
fn transform_part<S: Simd, const N: usize>(
    simd: S,
    kernel: Kernel,
    input: &[f32],
    stride: usize,
) -> [S::Floats; N] {
    let input = Lines::new((input, stride), S::LANES, N);
    let mut values = [simd.floats(0.0); N];
    for (x, values) in values.iter_mut().enumerate() {
        *values = simd.load_floats(input.line(x));
    }
    transform(kernel, &mut values);
    values
}

/// Transforms the rows of columns that have been transformed with each of the `KERNELS`. This can
/// do several of these at once.
#[inline(always)]
fn estimated_rows<S: Simd, const N: usize>(
    simd: S,
    ways: &AllWays<'_>,
    input: &[f32],
    height: usize,
    scale: f32,
    output: &mut [[f32; ALL_COLUMNS]],
    estimates: &mut ForPairs<i32>,
) {
    let stride = 4 * height;
    for start in (0..stride).step_by(S::LANES) {
        // The kernels for the columns that this part has
        let here = ((1 << (S::LANES / height).max(1)) - 1) << (start / height);
        let mut sums = [simd.ints(0); 4];
        // The compiler makes code for each of the kernels, instead of asking many times which one
        // it is.
        macro_rules! run {
            ($($way:literal)*) => {$(
                if ways.wanted[$way] & here != 0 {
                    let (place, output) = ((start, stride), &mut output[$way]);
                    sums[$way] = estimated_way::<_, N, $way>(simd, ways, input, place, scale, output);
                }
            )*};
        }
        run!(0 1 2 3);
        // Each part with 4 numbers has the same kernel for the columns. It gets the sums for all
        // kernels for the rows.
        let [a, b, c, d] = sums;
        let sums = a.add_neighbors(b).add_neighbors(c.add_neighbors(d));
        let mut parts = Aligned([0; 16]);
        sums.store(&mut parts[..]);
        for (i, sums) in parts[..S::LANES].chunks_exact(4).enumerate() {
            for (estimate, sum) in estimates[(start + 4 * i) / height].iter_mut().zip(sums) {
                *estimate += sum;
            }
        }
    }
}

/// Transforms the first rows with one of the `KERNELS`. Returns the sums of the estimates.
#[inline(always)]
fn estimated_way<S: Simd, const N: usize, const WAY: usize>(
    simd: S,
    ways: &AllWays<'_>,
    input: &[f32],
    (start, stride): (usize, usize),
    scale: f32,
    output: &mut [f32],
) -> S::Ints {
    let kernel = const { KERNELS[WAY] };
    let values = transform_part::<_, N>(simd, kernel, &input[start..], stride);
    let mut matrix = None;
    if let (Some(factors), true) = (ways.matrix, kernel != Kernel::Identity) {
        matrix = Some(Lines::new((&factors[start..], stride), S::LANES, N));
    }
    let mut output = LinesMut::new((&mut output[start..], stride), S::LANES, N);
    let mut sums = simd.ints(0);
    for (x, &values) in values.iter().enumerate() {
        let mut values = values * scale;
        if let Some(matrix) = &matrix {
            values = values * simd.load_floats(matrix.line(x));
        }
        values.store(output.line(x));
        sums = sums + logarithms(simd, values * ways.factor);
    }
    sums
}

/// Transforms values that come in their usual order.
#[inline(always)]
fn transform<F: Floats, const N: usize>(kernel: Kernel, values: &mut [F; N]) {
    if kernel == Kernel::FlipAdst {
        values.reverse();
    }
    apply(kernel, values);
}

#[inline(always)]
fn apply<F: Floats, const N: usize>(kernel: Kernel, values: &mut [F; N]) {
    match kernel {
        Kernel::Dct => dct(values),
        Kernel::Adst | Kernel::FlipAdst if N == 4 => adst4(values),
        Kernel::Adst | Kernel::FlipAdst => adst(values),
        Kernel::Identity => identity(values),
        // Lossless blocks have their own forward transform.
        Kernel::WalshHadamard => {}
    }
}

/// The transform without any loss, for 4x4 differences in rows. The coefficients are in columns, like
/// those of the other transforms, but they are not multiplied by anything.
#[inline(always)]
pub(super) fn walsh_hadamard(values: [i32; 16]) -> [i32; 16] {
    // The compiler turns loops over the four columns into vector instructions.
    let each = |a: [i32; 4], b: [i32; 4], work: fn(i32, i32) -> i32| {
        let mut output = [0; 4];
        for x in 0..4 {
            output[x] = work(a[x], b[x]);
        }
        output
    };
    // The opposite of what the decoder does
    let columns = |[a, b, c, d]: [[i32; 4]; 4]| {
        let (a, d) = (each(a, b, |a, b| a + b), each(d, c, |d, c| d - c));
        let half = each(a, d, |a, d| (a - d) >> 1);
        let (b, c) = (each(half, b, |half, b| half - b), each(half, c, |half, c| half - c));
        [each(a, c, |a, c| a - c), c, each(d, b, |d, b| d + b), b]
    };
    let turn = |v: [[i32; 4]; 4]| {
        let row = |x: usize| [v[0][x], v[1][x], v[2][x], v[3][x]];
        [row(0), row(1), row(2), row(3)]
    };
    let row = |y: usize| [values[4 * y], values[4 * y + 1], values[4 * y + 2], values[4 * y + 3]];
    let output = columns(turn(columns([row(0), row(1), row(2), row(3)])));
    let mut levels = [0; 16];
    levels.copy_from_slice(output.as_flattened());
    levels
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
fn rotate_back<F: Floats>(values: &mut [F], a: usize, b: usize, angle: usize) {
    (values[a], values[b]) = rotated(values[a], values[b], angle);
}

/// Undoes a rotation after which the two results changed places.
#[inline(always)]
fn swap_and_rotate_back<F: Floats>(values: &mut [F], a: usize, b: usize, angle: usize) {
    (values[a], values[b]) = rotated(values[b], values[a], angle);
}

#[inline(always)]
fn rotated<F: Floats>(x: F, y: F, angle: usize) -> (F, F) {
    let (cos, sin) = cos_sin(angle);
    (x * cos + y * sin, y * cos - x * sin)
}

/// Replaces `values[a]` with the sum and `values[b]` with the difference of both.
#[inline(always)]
fn butterfly<F: Floats>(values: &mut [F], a: usize, b: usize) {
    let (x, y) = (values[a], values[b]);
    values[a] = x + y;
    values[b] = x - y;
}

#[inline(always)]
fn dct<F: Floats, const N: usize>(values: &mut [F; N]) {
    // Each step halves the size. The sizes are constants, so that the compiler can work out all
    // indices and angles.
    if N == 64 {
        halve_dct::<F, 32>(values);
    }
    if N >= 32 {
        halve_dct::<F, 16>(values);
    }
    if N >= 16 {
        halve_dct::<F, 8>(values);
    }
    if N >= 8 {
        halve_dct::<F, 4>(values);
    }
    // The transform for 4 values
    butterfly(values, 1, 2);
    butterfly(values, 0, 3);
    rotate_back(values, 2, 3, 48);
    swap_and_rotate_back(values, 0, 1, 32);
    // The bits of the indices are in reverse order.
    let results = *values;
    for (value, &from) in values.iter_mut().zip(&const { reversed_bits::<N>() }) {
        *value = results[usize::from(from)];
    }
}

/// Splits a DCT for twice as many values as `HALF`. The first half goes on as the transform of half
/// the size, and the second half is finished here.
#[inline(always)]
fn halve_dct<F: Floats, const HALF: usize>(values: &mut [F]) {
    for i in 0..HALF {
        butterfly(values, i, 2 * HALF - 1 - i);
    }
    let values = &mut values[HALF..2 * HALF];
    if HALF == 32 {
        mix_groups::<F, HALF, 16>(values);
    }
    if HALF >= 16 {
        mix_groups::<F, HALF, 8>(values);
    }
    if HALF >= 8 {
        mix_groups::<F, HALF, 4>(values);
    }
    mix_groups::<F, HALF, 2>(values);
    for i in 0..HALF / 2 {
        rotate_back(values, i, HALF - 1 - i, usize::from(ANGLES[HALF / 2 + i]));
    }
}

/// A step for the second half of a DCT, which consists of `SIZE` values in groups of `GROUP`.
#[inline(always)]
fn mix_groups<F: Floats, const SIZE: usize, const GROUP: usize>(values: &mut [F]) {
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
        swap_and_rotate_back(values, SIZE - 1 - i, i, angle);
    }
    for group in 0..SIZE / GROUP {
        let (first, last) = (group * GROUP, (group + 1) * GROUP - 1);
        for i in 0..GROUP / 2 {
            if group % 2 == 0 {
                butterfly(values, first + i, last - i);
            } else {
                butterfly(values, last - i, first + i);
            }
        }
    }
}

#[inline(always)]
fn adst4<F: Floats, const N: usize>(values: &mut [F; N]) {
    const FACTORS: [f32; 4] = [1321.0 / 4096.0, 2482.0 / 4096.0, 3344.0 / 4096.0, 3803.0 / 4096.0];
    let [f1, f2, f3, f4] = FACTORS;
    let [a, b, c, d] = [values[0], values[1], values[2], values[3]];
    values[0] = a * f1 + b * f2 + c * f3 + d * f4;
    values[1] = (a + b - d) * f3;
    values[2] = a * f4 - b * f1 - c * f3 + d * f2;
    values[3] = a * f2 - b * f4 + c * f3 - d * f1;
}

/// The ADST for 8 or 16 values.
#[inline(always)]
fn adst<F: Floats, const N: usize>(values: &mut [F; N]) {
    if N != 8 && N != 16 {
        // There is no such transform.
        return;
    }
    let input = *values;
    for (i, (value, to)) in input.iter().zip(ADST_ORDER).enumerate() {
        values[to * N / 16] = if i % 2 == 1 { -*value } else { *value };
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
fn identity<F: Floats, const N: usize>(values: &mut [F; N]) {
    let scale = match N {
        4 => SQRT_2,
        8 => 2.0,
        16 => 2.0 * SQRT_2,
        _ => 4.0,
    };
    for value in values {
        *value = *value * scale;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::quantizer::add_up_logarithms;
    use crate::encode::tests::Random;
    use crate::simd::with_all_vectors;
    use crate::transform::{Coefficients, Transform};
    use std::f64::consts::PI;
    use std::marker::PhantomData;

    /// Transforms each unit vector and compares the results with the exact ones.
    fn check<const N: usize>(kernel: Kernel, exact: impl Fn(usize, usize) -> f64) {
        with_all_vectors!(check_with(PhantomData::<[(); N]>, kernel, &exact));
    }

    fn check_with<S: Simd, const N: usize>(
        simd: S,
        _: PhantomData<[(); N]>,
        kernel: Kernel,
        exact: &impl Fn(usize, usize) -> f64,
    ) {
        for i in 0..N {
            let mut values = [simd.floats(0.0); N];
            let input = [1000.0, -1.0, 0.0, 255.0].repeat(4);
            values[i] = simd.load_floats(&input);
            apply(kernel, &mut values);
            for (k, row) in values.iter().enumerate() {
                let mut results = vec![0.0; S::LANES];
                row.store(&mut results);
                for (&result, &input) in results.iter().zip(&input) {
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

    #[test]
    fn all_ways_match_single_ones() {
        let mut random = Random::new(2);
        let differences: Vec<i16> = (0..256).map(|_| random.below(2000) as i16 - 1000).collect();
        for (width_log2, height_log2) in (2..=4).flat_map(|w| (2..=4).map(move |h| (w, h))) {
            let size = TxSize::from_log2(width_log2, height_log2);
            let matrix: Vec<f32> =
                (0..4 << (width_log2 + height_log2)).map(|i| 1.0 / (1 + i % 7) as f32).collect();
            for matrix in [None, Some(&matrix[..])] {
                with_all_vectors!(check_all_ways(size, &differences, matrix));
            }
        }
    }

    fn check_all_ways<S: Simd>(simd: S, size: TxSize, differences: &[i16], matrix: Option<&[f32]>) {
        let (width, height, factor) = (size.width(), size.height(), 0.01);
        let mut forward = ForwardTransform::default();
        forward.start(size);
        // All types in one step, and then some types in two steps
        for steps in [[[15; 4], [0; 4]], [[15, 0, 0, 0], [0, 2, 2, 10]]] {
            let mut estimates = [[0; 4]; 4];
            columns_all_ways(simd, 15, differences, (width, height), &mut forward.between[..]);
            for wanted in steps {
                let ways = AllWays { wanted, matrix, factor };
                let (between, all) = (&forward.between[..], &mut forward.all[..]);
                rows_all_ways(simd, &ways, between, (width, height), all, &mut estimates);
            }
            for (columns, rows) in (0..16).map(|i| (i / 4, i % 4)) {
                if (steps[0][rows] | steps[1][rows]) >> columns & 1 == 0 {
                    continue;
                }
                let kind = KINDS[columns][rows];
                assert_eq!(kind.kernels(), (KERNELS[columns], KERNELS[rows]));
                forward.take(kind, 0);
                let expected = forward.run(kind, differences, 1);
                if let Some(matrix) = matrix.filter(|_| rows < 3) {
                    for (i, value) in expected.iter_mut().enumerate() {
                        *value *= matrix[(i / height * 4 + columns) * height + i % height];
                    }
                }
                let estimate = add_up_logarithms(expected, factor);
                assert!(forward.results(0) == forward.results(1), "{size:?} {kind:?}");
                assert_eq!(estimates[columns][rows], estimate, "{size:?} {kind:?}");
            }
        }
    }

    #[test]
    fn estimates_of_squares_match_transforms() {
        let mut random = Random::new(3);
        let differences: Vec<i16> = (0..4096).map(|_| random.below(2000) as i16 - 1000).collect();
        for (width_log2, height_log2) in (3..=6).flat_map(|w| (2..=w.min(5)).map(move |h| (w, h))) {
            with_all_vectors!(check_squares(width_log2, height_log2, &differences));
        }
    }

    fn check_squares<S: Simd>(simd: S, width_log2: usize, height_log2: usize, input: &[i16]) {
        let (width, height, factor) = (1 << width_log2, 1 << height_log2, 0.01);
        let columns = width / height;
        let input = &input[..width * width];
        let mut forward = ForwardTransform::default();
        let mut estimates = vec![0; columns * columns];
        let between = &mut forward.between[..];
        squares_of_any_size(simd, input, (width, width), height, factor, between, &mut estimates);
        forward.start(TxSize::from_log2(height_log2, height_log2));
        for (i, estimate) in estimates.into_iter().enumerate() {
            let first = i / columns * height * width + i % columns * height;
            let rows = (0..height).flat_map(|row| &input[first + row * width..][..height]);
            let square: Vec<i16> = rows.copied().collect();
            let expected = add_up_logarithms(forward.run(TxType::DctDct, &square, 0), factor);
            // The numbers are multiplied in another order.
            let most = (height * height) as u32;
            assert!(estimate.abs_diff(expected) <= most, "{width} {height}: {estimate} {expected}");
        }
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
                let mut output = vec![512u16; width * height];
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
