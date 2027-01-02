//! Inverse transforms: they turn coefficients into differences from the predicted samples.
//!
//! All rows of a block are transformed first, and then all columns. Several of them go side by side,
//! as many as there are numbers in a vector. `N` is how many numbers each of them has.

mod kernels;
mod large;
mod numbers;
mod small;

use crate::block::TxSize;
use crate::sample::{AnySamples, Sample};
use crate::simd::{has_vectors, Aligned};
pub(crate) use kernels::{reversed_bits, ADST_ORDER, ANGLES, COSINES};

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

/// The coefficients of one block, and room for numbers between the two passes. Only the first 32 rows
/// and columns can have coefficients, and they are stored column after column.
pub(crate) struct Coefficients {
    /// Those of samples with more than 8 bits.
    pub values: Box<Aligned<[i32; 32 * 32]>>,
    /// Those of samples with 8 bits, or the others if they do not need more than 16.
    shorts: Box<Aligned<[i16; 32 * 32]>>,
    room: Box<small::Room>,
    /// Row after row, for larger numbers.
    large: Box<Aligned<[i32; 64 * 32]>>,
}

impl Default for Coefficients {
    fn default() -> Self {
        Coefficients {
            values: Box::new(Aligned([0; 32 * 32])),
            shorts: Box::new(Aligned([0; 32 * 32])),
            room: Box::default(),
            large: Box::new(Aligned([0; 64 * 32])),
        }
    }
}

impl Coefficients {
    /// Sets coefficients of a block whose samples have the type `T`. Each comes with its place: that
    /// of its column times the height of the block, which counts as 32 if it is larger, plus the row.
    #[inline(always)]
    pub fn set<T: Sample>(&mut self, coefficients: impl Iterator<Item = (usize, i32)>) {
        let (values, shorts) = (&mut **self.values, &mut **self.shorts);
        for (place, value) in coefficients {
            if T::IS_BYTE {
                shorts[place % 1024] = value as i16;
            } else {
                values[place % 1024] = value;
            }
        }
    }
}

/// How to transform a block.
#[derive(Clone, Copy)]
pub(crate) struct Transform {
    pub size: TxSize,
    pub kind: TxType,
    /// Only the first columns and rows, as many as given here, have coefficients.
    pub columns: u8,
    pub rows: u8,
}

/// How many numbers each row or column has.
#[derive(Clone, Copy)]
struct Length<const N: usize>;

/// One pass over all rows or columns.
struct Pass {
    kernel: Kernel,
    /// Only the first numbers of a row or column, as many as given here, can be other than zero.
    filled: usize,
    /// Results are divided by a power of two.
    shift: u32,
    /// Numbers are kept within this many bits, sign included.
    range: u32,
    /// The same for the results.
    result_range: u32,
}

/// The coefficients of a block.
struct Input<'a> {
    columns: &'a mut [i32],
    height: usize,
    /// Blocks whose sides differ by a factor of two are scaled by the square root of 1/2.
    scale: bool,
}

/// The samples of a block, which the results are added to.
struct Output<'a> {
    samples: AnySamples<'a>,
    stride: usize,
    width: usize,
    max: i16,
}

/// Calls a function with the length of a row or column as a constant.
macro_rules! with_length {
    ($length:expr, $module:ident::$function:ident($($argument:expr),* $(,)?)) => {
        match $length {
            4 => $module::$function(Length::<4>, $($argument),*),
            8 => $module::$function(Length::<8>, $($argument),*),
            16 => $module::$function(Length::<16>, $($argument),*),
            32 => $module::$function(Length::<32>, $($argument),*),
            _ => $module::$function(Length::<64>, $($argument),*),
        }
    };
}

/// Adds the results of a lossless transform, which always has 4x4 coefficients, to the samples in
/// `output`. Clears the coefficients.
pub(crate) fn add_lossless<T: Sample>(
    coefficients: &mut Coefficients,
    output: &mut [T],
    stride: usize,
    bit_depth: u8,
) {
    let Coefficients { values, shorts, .. } = coefficients;
    let values = &mut values[..16];
    if T::IS_BYTE {
        widen(&mut shorts[..16], values);
    }
    let max = ((1 << bit_depth) - 1) as i16;
    let mut output = Output { samples: T::any(output), stride, width: 4, max };
    large::transform_lossless(values, (u32::from(bit_depth) + 6).max(16), &mut output);
    values.fill(0);
}

/// Moves coefficients.
fn widen(shorts: &mut [i16], values: &mut [i32]) {
    for (value, short) in values.iter_mut().zip(shorts) {
        *value = std::mem::take(short).into();
    }
}

impl Transform {
    /// Adds the transformed coefficients to the samples in `output`, and clears them.
    #[inline(always)]
    pub fn add<T: Sample>(
        self,
        coefficients: &mut Coefficients,
        output: &mut [T],
        stride: usize,
        bit_depth: u8,
    ) {
        if !T::IS_BYTE || !has_vectors() {
            return self.add_large(coefficients, output, stride, bit_depth);
        }
        let Coefficients { shorts, room, .. } = coefficients;
        let (width, height) = (self.size.width(), self.size.height());
        let mut output = Output { samples: T::any(output), stride, width, max: 255 };
        if self.is_constant() {
            let value = self.constant(std::mem::take(&mut shorts[0]).into(), 16).clamp(-255, 255);
            return small::add_constant(value as i16, height, &mut output);
        }
        small::transform(self, shorts, room, &mut output);
    }

    /// The same for numbers that can need more than 16 bits, and without vectors.
    #[inline(never)]
    fn add_large<T: Sample>(
        self,
        coefficients: &mut Coefficients,
        output: &mut [T],
        stride: usize,
        bit_depth: u8,
    ) {
        let Coefficients { values, shorts, room, large } = coefficients;
        let (width, height) = (self.size.width(), self.size.height());
        let max = ((1 << bit_depth) - 1) as i16;
        let mut output = Output { samples: T::any(output), stride, width, max };
        let length = usize::from(self.columns) * height.min(32);
        let values = &mut values[..length];
        if T::IS_BYTE {
            widen(&mut shorts[..length], values);
        }
        let range = (u32::from(bit_depth) + 6).max(16);
        if self.is_constant() {
            let value = self.constant(values[0], range).clamp(-i32::from(max), i32::from(max));
            values[0] = 0;
            small::add_constant(value as i16, height, &mut output);
            return;
        }
        if range == 16 && has_vectors() {
            let limit = self.kind.kernels().1.limit(width);
            if small::narrow(values, height.min(32), limit, &mut shorts[..length]) {
                values.fill(0);
                return small::transform(self, shorts, room, &mut output);
            }
            shorts[..length].fill(0);
        }
        let [row_pass, column_pass] = self.passes(bit_depth);
        let (input, rows) = (self.input(values), 0..usize::from(self.rows));
        with_length!(width, large::transform_rows(&row_pass, &input, rows, &mut large[..]));
        with_length!(height, large::transform_columns(&column_pass, &large[..], &mut output));
        values.fill(0);
    }

    /// Whether there is only the first coefficient, so that all samples change by the same.
    #[inline(always)]
    fn is_constant(self) -> bool {
        self.kind == TxType::DctDct && self.columns == 1 && self.rows == 1
    }

    /// Whether the sides of the block differ by a factor of two.
    fn scale(&self) -> bool {
        self.size.width_log2().abs_diff(self.size.height_log2()) == 1
    }

    /// How to transform the rows and the columns.
    fn passes(&self, bit_depth: u8) -> [Pass; 2] {
        let (columns, rows) = self.kind.kernels();
        let bits = u32::from(bit_depth);
        let (range, result_range) = (bits + 8, (bits + 6).max(16));
        let shift = row_shift(self.size);
        [
            Pass { kernel: rows, filled: self.columns.into(), shift, range, result_range },
            Pass {
                kernel: columns,
                filled: self.rows.into(),
                shift: 4,
                range: result_range,
                result_range,
            },
        ]
    }

    fn input<'a>(&self, values: &'a mut [i32]) -> Input<'a> {
        Input { columns: values, height: self.size.height().min(32), scale: self.scale() }
    }

    /// By how much samples change if only the first coefficient is there.
    fn constant(&self, coefficient: i32, column_range: u32) -> i32 {
        let scale = |value: i32| round(value.wrapping_mul(2896), 12);
        let mut value = coefficient;
        if self.size.width_log2().abs_diff(self.size.height_log2()) == 1 {
            value = scale(value);
        }
        value = round(scale(value), row_shift(self.size));
        value = value.clamp(-1 << (column_range - 1), (1 << (column_range - 1)) - 1);
        round(scale(value), 4)
    }
}

/// How much results are scaled down after the rows.
#[inline(always)]
fn row_shift(size: TxSize) -> u32 {
    [0, 0, 1, 1, 2, 1, 2, 1, 2][size.width_log2() + size.height_log2() - 4]
}

fn round(value: i32, shift: u32) -> i32 {
    value.wrapping_add((1 << shift) >> 1) >> shift
}

impl Kernel {
    /// If the absolute values of some numbers have a sum below this, no number in their transform
    /// needs more than 16 bits. A test checks this.
    fn limit(self, length: usize) -> i16 {
        match (self, length) {
            (Kernel::Identity, 4) => 32000 / 3 * 2,
            (Kernel::Identity, 8) => 32000 / 2,
            (Kernel::Identity, 16) => 32000 / 3,
            (Kernel::Identity, _) => 32000 / 4,
            _ => 32000,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::numbers::{Large, Numbers};
    use super::*;
    use crate::encode::tests::Random;
    use crate::simd::{Ints, Portable, Simd};
    use std::f64::consts::PI;

    /// Transforms each basis vector and compares the results with the exact ones.
    fn check<const N: usize>(kernel: Kernel, exact: impl Fn(usize, usize) -> f64) {
        let simd = Portable::<4>;
        let (zero, input) = (Large(simd.ints(0)), [20000, -20000, 1000, 7]);
        for k in 0..N {
            let mut values = [zero; N];
            values[k] = Large(simd.load_ints(&input));
            kernel.apply::<_, N>(1, &mut values, zero, 18);
            for (i, value) in values.iter().enumerate() {
                let mut results = [0; 4];
                value.0.store(&mut results);
                for (result, input) in results.into_iter().zip(input) {
                    let expected = f64::from(input) * exact(i, k);
                    let error = (f64::from(result) - expected).abs();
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
        let exact4 = |i, k| {
            let scale = 8f64.sqrt() / 3.0;
            scale * ((i + 1) as f64 * (2 * k + 1) as f64 * PI / 9.0).sin()
        };
        check::<4>(Kernel::Adst, exact4);
        check::<8>(Kernel::Adst, exact(8));
        check::<16>(Kernel::Adst, exact(16));
        check::<4>(Kernel::FlipAdst, |i, k| exact4(3 - i, k));
        check::<8>(Kernel::FlipAdst, |i, k| exact(8)(7 - i, k));
        check::<16>(Kernel::FlipAdst, |i, k| exact(16)(15 - i, k));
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

    /// How a number inside of a transform depends on the input, and how far it can be away from that
    /// because of rounding.
    #[derive(Clone, Copy)]
    struct Growth {
        factors: [f64; 64],
        error: f64,
        /// The largest possible sum of the absolute values of the input
        sum: i16,
    }

    impl Growth {
        fn new(numbers: &[(Growth, i32)], error: f64) -> Self {
            let mut result = Growth { factors: [0.0; 64], error, sum: numbers[0].0.sum };
            for (number, factor) in numbers {
                let factor = f64::from(*factor) / 4096.0;
                for (result, value) in result.factors.iter_mut().zip(number.factors) {
                    *result += value * factor;
                }
                result.error += number.error * factor.abs();
            }
            let factor = result.factors.iter().fold(0.0, |a: f64, b| a.max(b.abs()));
            let largest = factor * f64::from(result.sum) + result.error;
            assert!(largest < 32767.5, "{largest} with a factor of {factor}");
            result
        }
    }

    impl Numbers for Growth {
        fn add(self, other: Self, _: u32) -> Self {
            Growth::new(&[(self, 4096), (other, 4096)], 0.0)
        }

        fn subtract(self, other: Self, _: u32) -> Self {
            Growth::new(&[(self, 4096), (other, -4096)], 0.0)
        }

        fn scale(self, factor: i32) -> Self {
            Growth::new(&[(self, factor)], 0.5)
        }

        fn mix(self, other: Self, factors: [[i32; 2]; 2]) -> [Self; 2] {
            factors.map(|[a, b]| Growth::new(&[(self, a), (other, b)], 0.5))
        }

        fn mix_four(numbers: [Self; 4], factors: [[i32; 4]; 4]) -> [Self; 4] {
            factors.map(|factors| {
                let numbers: Vec<_> = numbers.into_iter().zip(factors).collect();
                Growth::new(&numbers, 0.5)
            })
        }
    }

    fn check_growth<const N: usize>(kernels: &[Kernel]) {
        for &kernel in kernels {
            let zero = Growth { factors: [0.0; 64], error: 0.0, sum: kernel.limit(N) - 1 };
            let mut values = [zero; N];
            for (i, value) in values.iter_mut().enumerate() {
                value.factors[i] = 1.0;
            }
            kernel.apply::<_, N>(1, &mut values, zero, 16);
        }
    }

    #[test]
    fn numbers_do_not_grow_too_much() {
        check_growth::<4>(&[Kernel::Dct, Kernel::Adst, Kernel::Identity]);
        check_growth::<8>(&[Kernel::Dct, Kernel::Adst, Kernel::Identity]);
        check_growth::<16>(&[Kernel::Dct, Kernel::Adst, Kernel::Identity]);
        check_growth::<32>(&[Kernel::Dct, Kernel::Identity]);
        check_growth::<64>(&[Kernel::Dct]);
    }

    /// All sizes, and the types of transforms that they can have.
    fn sizes_and_kinds() -> impl Iterator<Item = (TxSize, TxType)> {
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
        let sizes = (2..=6).flat_map(|width| (2..=6usize).map(move |height| (width, height)));
        let sizes = sizes.filter(|(width, height)| height.abs_diff(*width) <= 2);
        sizes.flat_map(move |(width, height)| {
            let fits = move |kernel, length_log2| match kernel {
                Kernel::Dct => true,
                Kernel::Identity => length_log2 <= 5,
                _ => length_log2 <= 4,
            };
            let kinds = kinds.into_iter().filter(move |kind| {
                let (columns, rows) = kind.kernels();
                fits(columns, height) && fits(rows, width)
            });
            kinds.map(move |kind| (TxSize::from_log2(width, height), kind))
        })
    }

    /// Compares blocks with the results of large numbers.
    fn check_blocks(bit_depth: u8) {
        let mut random = Random::new(1);
        let mut coefficients = Coefficients::default();
        for ((size, kind), i) in sizes_and_kinds().flat_map(|a| (0..8).map(move |i| (a, i))) {
            let (width, height) = (size.width(), size.height());
            let (coded_width, coded_height) = (width.min(32), height.min(32));
            let mut filled = |length| 1 + random.below(length);
            let (mut columns, mut rows) = (filled(coded_width), filled(coded_height));
            if i % 2 == 0 {
                (columns, rows) = (columns.div_ceil(4), rows.div_ceil(4));
            }
            let transform = Transform { size, kind, columns: columns as u8, rows: rows as u8 };
            // The sum of all absolute values is so large that numbers almost need more than 16 bits.
            // With 10 bits, they can need more in the rows.
            let (column_kernel, row_kernel) = kind.kernels();
            let limits = (column_kernel.limit(height), row_kernel.limit(width));
            let mut rest = i32::from(limits.0) * i32::from(limits.1) / 32000;
            if bit_depth > 8 {
                rest = rest << row_shift(size) >> (i % 4);
            }
            while rest > 0 {
                let place = (random.below(columns), random.below(rows));
                let value = &mut coefficients.values[place.0 * coded_height + place.1];
                let most = [rest as usize, 200][i % 2];
                let change = (1 + random.below(most) as i32).min(rest);
                *value += if *value < 0 || (*value == 0 && i % 3 == 0) { -change } else { change };
                rest -= change;
            }

            let max = (1 << bit_depth) - 1;
            let samples: Vec<u16> =
                (0..height * 70).map(|_| random.below(max as usize + 1) as u16).collect();
            let mut expected = samples.clone();
            let mut values = coefficients.values.clone();
            let [row_pass, column_pass] = transform.passes(bit_depth);
            let input = transform.input(&mut values[..]);
            // What is left from earlier blocks must not matter.
            let mut between = vec![12345678; 64 * 32];
            coefficients.room.fill(-4321);
            coefficients.large.fill(-87654321);
            with_length!(width, large::transform_rows(&row_pass, &input, 0..rows, &mut between));
            let samples_of_block = AnySamples::Shorts(&mut expected);
            let mut block = Output { samples: samples_of_block, stride: 70, width, max };
            with_length!(height, large::transform_columns(&column_pass, &between, &mut block));

            let values = coefficients.values.clone();
            let mut output = samples.clone();
            transform.add(&mut coefficients, &mut output, 70, bit_depth);
            assert!(output == expected, "{size:?} {kind:?} with {bit_depth} bits, {i}");
            assert!(coefficients.values.iter().all(|&value| value == 0));
            assert!(coefficients.shorts.iter().all(|&value| value == 0));
            if bit_depth == 8 {
                coefficients.room.fill(-4321);
                coefficients.set::<u8>(values.iter().copied().enumerate());
                let mut output: Vec<u8> = samples.iter().map(|&sample| sample as u8).collect();
                transform.add(&mut coefficients, &mut output, 70, 8);
                assert!(output.into_iter().map(u16::from).eq(expected), "{size:?} {kind:?}: bytes");
                assert!(coefficients.values.iter().all(|&value| value == 0));
                assert!(coefficients.shorts.iter().all(|&value| value == 0));
            }
        }
    }

    #[test]
    fn small_numbers_give_the_same_results() {
        let test = || {
            check_blocks(8);
            check_blocks(10);
            check_blocks(12);
        };
        #[cfg(target_arch = "x86_64")]
        crate::simd::with_each_level(test);
        #[cfg(not(target_arch = "x86_64"))]
        test();
    }

    /// The shortcut for blocks with a single coefficient gives the same result as the transform.
    #[test]
    fn constant_blocks() {
        for (size, kind) in sizes_and_kinds().filter(|(_, kind)| *kind == TxType::DctDct) {
            for value in [-30000, -513, -1, 1, 7, 300, 4097, 32767] {
                let results = [1, 2].map(|columns| {
                    let mut coefficients = Coefficients::default();
                    coefficients.values[0] = value;
                    let mut output = vec![512u16; 64 * 64];
                    let transform = Transform { size, kind, columns, rows: 1 };
                    transform.add(&mut coefficients, &mut output, 64, 10);
                    assert!(coefficients.values.iter().all(|&value| value == 0));
                    output
                });
                assert!(results[0] == results[1], "{size:?} with {value}");
            }
        }
    }
}
