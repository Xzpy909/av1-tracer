//! Vectors for all processors. The compiler finds the right instructions for the loops.

use super::{first, first_mut, Bytes, Floats, Ints, Mask, Rows, RowsMut, Short, Shorts, Simd};
use std::ops::{Add, Mul, Neg, Sub};

/// Vectors with `L` numbers of 32 bits.
#[derive(Clone, Copy)]
pub(crate) struct Portable<const L: usize>;

#[derive(Clone, Copy)]
pub(crate) struct Vector<T, const L: usize>([T; L]);

/// Computes each part of a vector. This is a loop, because functions like `map` would often stay
/// calls.
macro_rules! vector {
    (|$i:ident| $value:expr) => {{
        let mut result = [Default::default(); L];
        for $i in 0..L {
            result[$i] = $value;
        }
        Vector(result)
    }};
}

impl<const L: usize> Simd for Portable<L> {
    const LANES: usize = L;
    const LIMITS_BYTES: bool = false;
    const IS_PORTABLE: bool = true;
    type Floats = Vector<f32, L>;
    type Ints = Vector<i32, L>;
    type Shorts = Vector<[i16; 2], L>;
    type Bytes = Vector<[i8; 4], L>;
    type Mask = Vector<bool, L>;
    type Block = [[u8; 8]; 8];
    type Four = Portable<4>;
    type Eight = Portable<8>;

    #[inline(always)]
    fn four(self) -> Portable<4> {
        Portable
    }

    #[inline(always)]
    fn eight(self) -> Portable<8> {
        Portable
    }

    #[inline(always)]
    fn floats(self, value: f32) -> Self::Floats {
        Vector([value; L])
    }

    #[inline(always)]
    fn load_floats(self, values: &[f32]) -> Self::Floats {
        Vector(*first(values))
    }

    #[inline(always)]
    fn repeat_floats<const GROUP: usize>(self, values: &[f32]) -> Self::Floats {
        vector!(|i| values[i / GROUP])
    }

    #[inline(always)]
    fn floats_from_ints(self, values: Self::Ints) -> Self::Floats {
        vector!(|i| values.0[i] as f32)
    }

    #[inline(always)]
    fn ints(self, value: i32) -> Self::Ints {
        Vector([value; L])
    }

    #[inline(always)]
    fn load_ints(self, values: &[i32]) -> Self::Ints {
        Vector(*first(values))
    }

    #[inline(always)]
    fn floats_from_shorts(self, values: &[i16]) -> Self::Floats {
        let values: &[i16; L] = first(values);
        vector!(|i| f32::from(values[i]))
    }

    #[inline(always)]
    fn ints_from_samples<T: Short>(self, values: &[T]) -> Self::Ints {
        let values: &[T; L] = first(values);
        vector!(|i| i32::from(values[i].to_i16() as u16))
    }

    #[inline(always)]
    fn short_pairs(self, first: i16, second: i16) -> Self::Shorts {
        Vector([[first, second]; L])
    }

    #[inline(always)]
    fn repeat_bytes(self, bytes: u64) -> Self::Shorts {
        let bytes = bytes.to_le_bytes();
        vector!(|i| [i16::from(bytes[i / 2]); 2])
    }

    #[inline(always)]
    fn load_shorts<T: Short, const N: usize>(self, values: &[T]) -> Self::Shorts {
        let values: &[T; N] = first(values);
        let mut result = [[0; 2]; L];
        for (pair, values) in result.iter_mut().zip(values.chunks_exact(2)) {
            *pair = [values[0].to_i16(), values[1].to_i16()];
        }
        Vector(result)
    }

    #[inline(always)]
    fn sum_bytes<T: Short, const W: usize, const C: usize, const N: usize>(
        self,
        rows: Rows<T, C>,
        y: usize,
        factors: &[Self::Shorts; 4],
    ) -> Self::Shorts {
        let mut sums = [[0; 2]; L];
        for (i, factors) in factors[..N / 2].iter().enumerate() {
            let [first, second] =
                factors.0[0][0].to_le_bytes().map(|factor| i16::from(factor as i8));
            for (y, sums) in (y..).zip(sums.as_flattened_mut().chunks_exact_mut(W)) {
                let bytes = rows.row(y);
                let (one, other) = (&bytes[2 * i..][..W], &bytes[2 * i + 1..][..W]);
                for (x, sum) in sums.iter_mut().enumerate() {
                    *sum += one[x].to_i16() * first + other[x].to_i16() * second;
                }
            }
        }
        Vector(sums)
    }

    #[inline(always)]
    fn bytes(self, value: u8) -> Self::Bytes {
        Vector([[value as i8; 4]; L])
    }

    #[inline(always)]
    fn load_bytes<T: Short>(self, values: &[T]) -> Self::Bytes {
        let mut result = [[0; 4]; L];
        for (output, value) in result.as_flattened_mut().iter_mut().zip(&values[..4 * L]) {
            *output = value.to_i16() as i8;
        }
        Vector(result)
    }

    #[inline(always)]
    fn load_rows_of_bytes<T: Short, const W: usize, const B: usize>(
        self,
        rows: Rows<T, W, B>,
        y: usize,
    ) -> Self::Bytes {
        let mut result = [[0; 4]; L];
        for (i, output) in result.as_flattened_mut().chunks_exact_mut(W).enumerate() {
            for (output, value) in output.iter_mut().zip(rows.row(y + i)) {
                *output = value.to_i16() as i8;
            }
        }
        cut(Vector(result))
    }

    #[inline(always)]
    fn load_line<T: Short>(self, values: &[T]) -> Self::Shorts {
        let mut result = [[0; 2]; L];
        for (number, value) in result.as_flattened_mut().iter_mut().zip(&values[..2 * L]) {
            *number = value.to_i16();
        }
        Vector(result)
    }

    #[inline(always)]
    fn load_rows<T: Short, const W: usize, const B: usize>(
        self,
        rows: Rows<T, W, B>,
        y: usize,
    ) -> Self::Shorts {
        let mut result = [[0; 2]; L];
        for (i, numbers) in result.as_flattened_mut().chunks_exact_mut(W).enumerate() {
            for (number, value) in numbers.iter_mut().zip(rows.row(y + i)) {
                *number = value.to_i16();
            }
        }
        Vector(result)
    }

    #[inline(always)]
    fn shorts_from_ints(self, values: &[i32]) -> Self::Shorts {
        let mut result = [[0; 2]; L];
        for (pair, values) in result.iter_mut().zip(values[..2 * L].chunks_exact(2)) {
            *pair =
                [values[0], values[1]].map(|value| value.clamp(-(1 << 15), (1 << 15) - 1) as i16);
        }
        Vector(result)
    }

    #[inline(always)]
    fn spread(self, values: Vector<[i16; 2], 4>) -> Self::Shorts {
        let mut result = [[0; 2]; L];
        for (part, values) in result.chunks_exact_mut(4).zip(values.0.chunks_exact(2)) {
            part[..2].copy_from_slice(values);
        }
        Vector(result)
    }

    #[inline(always)]
    fn gather(self, values: Self::Shorts) -> Vector<[i16; 2], 4> {
        let mut result = [[0; 2]; 4];
        for (result, part) in result.chunks_exact_mut(2).zip(values.0.chunks_exact(4)) {
            result.copy_from_slice(&part[..2]);
        }
        Vector(result)
    }

    #[inline(always)]
    fn load_parts<T: Short>(self, parts: &[&[T; 8]]) -> Self::Shorts {
        let mut result = [[0; 2]; L];
        for (i, numbers) in result.as_flattened_mut().chunks_exact_mut(8).enumerate() {
            for (number, value) in numbers.iter_mut().zip(parts[i]) {
                *number = value.to_i16();
            }
        }
        Vector(result)
    }

    #[inline(always)]
    fn load_block(self, rows: Rows<u8, 8>) -> [[u8; 8]; 8] {
        let mut block = [[0; 8]; 8];
        for y in 0..8 {
            block[y] = *rows.row(y);
        }
        block
    }

    #[inline(always)]
    fn find_closest(
        self,
        block: [[u8; 8]; 8],
        others: Rows<u8, 16>,
        prices: &[u16; 8],
    ) -> (u16, usize) {
        let mut sums = *prices;
        for y in 0..8 {
            let (row, others) = (block[y], others.row(y));
            for x in 0..8 {
                for i in 0..8 {
                    sums[i] = sums[i].saturating_add(row[x].abs_diff(others[x + i]).into());
                }
            }
        }
        let mut best = (sums[0], 0);
        for i in 1..8 {
            if sums[i] < best.0 {
                best = (sums[i], i);
            }
        }
        best
    }

    #[inline(always)]
    fn add_up_differences<const W: usize>(
        self,
        a: Rows<u8, W>,
        b: Rows<u8, W>,
        height: usize,
    ) -> u32 {
        let mut total = 0;
        for y in 0..height {
            let (a, b) = (a.row(y), b.row(y));
            for x in 0..W {
                total += u32::from(a[x].abs_diff(b[x]));
            }
        }
        total
    }

    #[inline(always)]
    fn add_up_four_differences<const W: usize>(
        self,
        block: Rows<u8, W>,
        others: [Rows<u8, W>; 4],
        height: usize,
    ) -> [u32; 4] {
        others.map(|other| self.add_up_differences(block, other, height))
    }
}

impl<const L: usize> Add for Vector<f32, L> {
    type Output = Self;
    #[inline(always)]
    fn add(self, other: Self) -> Self {
        vector!(|i| self.0[i] + other.0[i])
    }
}

impl<const L: usize> Sub for Vector<f32, L> {
    type Output = Self;
    #[inline(always)]
    fn sub(self, other: Self) -> Self {
        vector!(|i| self.0[i] - other.0[i])
    }
}

impl<const L: usize> Neg for Vector<f32, L> {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        vector!(|i| -self.0[i])
    }
}

impl<const L: usize> Mul for Vector<f32, L> {
    type Output = Self;
    #[inline(always)]
    fn mul(self, other: Self) -> Self {
        vector!(|i| self.0[i] * other.0[i])
    }
}

impl<const L: usize> Mul<f32> for Vector<f32, L> {
    type Output = Self;
    #[inline(always)]
    fn mul(self, factor: f32) -> Self {
        vector!(|i| self.0[i] * factor)
    }
}

impl<const L: usize> Floats for Vector<f32, L> {
    type Ints = Vector<i32, L>;

    #[inline(always)]
    fn to_bits(self) -> Vector<i32, L> {
        vector!(|i| self.0[i].to_bits() as i32)
    }

    #[inline(always)]
    fn round(self) -> Vector<i32, L> {
        vector!(|i| self.0[i].round_ties_even() as i32)
    }

    #[inline(always)]
    fn abs(self) -> Self {
        vector!(|i| self.0[i].abs())
    }

    #[inline(always)]
    fn min(self, other: Self) -> Self {
        vector!(|i| if self.0[i] < other.0[i] { self.0[i] } else { other.0[i] })
    }

    #[inline(always)]
    fn is_above(self, other: Self) -> Vector<bool, L> {
        vector!(|i| self.0[i] > other.0[i])
    }

    #[inline(always)]
    fn only(self, mask: Vector<bool, L>) -> Self {
        vector!(|i| if mask.0[i] { self.0[i] } else { 0.0 })
    }

    #[inline(always)]
    fn store(self, output: &mut [f32]) {
        *first_mut(output) = self.0;
    }

    #[inline(always)]
    fn transpose(rows: &mut [Self]) {
        transpose(rows);
    }
}

impl<const L: usize> Add for Vector<i32, L> {
    type Output = Self;
    #[inline(always)]
    fn add(self, other: Self) -> Self {
        vector!(|i| self.0[i].wrapping_add(other.0[i]))
    }
}

impl<const L: usize> Sub for Vector<i32, L> {
    type Output = Self;
    #[inline(always)]
    fn sub(self, other: Self) -> Self {
        vector!(|i| self.0[i].wrapping_sub(other.0[i]))
    }
}

impl<const L: usize> Neg for Vector<i32, L> {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        vector!(|i| self.0[i].wrapping_neg())
    }
}

impl<const L: usize> Mul for Vector<i32, L> {
    type Output = Self;
    #[inline(always)]
    fn mul(self, other: Self) -> Self {
        vector!(|i| self.0[i].wrapping_mul(other.0[i]))
    }
}

impl<const L: usize> Mul<i32> for Vector<i32, L> {
    type Output = Self;
    #[inline(always)]
    fn mul(self, factor: i32) -> Self {
        vector!(|i| self.0[i].wrapping_mul(factor))
    }
}

impl<const L: usize> Ints for Vector<i32, L> {
    type Shorts = Vector<[i16; 2], L>;
    type Mask = Vector<bool, L>;

    #[inline(always)]
    fn store(self, output: &mut [i32]) {
        *first_mut(output) = self.0;
    }

    #[inline(always)]
    fn shift_right(self, bits: u32) -> Self {
        vector!(|i| self.0[i] >> bits)
    }

    #[inline(always)]
    fn max(self, other: Self) -> Self {
        vector!(|i| Ord::max(self.0[i], other.0[i]))
    }

    #[inline(always)]
    fn clamp(self, lowest: i32, highest: i32) -> Self {
        vector!(|i| self.0[i].max(lowest).min(highest))
    }

    #[inline(always)]
    fn offset(self, value: i32) -> Self {
        vector!(|i| self.0[i].wrapping_add(value))
    }

    #[inline(always)]
    fn transpose(rows: &mut [Self]) {
        transpose(rows);
    }

    #[inline(always)]
    fn sum(self) -> i32 {
        let mut sum = 0i32;
        for value in self.0 {
            sum = sum.wrapping_add(value);
        }
        sum
    }

    #[inline(always)]
    fn add_neighbors(self, other: Self) -> Self {
        let mut result = [0i32; L];
        for i in 0..L {
            let numbers = if i % 4 < 2 { &self.0 } else { &other.0 };
            let first = i / 4 * 4 + i % 2 * 2;
            result[i] = numbers[first].wrapping_add(numbers[first + 1]);
        }
        Vector(result)
    }

    #[inline(always)]
    fn store_samples<T: Short>(self, output: &mut [T]) {
        let output: &mut [T; L] = first_mut(output);
        for (output, value) in output.iter_mut().zip(self.0) {
            *output = T::from_i16(value as i16);
        }
    }

    #[inline(always)]
    fn is_above(self, other: Self) -> Vector<bool, L> {
        vector!(|i| self.0[i] > other.0[i])
    }

    #[inline(always)]
    fn replace(self, mask: Vector<bool, L>, other: Self) -> Self {
        vector!(|i| if mask.0[i] { other.0[i] } else { self.0[i] })
    }

    #[inline(always)]
    fn store_shorts(self, output: &mut [i16]) {
        let output: &mut [i16; L] = first_mut(output);
        for (output, value) in output.iter_mut().zip(self.0) {
            *output = value.clamp(-(1 << 15), (1 << 15) - 1) as i16;
        }
    }

    #[inline(always)]
    fn pack(self, other: Self) -> Self::Shorts {
        let mut result = [[0; 2]; L];
        for i in 0..2 * L {
            let numbers = if i % 8 < 4 { &self.0 } else { &other.0 };
            let value = numbers[i / 8 * 4 + i % 4];
            result[i / 2][i % 2] = value.clamp(-(1 << 15), (1 << 15) - 1) as i16;
        }
        Vector(result)
    }

    #[inline(always)]
    fn shift_and_alternate(self, other: Self, bits: u32) -> Self::Shorts {
        vector!(|i| [(self.0[i] >> bits) as i16, (other.0[i] >> bits) as i16])
    }
}

/// The compiler finds vectors only for short chains of steps, and makes slow code for longer ones.
/// This cuts them.
#[inline(always)]
fn cut<T: Copy, const L: usize>(vector: Vector<T, L>) -> Vector<T, L> {
    std::hint::black_box(vector)
}

/// Computes each byte of a vector.
macro_rules! bytes {
    (|$i:ident, $j:ident| $value:expr) => {{
        let mut result = [[0i8; 4]; L];
        for $i in 0..L {
            for $j in 0..4 {
                result[$i][$j] = $value;
            }
        }
        Vector(result)
    }};
}

/// Computes each byte from those of two vectors.
macro_rules! bytes_of_both {
    ($first:ident, $second:ident, $function:expr) => {
        bytes!(|i, j| $function($first.0[i][j], $second.0[i][j]))
    };
}

impl<const L: usize> Add for Vector<[i8; 4], L> {
    type Output = Self;
    #[inline(always)]
    fn add(self, other: Self) -> Self {
        bytes_of_both!(self, other, i8::wrapping_add)
    }
}

impl<const L: usize> Sub for Vector<[i8; 4], L> {
    type Output = Self;
    #[inline(always)]
    fn sub(self, other: Self) -> Self {
        bytes_of_both!(self, other, i8::wrapping_sub)
    }
}

impl<const L: usize> Bytes for Vector<[i8; 4], L> {
    type Shorts = Vector<[i16; 2], L>;

    #[inline(always)]
    fn pack([first, second]: [Self::Shorts; 2]) -> Self {
        // The first vector has the upper two bytes of each group.
        bytes!(|i, j| {
            let values = if j < 2 { &first } else { &second };
            values.0[i][j % 2].clamp(-128, 127) as i8
        })
    }

    #[inline(always)]
    fn store_start<T: Short>(self, output: &mut [T]) {
        assert!(output.len() <= 4 * L);
        for (output, &value) in output.iter_mut().zip(self.0.as_flattened()) {
            *output = T::from_i16((value as u8).into());
        }
    }

    #[inline(always)]
    fn store_rows<T: Short, const W: usize, const B: usize>(
        self,
        rows: &mut RowsMut<T, W, B>,
        y: usize,
    ) {
        for (i, values) in self.0.as_flattened().chunks_exact(W).enumerate() {
            for (output, &value) in rows.row(y + i).iter_mut().zip(values) {
                *output = T::from_i16((value as u8).into());
            }
        }
    }

    #[inline(always)]
    fn add_and_limit(self, other: Self) -> Self {
        bytes_of_both!(self, other, i8::saturating_add)
    }

    #[inline(always)]
    fn subtract_and_limit(self, other: Self) -> Self {
        bytes_of_both!(self, other, i8::saturating_sub)
    }

    #[inline(always)]
    fn abs(self) -> Self {
        bytes!(|i, j| self.0[i][j].wrapping_abs())
    }

    #[inline(always)]
    fn min(self, other: Self) -> Self {
        cut(bytes_of_both!(self, other, Ord::min))
    }

    #[inline(always)]
    fn max(self, other: Self) -> Self {
        cut(bytes_of_both!(self, other, Ord::max))
    }

    #[inline(always)]
    fn min_unsigned(self, other: Self) -> Self {
        bytes_of_both!(self, other, |a, b| (a as u8).min(b as u8) as i8)
    }

    #[inline(always)]
    fn reduce(self, other: Self) -> Self {
        bytes_of_both!(self, other, |a, b| (a as u8).saturating_sub(b as u8) as i8)
    }

    #[inline(always)]
    fn shift_right_unsigned(self, bits: u32) -> Self {
        bytes!(|i, j| (self.0[i][j] as u8 >> bits) as i8)
    }

    #[inline(always)]
    fn average(self, other: Self) -> Self {
        let average = |a, b| (u16::from(a as u8) + u16::from(b as u8)).div_ceil(2) as i8;
        bytes_of_both!(self, other, average)
    }

    #[inline(always)]
    fn negate_with(self, other: Self) -> Self {
        let negate = |a: i8, b: i8| if b < 0 { a.wrapping_neg() } else { a };
        cut(bytes_of_both!(self, other, negate))
    }

    #[inline(always)]
    fn is_equal(self, other: Self) -> Self {
        bytes_of_both!(self, other, |a, b| -i8::from(a == b))
    }

    #[inline(always)]
    fn and(self, mask: Self) -> Self {
        bytes_of_both!(self, mask, |a, b| a & b)
    }

    #[inline(always)]
    fn mix(self, other: Self, factors: [u8; 2]) -> [Self::Shorts; 2] {
        let [first, second] = factors.map(i16::from);
        let mix = |a: i8, b: i8| i16::from(a) * first + i16::from(b) * second;
        let (a, b) = (self.0, other.0);
        [
            cut(vector!(|i| [mix(a[i][0], b[i][0]), mix(a[i][1], b[i][1])])),
            cut(vector!(|i| [mix(a[i][2], b[i][2]), mix(a[i][3], b[i][3])])),
        ]
    }
}

impl<const L: usize> Mask for Vector<bool, L> {
    #[inline(always)]
    fn and(self, other: Self) -> Self {
        vector!(|i| self.0[i] & other.0[i])
    }

    #[inline(always)]
    fn bits(self) -> u32 {
        let mut bits = 0;
        for i in 0..L {
            bits |= u32::from(self.0[i]) << i;
        }
        bits
    }
}

impl<const L: usize> Add for Vector<[i16; 2], L> {
    type Output = Self;
    #[inline(always)]
    fn add(self, other: Self) -> Self {
        let sum = |a: i16, b: i16| a.wrapping_add(b);
        vector!(|i| [sum(self.0[i][0], other.0[i][0]), sum(self.0[i][1], other.0[i][1])])
    }
}

impl<const L: usize> Sub for Vector<[i16; 2], L> {
    type Output = Self;
    #[inline(always)]
    fn sub(self, other: Self) -> Self {
        let difference = |a: i16, b: i16| a.wrapping_sub(b);
        vector!(|i| {
            [difference(self.0[i][0], other.0[i][0]), difference(self.0[i][1], other.0[i][1])]
        })
    }
}

impl<const L: usize> Shorts for Vector<[i16; 2], L> {
    type Ints = Vector<i32, L>;

    #[inline(always)]
    fn store<T: Short, const N: usize>(self, output: &mut [T]) {
        let output: &mut [T; N] = first_mut(output);
        for (output, pair) in output.chunks_exact_mut(2).zip(self.0) {
            output[0] = T::from_i16(pair[0]);
            output[1] = T::from_i16(pair[1]);
        }
    }

    #[inline(always)]
    fn store_line<T: Short>(self, output: &mut [T]) {
        for (output, &number) in output[..2 * L].iter_mut().zip(self.0.as_flattened()) {
            *output = T::from_i16(number);
        }
    }

    #[inline(always)]
    fn store_start<T: Short>(self, output: &mut [T]) {
        assert!(!T::IS_BYTE && output.len() <= 2 * L);
        for (output, &number) in output.iter_mut().zip(self.0.as_flattened()) {
            *output = T::from_i16(number);
        }
    }

    #[inline(always)]
    fn store_rows<T: Short, const W: usize, const B: usize>(
        self,
        rows: &mut RowsMut<T, W, B>,
        y: usize,
    ) {
        for (i, numbers) in self.0.as_flattened().chunks_exact(W).enumerate() {
            for (value, &number) in rows.row(y + i).iter_mut().zip(numbers) {
                *value = T::from_i16(number);
            }
        }
    }

    #[inline(always)]
    fn clamp(self, lowest: i16, highest: i16) -> Self {
        let mut result = self.0;
        for value in result.as_flattened_mut() {
            *value = (*value).max(lowest).min(highest);
        }
        Vector(result)
    }

    #[inline(always)]
    fn add_and_limit(self, other: Self) -> Self {
        let mut result = self;
        for (a, b) in result.0.as_flattened_mut().iter_mut().zip(other.0.as_flattened()) {
            *a = a.saturating_add(*b);
        }
        result
    }

    #[inline(always)]
    fn subtract_and_limit(self, other: Self) -> Self {
        let mut result = self;
        for (a, b) in result.0.as_flattened_mut().iter_mut().zip(other.0.as_flattened()) {
            *a = a.saturating_sub(*b);
        }
        result
    }

    #[inline(always)]
    fn shift_right(self, bits: u32) -> Self {
        vector!(|i| [self.0[i][0] >> bits, self.0[i][1] >> bits])
    }

    #[inline(always)]
    fn shift_right_unsigned(self, bits: u32) -> Self {
        let mut result = self.0;
        for value in result.as_flattened_mut() {
            *value = (*value as u16 >> bits) as i16;
        }
        Vector(result)
    }

    #[inline(always)]
    fn abs(self) -> Self {
        vector!(|i| [self.0[i][0].wrapping_abs(), self.0[i][1].wrapping_abs()])
    }

    #[inline(always)]
    fn min(self, other: Self) -> Self {
        vector!(|i| [self.0[i][0].min(other.0[i][0]), self.0[i][1].min(other.0[i][1])])
    }

    #[inline(always)]
    fn max(self, other: Self) -> Self {
        vector!(|i| [self.0[i][0].max(other.0[i][0]), self.0[i][1].max(other.0[i][1])])
    }

    #[inline(always)]
    fn min_unsigned(self, other: Self) -> Self {
        let mut result = self.0;
        for (a, &b) in result.as_flattened_mut().iter_mut().zip(other.0.as_flattened()) {
            *a = (*a as u16).min(b as u16) as i16;
        }
        Vector(result)
    }

    #[inline(always)]
    fn reduce(self, other: Self) -> Self {
        let mut result = self.0;
        for (a, &b) in result.as_flattened_mut().iter_mut().zip(other.0.as_flattened()) {
            *a = (*a as u16).saturating_sub(b as u16) as i16;
        }
        Vector(result)
    }

    #[inline(always)]
    fn negate_with(self, other: Self) -> Self {
        let mut result = self.0;
        for (a, &b) in result.as_flattened_mut().iter_mut().zip(other.0.as_flattened()) {
            // This is -1 for negative numbers. Then all bits change, which is one less.
            let sign = b >> 15;
            *a = (*a ^ sign).wrapping_sub(sign);
        }
        cut(Vector(result))
    }

    #[inline(always)]
    fn multiply(self, other: Self) -> Self {
        let mut result = self.0;
        for (a, &b) in result.as_flattened_mut().iter_mut().zip(other.0.as_flattened()) {
            *a = a.wrapping_mul(b);
        }
        Vector(result)
    }

    #[inline(always)]
    fn is_above(self, other: Self) -> Self {
        vector!(|i| {
            let ([a, b], [c, d]) = (self.0[i], other.0[i]);
            [-i16::from(a > c), -i16::from(b > d)]
        })
    }

    #[inline(always)]
    fn and(self, mask: Self) -> Self {
        vector!(|i| [self.0[i][0] & mask.0[i][0], self.0[i][1] & mask.0[i][1]])
    }

    #[inline(always)]
    fn replace(self, mask: Self, other: Self) -> Self {
        vector!(|i| {
            let ([a, b], [c, d], [m, n]) = (self.0[i], other.0[i], mask.0[i]);
            [a & !m | c & m, b & !n | d & n]
        })
    }

    #[inline(always)]
    fn is_zero(self) -> bool {
        let mut all = 0;
        for value in self.0.as_flattened() {
            all |= value;
        }
        all == 0
    }

    #[inline(always)]
    fn slide(self, count: usize, next: Self) -> Self {
        let mut result = self;
        for (i, pair) in result.0.iter_mut().enumerate() {
            let from = i + 2 * count;
            *pair = if from < L { self.0[from] } else { next.0[from - L] };
        }
        result
    }

    #[inline(always)]
    fn interleave(self, other: Self) -> [Self; 2] {
        let mut results = [[[0; 2]; L]; 2];
        for (i, result) in results.iter_mut().enumerate() {
            for (k, pair) in result.iter_mut().enumerate() {
                // Part of 128 bits, and pair of numbers in it
                let from = k / 4 * 4 + 2 * i + k % 4 / 2;
                *pair = [self.0[from][k % 2], other.0[from][k % 2]];
            }
        }
        results.map(Vector)
    }

    #[inline(always)]
    fn swap_halves(self) -> Self {
        vector!(|i| self.0[i ^ 2])
    }

    #[inline(always)]
    fn join_halves(self, other: Self) -> [Self; 2] {
        let mut results = [[[0; 2]; L]; 2];
        for (result, start) in results.iter_mut().zip([0, L / 2]) {
            result[..L / 2].copy_from_slice(&self.0[start..][..L / 2]);
            result[L / 2..].copy_from_slice(&other.0[start..][..L / 2]);
        }
        results.map(Vector)
    }

    #[inline(always)]
    fn arrange(self, places: &[u8; 16]) -> Self {
        let mut result = self;
        for (part, input) in result
            .0
            .as_flattened_mut()
            .chunks_exact_mut(8)
            .zip(self.0.as_flattened().chunks_exact(8))
        {
            for (i, value) in part.iter_mut().enumerate() {
                let byte = |place: u8| match place {
                    0..16 => input[usize::from(place / 2)].to_le_bytes()[usize::from(place % 2)],
                    _ => 0,
                };
                *value = i16::from_le_bytes([byte(places[2 * i]), byte(places[2 * i + 1])]);
            }
        }
        result
    }

    #[inline(always)]
    fn multiply_pairs(self, other: Self) -> Self::Ints {
        vector!(|i| {
            let ([a, b], [c, d]) = (self.0[i], other.0[i]);
            (i32::from(a) * i32::from(c)).wrapping_add(i32::from(b) * i32::from(d))
        })
    }

    #[inline(always)]
    fn multiply_high(self, other: Self) -> Self {
        vector!(|i| {
            let ([a, b], [c, d]) = (self.0[i], other.0[i]);
            let first = i32::from(a) * i32::from(c) + (1 << 14);
            let second = i32::from(b) * i32::from(d) + (1 << 14);
            [(first >> 15) as i16, (second >> 15) as i16]
        })
    }
}

#[inline(always)]
fn transpose<T: Copy + Default, const L: usize>(rows: &mut [Vector<T, L>]) {
    let rows: &mut [Vector<T, L>; L] = first_mut(rows);
    let mut columns = [Vector([T::default(); L]); L];
    for y in 0..L {
        for x in 0..L {
            columns[x].0[y] = rows[y].0[x];
        }
    }
    *rows = columns;
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;
    use crate::encode::tests::Random;
    use crate::simd::{arrange, with_all_vectors};

    #[inline(always)]
    fn check_differences<S: Simd, const W: usize>(simd: S, _: [(); W]) {
        let mut random = Random::new(1);
        let mut samples = || (0..70 * 32).map(|_| random.below(256) as u8).collect::<Vec<_>>();
        let (a, b) = (samples(), samples());
        for height in [2, 8, 30] {
            let block = Rows::<_, W>::new((&a, 67), height);
            let others = [3, 0, 70, 5].map(|start| Rows::new((&b[start..], 70), height));
            let sums = others.map(|other| {
                let rows = (0..height).map(|y| block.row(y).iter().zip(other.row(y)));
                rows.flatten().map(|(a, &b)| u32::from(a.abs_diff(b))).sum()
            });
            assert_eq!(simd.add_up_differences(block, others[0], height), sums[0], "{W}x{height}");
            let found = simd.add_up_four_differences(block, others, height);
            assert_eq!(found, sums, "{W}x{height}");
        }
    }

    #[test]
    fn differences_match() {
        with_all_vectors!(check_differences([(); 4]));
        with_all_vectors!(check_differences([(); 8]));
        with_all_vectors!(check_differences([(); 16]));
        with_all_vectors!(check_differences([(); 32]));
        with_all_vectors!(check_differences([(); 64]));
    }

    #[inline(always)]
    fn check_closest<S: Simd>(simd: S) {
        let mut random = Random::new(1);
        for i in 0..400 {
            // With few different values, several places are often the same.
            let limit = [2, 4, 256][i % 3];
            let samples: Vec<u8> = (0..20 * 8).map(|_| random.below(limit) as u8).collect();
            let block: Vec<u8> = (0..9 * 8).map(|_| random.below(limit) as u8).collect();
            let largest = if i % 5 == 0 { 1 << 16 } else { 40 };
            let prices = [0; 8].map(|_: u16| random.below(largest) as u16);
            let (block, others) = (Rows::new((&block, 9), 8), Rows::new((&samples, 20), 8));
            let expected =
                Portable::<8>.find_closest(Portable::<8>.load_block(block), others, &prices);
            assert_eq!(simd.find_closest(simd.load_block(block), others, &prices), expected);
            let sum = |i: usize| -> u32 {
                let rows = (0..8).map(|y| (block.row(y), &others.row(y)[i..]));
                let differences =
                    rows.flat_map(|(a, b)| a.iter().zip(b).map(|(a, &b)| a.abs_diff(b)));
                (u32::from(prices[i]) + differences.map(u32::from).sum::<u32>()).min(65535)
            };
            let lowest = (0..8).map(|i| (sum(i), i)).min().unwrap();
            assert_eq!((u32::from(expected.0), expected.1), lowest);
        }
    }

    #[test]
    fn closest_blocks_are_found() {
        with_all_vectors!(check_closest());
    }

    #[inline(always)]
    fn check_arrange<S: Simd, const L: usize>(simd: S, _: [(); L]) {
        if 2 * S::LANES != L {
            return;
        }
        let values: [i16; L] = std::array::from_fn(|i| 300 * i as i16 + 7);
        for (start, step) in [(0, 1), (7, -1), (-3, 1), (5, 1), (0, 2), (1, 2), (2, -1)] {
            let mut result = [1; L];
            let arranged = simd.load_shorts::<_, L>(&values).arrange(&arrange(start, step));
            arranged.store::<_, L>(&mut result);
            let expected: [i16; L] = std::array::from_fn(|i| {
                let place = start + step * (i % 8) as isize;
                if (0..8).contains(&place) {
                    values[i / 8 * 8 + place as usize]
                } else {
                    0
                }
            });
            assert_eq!(result, expected, "from {start} in steps of {step}");
        }
    }

    #[inline(always)]
    fn check_parts<S: Simd, const L: usize>(simd: S, _: [(); L]) {
        if L == 2 * S::LANES {
            let values: Vec<i16> = (0..64).collect();
            let parts = [24, 3, 40, 17].map(|start| values[start..].first_chunk().unwrap());
            let mut result = [0; L];
            simd.load_parts(&parts).store::<_, L>(&mut result);
            assert!(result.iter().eq(parts.into_iter().flatten().take(L)));
        }
    }

    #[test]
    fn parts_are_joined() {
        with_all_vectors!(check_parts([(); 8]));
        with_all_vectors!(check_parts([(); 16]));
        with_all_vectors!(check_parts([(); 32]));
    }

    #[inline(always)]
    fn check_slide<S: Simd, const L: usize>(simd: S, _: [(); L]) {
        if L == 2 * S::LANES {
            let values: Vec<i16> = (0..2 * L as i16).collect();
            let (first, next) = (&values[..L], &values[L..]);
            let (first, next) = (simd.load_shorts::<_, L>(first), simd.load_shorts::<_, L>(next));
            for count in 0..=L / 4 {
                let mut result = [0; L];
                first.slide(count, next).store::<_, L>(&mut result);
                assert_eq!(result[..], values[4 * count..][..L]);
            }
        }
    }

    #[test]
    fn vectors_slide() {
        with_all_vectors!(check_slide([(); 8]));
        with_all_vectors!(check_slide([(); 16]));
        with_all_vectors!(check_slide([(); 32]));
    }

    #[test]
    fn numbers_are_arranged() {
        with_all_vectors!(check_arrange([(); 8]));
        with_all_vectors!(check_arrange([(); 16]));
        with_all_vectors!(check_arrange([(); 32]));
    }

    #[inline(always)]
    fn check_repeated<S: Simd, const L: usize>(simd: S, _: [(); L]) {
        if L == 2 * S::LANES {
            let bytes = [1, 255, 0, 77, 128, 127, 9, 200];
            let mut result = [0u16; L];
            simd.repeat_bytes(u64::from_le_bytes(bytes)).store::<_, L>(&mut result);
            assert_eq!(result, std::array::from_fn(|i| bytes[i / 4].into()));
        }
    }

    #[test]
    fn bytes_are_repeated() {
        with_all_vectors!(check_repeated([(); 8]));
        with_all_vectors!(check_repeated([(); 16]));
        with_all_vectors!(check_repeated([(); 32]));
    }

    #[inline(always)]
    fn check_equal<S: Simd, const L: usize>(simd: S, _: [(); L]) {
        if L == 4 * S::LANES {
            let a: [u8; L] = std::array::from_fn(|i| (37 * i) as u8);
            let b: [u8; L] = std::array::from_fn(|i| a[i] ^ [0, 0, 1, 128, 255][i % 5]);
            let mut result = [7u8; L];
            simd.load_bytes(&a).is_equal(simd.load_bytes(&b)).store_start(&mut result);
            assert_eq!(result, std::array::from_fn(|i| if i % 5 < 2 { 255 } else { 0 }));
        }
    }

    #[test]
    fn equal_bytes_are_found() {
        with_all_vectors!(check_equal([(); 16]));
        with_all_vectors!(check_equal([(); 32]));
        with_all_vectors!(check_equal([(); 64]));
    }

    /// Bytes have to give the same as numbers with 16 bits.
    #[inline(always)]
    fn check_bytes<S: Simd, const L: usize>(simd: S, _: [(); L]) {
        if L != 2 * S::LANES {
            return;
        }
        let mut random = Random::new(1);
        let bytes: Vec<_> = (0..400).map(|_| random.below(256) as u8).collect();
        let shorts: Vec<_> = bytes.iter().map(|&value| u16::from(value)).collect();

        let mut outputs = ([0u8; L], [0u16; L]);
        simd.load_shorts::<_, L>(&bytes).store::<_, L>(&mut outputs.1);
        assert_eq!(outputs.1[..], shorts[..L]);
        simd.load_shorts::<_, L>(&shorts).store::<_, L>(&mut outputs.0);
        assert_eq!(outputs.0[..], bytes[..L]);

        simd.ints_from_samples(&bytes[7..]).store_samples(&mut outputs.1);
        assert_eq!(outputs.1[..L / 2], shorts[7..][..L / 2]);
        simd.ints_from_samples(&shorts[7..]).store_samples(&mut outputs.0);
        assert_eq!(outputs.0[..L / 2], bytes[7..][..L / 2]);

        check_sums_of_bytes::<S, L, 4, 8, 4>(simd, &bytes);
        check_sums_of_bytes::<S, L, 8, 16, 4>(simd, &bytes);
        check_sums_of_bytes::<S, L, 8, 16, 6>(simd, &bytes);
        check_sums_of_bytes::<S, L, 16, 24, 6>(simd, &bytes);
        check_sums_of_bytes::<S, L, 16, 24, 8>(simd, &bytes);
        check_sums_of_bytes::<S, L, 32, 40, 6>(simd, &bytes);
        check_sums_of_bytes::<S, L, 32, 40, 8>(simd, &bytes);
        check_rows_of_bytes::<S, L, 4>(simd, &bytes, &shorts);
        check_rows_of_bytes::<S, L, 8>(simd, &bytes, &shorts);
    }

    #[inline(always)]
    fn check_sums_of_bytes<
        S: Simd,
        const L: usize,
        const W: usize,
        const C: usize,
        const N: usize,
    >(
        simd: S,
        bytes: &[u8],
    ) {
        // A vector has one row or several.
        let count = L / W;
        if count == 0 || (count > 1 && W > 8) {
            return;
        }
        let numbers = [-3i8, 7, -20, 64, 50, -12, 9, -1];
        let mut factors = [simd.shorts(0); 4];
        for (factors, numbers) in factors.iter_mut().zip(numbers[..N].chunks_exact(2)) {
            *factors = simd.shorts(i16::from_le_bytes([numbers[0] as u8, numbers[1] as u8]));
        }
        // There is nothing behind the last row.
        let (stride, height) = (C + 3, count + 1);
        let rows = Rows::<_, C>::new((&bytes[..(height - 1) * stride + C], stride), height);
        let mut sums = [0i16; L];
        simd.sum_bytes::<_, W, C, N>(rows, 1, &factors).store::<_, L>(&mut sums);
        for (y, sums) in sums.chunks_exact(W).enumerate() {
            for (bytes, &sum) in rows.row(y + 1).windows(N).zip(sums) {
                let products =
                    bytes.iter().zip(&numbers).map(|(&byte, &n)| i16::from(byte) * i16::from(n));
                assert_eq!(products.sum::<i16>(), sum);
            }
        }
    }

    #[inline(always)]
    fn check_rows_of_bytes<S: Simd, const L: usize, const W: usize>(
        simd: S,
        bytes: &[u8],
        shorts: &[u16],
    ) {
        let (stride, height) = (W + 3, 2 * L / W);
        let mut outputs = (vec![0u8; height * stride], vec![0u16; height * stride]);
        let mut rows = RowsMut::<_, W>::new((&mut outputs.1, stride), height);
        simd.load_rows(Rows::<_, W>::new((bytes, stride), height), L / W).store_rows(&mut rows, 0);
        let mut rows = RowsMut::<_, W>::new((&mut outputs.0, stride), height);
        simd.load_rows(Rows::<_, W>::new((shorts, stride), height), L / W).store_rows(&mut rows, 0);
        for y in 0..height {
            let expected = if y < L / W { &bytes[(y + L / W) * stride..][..W] } else { &[0; W] };
            assert_eq!(outputs.0[y * stride..][..W], *expected);
            assert!(outputs.1[y * stride..][..W]
                .iter()
                .zip(expected)
                .all(|(&a, &b)| a == b.into()));
        }
    }

    #[test]
    fn bytes_are_like_larger_numbers() {
        with_all_vectors!(check_bytes([(); 8]));
        with_all_vectors!(check_bytes([(); 16]));
        with_all_vectors!(check_bytes([(); 32]));
    }
}
