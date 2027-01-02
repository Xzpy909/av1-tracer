//! Two vectors that stand for a larger one, for processors without instructions for 256 bits.

use super::{first_mut, Bytes, Floats, Ints, Mask, Rows, RowsMut, Short, Shorts, Simd};
use std::ops::{Add, Mul, Neg, Sub};

/// Two vectors with 128 bits, or the instructions for them.
#[derive(Clone, Copy)]
pub(crate) struct Twice<T>(pub T, pub T);

impl<S: Simd> Simd for Twice<S> {
    const LANES: usize = 2 * S::LANES;
    const LIMITS_BYTES: bool = S::LIMITS_BYTES;
    const IS_PORTABLE: bool = S::IS_PORTABLE;
    const IS_TWICE: bool = true;
    const PAIRS_ARE_FREE: bool = S::PAIRS_ARE_FREE;
    type Floats = Twice<S::Floats>;
    type Ints = Twice<S::Ints>;
    type Shorts = Twice<S::Shorts>;
    type Bytes = Twice<S::Bytes>;
    type Mask = Twice<S::Mask>;
    type Block = S::Block;
    type Four = S;
    type Eight = Self;

    #[inline(always)]
    fn four(self) -> S {
        self.0
    }

    #[inline(always)]
    fn eight(self) -> Self {
        self
    }

    #[inline(always)]
    fn floats(self, value: f32) -> Self::Floats {
        Twice(self.0.floats(value), self.1.floats(value))
    }

    #[inline(always)]
    fn load_floats(self, values: &[f32]) -> Self::Floats {
        Twice(self.0.load_floats(values), self.1.load_floats(&values[S::LANES..]))
    }

    #[inline(always)]
    fn repeat_floats<const GROUP: usize>(self, values: &[f32]) -> Self::Floats {
        let (first, second) = values.split_at(S::LANES / GROUP);
        Twice(self.0.repeat_floats::<GROUP>(first), self.1.repeat_floats::<GROUP>(second))
    }

    #[inline(always)]
    fn floats_from_ints(self, values: Self::Ints) -> Self::Floats {
        Twice(self.0.floats_from_ints(values.0), self.1.floats_from_ints(values.1))
    }

    #[inline(always)]
    fn ints(self, value: i32) -> Self::Ints {
        Twice(self.0.ints(value), self.1.ints(value))
    }

    #[inline(always)]
    fn load_ints(self, values: &[i32]) -> Self::Ints {
        Twice(self.0.load_ints(values), self.1.load_ints(&values[S::LANES..]))
    }

    #[inline(always)]
    fn floats_from_shorts(self, values: &[i16]) -> Self::Floats {
        let last = &values[S::LANES..];
        Twice(self.0.floats_from_shorts(values), self.1.floats_from_shorts(last))
    }

    #[inline(always)]
    fn ints_from_samples<T: Short>(self, values: &[T]) -> Self::Ints {
        let last = &values[S::LANES..];
        Twice(self.0.ints_from_samples(values), self.1.ints_from_samples(last))
    }

    #[inline(always)]
    fn short_pairs(self, first: i16, second: i16) -> Self::Shorts {
        Twice(self.0.short_pairs(first, second), self.1.short_pairs(first, second))
    }

    #[inline(always)]
    fn repeat_bytes(self, bytes: u64) -> Self::Shorts {
        // A vector uses a byte for every 4 numbers with 16 bits.
        Twice(self.0.repeat_bytes(bytes), self.1.repeat_bytes(bytes >> (4 * S::LANES)))
    }

    #[inline(always)]
    fn repeat_in_bytes(self, bytes: u64) -> Self::Bytes {
        // A vector uses a byte for every 4 of its own.
        Twice(self.0.repeat_in_bytes(bytes), self.1.repeat_in_bytes(bytes >> (8 * S::LANES)))
    }

    #[inline(always)]
    fn load_shorts<T: Short, const N: usize>(self, values: &[T]) -> Self::Shorts {
        assert!(N == 16);
        Twice(self.0.load_shorts::<T, 8>(values), self.1.load_shorts::<T, 8>(&values[8..]))
    }

    #[inline(always)]
    fn sum_bytes<T: Short, const W: usize, const C: usize, const N: usize>(
        self,
        rows: Rows<T, C>,
        y: usize,
        factors: &[Self::Shorts; 4],
        start: i16,
    ) -> Self::Shorts {
        let (first, second) = (factors.map(|both| both.0), factors.map(|both| both.1));
        if W == 16 {
            // Each vector has a half of the row.
            let row = rows.columns::<24>(0).row(y);
            let [first, second] = self.0.sum_bytes_twice::<T, N>(row, &first, start);
            return Twice(first, second);
        }
        let last = self.1.sum_bytes::<T, W, C, N>(rows, y + 8 / W, &second, start);
        Twice(self.0.sum_bytes::<T, W, C, N>(rows, y, &first, start), last)
    }

    #[inline(always)]
    fn mix(
        self,
        pairs: &[[Self::Shorts; 2]],
        factors: &[Self::Shorts],
        steps: (i32, u32),
    ) -> Self::Shorts {
        let count = pairs.len();
        let (pairs, factors) = (split_pairs(self, pairs), split(self, factors));
        let first = self.0.mix(&pairs[0][..count], &factors[0][..count], steps);
        Twice(first, self.1.mix(&pairs[1][..count], &factors[1][..count], steps))
    }

    #[inline(always)]
    fn mix_halves(
        self,
        pairs: &[[Self::Shorts; 2]],
        [first, second]: [&[Self::Shorts]; 2],
        steps: (i32, u32),
    ) -> Self::Shorts {
        let count = pairs.len();
        let (pairs, first, second) =
            (split_pairs(self, pairs), split(self, first), split(self, second));
        let factors = [0, 1].map(|half| [&first[half][..count], &second[half][..count]]);
        Twice(
            self.0.mix_halves(&pairs[0][..count], factors[0], steps),
            self.1.mix_halves(&pairs[1][..count], factors[1], steps),
        )
    }

    #[inline(always)]
    fn bytes(self, value: u8) -> Self::Bytes {
        Twice(self.0.bytes(value), self.1.bytes(value))
    }

    #[inline(always)]
    fn bytes_of(self, numbers: [u64; 2]) -> Self::Bytes {
        Twice(self.0.bytes_of(numbers), self.1.bytes_of(numbers))
    }

    #[inline(always)]
    fn load_bytes<T: Short>(self, values: &[T]) -> Self::Bytes {
        Twice(self.0.load_bytes(values), self.1.load_bytes(&values[4 * S::LANES..]))
    }

    #[inline(always)]
    fn load_rows_of_bytes<T: Short, const W: usize, const B: usize>(
        self,
        rows: Rows<T, W, B>,
        y: usize,
    ) -> Self::Bytes {
        let first = self.0.load_rows_of_bytes(rows, y);
        Twice(first, self.1.load_rows_of_bytes(rows, y + 4 * S::LANES / W))
    }

    #[inline(always)]
    fn load_line<T: Short>(self, values: &[T]) -> Self::Shorts {
        Twice(self.0.load_line(values), self.1.load_line(&values[2 * S::LANES..]))
    }

    #[inline(always)]
    fn load_rows<T: Short, const W: usize, const B: usize>(
        self,
        rows: Rows<T, W, B>,
        y: usize,
    ) -> Self::Shorts {
        Twice(self.0.load_rows(rows, y), self.1.load_rows(rows, y + 2 * S::LANES / W))
    }

    #[inline(always)]
    fn shorts_from_ints(self, values: &[i32]) -> Self::Shorts {
        Twice(self.0.shorts_from_ints(values), self.1.shorts_from_ints(&values[8..]))
    }

    #[inline(always)]
    fn spread(self, values: S::Shorts) -> Self::Shorts {
        Twice(values, values.swap_halves())
    }

    #[inline(always)]
    fn gather(self, values: Self::Shorts) -> S::Shorts {
        values.0.swap_halves().slide(1, values.1)
    }

    #[inline(always)]
    fn load_parts<T: Short>(self, parts: &[&[T; 8]]) -> Self::Shorts {
        Twice(self.0.load_parts(parts), self.1.load_parts(&parts[S::LANES / 4..]))
    }

    #[inline(always)]
    fn load_block(self, rows: Rows<u8, 8>) -> S::Block {
        self.0.load_block(rows)
    }

    #[inline(always)]
    fn find_closest(
        self,
        block: S::Block,
        others: Rows<u8, 16>,
        prices: &[u16; 8],
    ) -> (u16, usize) {
        self.0.find_closest(block, others, prices)
    }

    #[inline(always)]
    fn add_up_differences<const W: usize>(
        self,
        a: Rows<u8, W>,
        b: Rows<u8, W>,
        height: usize,
    ) -> u32 {
        self.0.add_up_differences(a, b, height)
    }

    #[inline(always)]
    fn add_up_four_differences<const W: usize>(
        self,
        block: Rows<u8, W>,
        others: [Rows<u8, W>; 4],
        height: usize,
    ) -> [u32; 4] {
        self.0.add_up_four_differences(block, others, height)
    }
}

/// The first and the second halves of up to 4 vectors.
#[inline(always)]
fn split<S: Simd>(simd: Twice<S>, vectors: &[Twice<S::Shorts>]) -> [[S::Shorts; 4]; 2] {
    let mut halves = [[simd.0.shorts(0); 4]; 2];
    for (i, vector) in vectors.iter().enumerate() {
        (halves[0][i], halves[1][i]) = (vector.0, vector.1);
    }
    halves
}

/// The same for pairs of vectors.
#[inline(always)]
fn split_pairs<S: Simd>(
    simd: Twice<S>,
    pairs: &[[Twice<S::Shorts>; 2]],
) -> [[[S::Shorts; 2]; 4]; 2] {
    let mut halves = [[[simd.0.shorts(0); 2]; 4]; 2];
    for (i, [a, b]) in pairs.iter().enumerate() {
        (halves[0][i], halves[1][i]) = ([a.0, b.0], [a.1, b.1]);
    }
    halves
}

impl<T: Add<Output = T>> Add for Twice<T> {
    type Output = Self;
    #[inline(always)]
    fn add(self, other: Self) -> Self {
        Twice(self.0 + other.0, self.1 + other.1)
    }
}

impl<T: Sub<Output = T>> Sub for Twice<T> {
    type Output = Self;
    #[inline(always)]
    fn sub(self, other: Self) -> Self {
        Twice(self.0 - other.0, self.1 - other.1)
    }
}

impl<T: Neg<Output = T>> Neg for Twice<T> {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        Twice(-self.0, -self.1)
    }
}

impl<T: Mul<Output = T>> Mul for Twice<T> {
    type Output = Self;
    #[inline(always)]
    fn mul(self, other: Self) -> Self {
        Twice(self.0 * other.0, self.1 * other.1)
    }
}

impl<T: Mul<f32, Output = T>> Mul<f32> for Twice<T> {
    type Output = Self;
    #[inline(always)]
    fn mul(self, factor: f32) -> Self {
        Twice(self.0 * factor, self.1 * factor)
    }
}

impl<T: Mul<i32, Output = T>> Mul<i32> for Twice<T> {
    type Output = Self;
    #[inline(always)]
    fn mul(self, factor: i32) -> Self {
        Twice(self.0 * factor, self.1 * factor)
    }
}

impl<T: Floats> Floats for Twice<T> {
    type Ints = Twice<T::Ints>;

    #[inline(always)]
    fn to_bits(self) -> Self::Ints {
        Twice(self.0.to_bits(), self.1.to_bits())
    }

    #[inline(always)]
    fn round(self) -> Self::Ints {
        Twice(self.0.round(), self.1.round())
    }

    #[inline(always)]
    fn abs(self) -> Self {
        Twice(self.0.abs(), self.1.abs())
    }

    #[inline(always)]
    fn min(self, other: Self) -> Self {
        Twice(self.0.min(other.0), self.1.min(other.1))
    }

    #[inline(always)]
    fn is_above(self, other: Self) -> Twice<<T::Ints as Ints>::Mask> {
        Twice(self.0.is_above(other.0), self.1.is_above(other.1))
    }

    #[inline(always)]
    fn only(self, mask: Twice<<T::Ints as Ints>::Mask>) -> Self {
        Twice(self.0.only(mask.0), self.1.only(mask.1))
    }

    #[inline(always)]
    fn store(self, output: &mut [f32]) {
        self.0.store(output);
        self.1.store(&mut output[4..]);
    }

    #[inline(always)]
    fn transpose(rows: &mut [Self]) {
        transpose(rows, T::transpose);
    }
}

impl<T: Ints> Ints for Twice<T> {
    type Shorts = Twice<T::Shorts>;
    type Mask = Twice<T::Mask>;

    #[inline(always)]
    fn store(self, output: &mut [i32]) {
        self.0.store(output);
        self.1.store(&mut output[4..]);
    }

    #[inline(always)]
    fn shift_right(self, bits: u32) -> Self {
        Twice(self.0.shift_right(bits), self.1.shift_right(bits))
    }

    #[inline(always)]
    fn max(self, other: Self) -> Self {
        Twice(self.0.max(other.0), self.1.max(other.1))
    }

    #[inline(always)]
    fn is_above(self, other: Self) -> Self::Mask {
        Twice(self.0.is_above(other.0), self.1.is_above(other.1))
    }

    #[inline(always)]
    fn replace(self, mask: Self::Mask, other: Self) -> Self {
        Twice(self.0.replace(mask.0, other.0), self.1.replace(mask.1, other.1))
    }

    #[inline(always)]
    fn clamp(self, lowest: i32, highest: i32) -> Self {
        Twice(self.0.clamp(lowest, highest), self.1.clamp(lowest, highest))
    }

    #[inline(always)]
    fn offset(self, value: i32) -> Self {
        Twice(self.0.offset(value), self.1.offset(value))
    }

    #[inline(always)]
    fn transpose(rows: &mut [Self]) {
        transpose(rows, T::transpose);
    }

    #[inline(always)]
    fn sum(self) -> i32 {
        (self.0 + self.1).sum()
    }

    #[inline(always)]
    fn add_neighbors(self, other: Self) -> Self {
        Twice(self.0.add_neighbors(other.0), self.1.add_neighbors(other.1))
    }

    #[inline(always)]
    fn store_samples<S: Short>(self, output: &mut [S]) {
        self.0.store_samples(output);
        self.1.store_samples(&mut output[4..]);
    }

    #[inline(always)]
    fn store_shorts(self, output: &mut [i16]) {
        self.0.store_shorts(output);
        self.1.store_shorts(&mut output[4..]);
    }

    #[inline(always)]
    fn pack(self, other: Self) -> Self::Shorts {
        Twice(self.0.pack(other.0), self.1.pack(other.1))
    }

    #[inline(always)]
    fn shift_and_alternate(self, other: Self, bits: u32) -> Self::Shorts {
        let last = self.1.shift_and_alternate(other.1, bits);
        Twice(self.0.shift_and_alternate(other.0, bits), last)
    }
}

impl<T: Mask> Mask for Twice<T> {
    #[inline(always)]
    fn and(self, other: Self) -> Self {
        Twice(self.0.and(other.0), self.1.and(other.1))
    }

    #[inline(always)]
    fn bits(self) -> u32 {
        self.0.bits() | self.1.bits() << 4
    }
}

impl<T: Shorts> Shorts for Twice<T> {
    type Ints = Twice<T::Ints>;

    #[inline(always)]
    fn store<S: Short, const N: usize>(self, output: &mut [S]) {
        assert!(N == 16);
        self.0.store::<S, 8>(output);
        self.1.store::<S, 8>(&mut output[8..]);
    }

    #[inline(always)]
    fn store_line<S: Short>(self, output: &mut [S]) {
        self.0.store_line(output);
        self.1.store_line(&mut output[8..]);
    }

    #[inline(always)]
    fn store_start<S: Short>(self, output: &mut [S]) {
        let (first, last) = output.split_at_mut(output.len().min(8));
        self.0.store_start(first);
        if !last.is_empty() {
            self.1.store_start(last);
        }
    }

    #[inline(always)]
    fn store_rows<S: Short, const W: usize, const B: usize>(
        self,
        rows: &mut RowsMut<S, W, B>,
        y: usize,
    ) {
        self.0.store_rows(rows, y);
        self.1.store_rows(rows, y + 8 / W);
    }

    #[inline(always)]
    fn clamp(self, lowest: i16, highest: i16) -> Self {
        Twice(self.0.clamp(lowest, highest), self.1.clamp(lowest, highest))
    }

    #[inline(always)]
    fn add_and_limit(self, other: Self) -> Self {
        Twice(self.0.add_and_limit(other.0), self.1.add_and_limit(other.1))
    }

    #[inline(always)]
    fn subtract_and_limit(self, other: Self) -> Self {
        Twice(self.0.subtract_and_limit(other.0), self.1.subtract_and_limit(other.1))
    }

    #[inline(always)]
    fn shift_right(self, bits: u32) -> Self {
        Twice(self.0.shift_right(bits), self.1.shift_right(bits))
    }

    #[inline(always)]
    fn shift_right_unsigned(self, bits: u32) -> Self {
        Twice(self.0.shift_right_unsigned(bits), self.1.shift_right_unsigned(bits))
    }

    #[inline(always)]
    fn abs(self) -> Self {
        Twice(self.0.abs(), self.1.abs())
    }

    #[inline(always)]
    fn min(self, other: Self) -> Self {
        Twice(self.0.min(other.0), self.1.min(other.1))
    }

    #[inline(always)]
    fn max(self, other: Self) -> Self {
        Twice(self.0.max(other.0), self.1.max(other.1))
    }

    #[inline(always)]
    fn min_unsigned(self, other: Self) -> Self {
        Twice(self.0.min_unsigned(other.0), self.1.min_unsigned(other.1))
    }

    #[inline(always)]
    fn reduce(self, other: Self) -> Self {
        Twice(self.0.reduce(other.0), self.1.reduce(other.1))
    }

    #[inline(always)]
    fn negate_with(self, other: Self) -> Self {
        Twice(self.0.negate_with(other.0), self.1.negate_with(other.1))
    }

    #[inline(always)]
    fn distance(self, other: Self) -> Self {
        Twice(self.0.distance(other.0), self.1.distance(other.1))
    }

    #[inline(always)]
    fn limit_size(self, size: Self, limit: Self) -> Self {
        let first = self.0.limit_size(size.0, limit.0);
        Twice(first, self.1.limit_size(size.1, limit.1))
    }

    #[inline(always)]
    fn multiply(self, other: Self) -> Self {
        Twice(self.0.multiply(other.0), self.1.multiply(other.1))
    }

    #[inline(always)]
    fn is_above(self, other: Self) -> Self {
        Twice(self.0.is_above(other.0), self.1.is_above(other.1))
    }

    #[inline(always)]
    fn and(self, mask: Self) -> Self {
        Twice(self.0.and(mask.0), self.1.and(mask.1))
    }

    #[inline(always)]
    fn replace(self, mask: Self, other: Self) -> Self {
        Twice(self.0.replace(mask.0, other.0), self.1.replace(mask.1, other.1))
    }

    #[inline(always)]
    fn is_zero(self) -> bool {
        self.0.is_zero() && self.1.is_zero()
    }

    #[inline(always)]
    fn slide(self, count: usize, next: Self) -> Self {
        match count {
            0..=2 => Twice(self.0.slide(count, self.1), self.1.slide(count, next.0)),
            _ => Twice(self.1.slide(count - 2, next.0), next.0.slide(count - 2, next.1)),
        }
    }

    #[inline(always)]
    fn interleave(self, other: Self) -> [Self; 2] {
        let ([a, b], [c, d]) = (self.0.interleave(other.0), self.1.interleave(other.1));
        [Twice(a, c), Twice(b, d)]
    }

    #[inline(always)]
    fn pair(self, other: Self) -> [Self; 2] {
        let ([a, b], [c, d]) = (self.0.pair(other.0), self.1.pair(other.1));
        [Twice(a, c), Twice(b, d)]
    }

    #[inline(always)]
    fn swap_halves(self) -> Self {
        Twice(self.0.swap_halves(), self.1.swap_halves())
    }

    #[inline(always)]
    fn swap_neighbors(self) -> Self {
        Twice(self.0.swap_neighbors(), self.1.swap_neighbors())
    }

    #[inline(always)]
    fn reverse_bytes(self) -> Self {
        Twice(self.0.reverse_bytes(), self.1.reverse_bytes())
    }

    #[inline(always)]
    fn join_halves(self, other: Self) -> [Self; 2] {
        [Twice(self.0, other.0), Twice(self.1, other.1)]
    }

    #[inline(always)]
    fn multiply_pairs(self, other: Self) -> Self::Ints {
        Twice(self.0.multiply_pairs(other.0), self.1.multiply_pairs(other.1))
    }

    #[inline(always)]
    fn multiply_high(self, other: Self) -> Self {
        Twice(self.0.multiply_high(other.0), self.1.multiply_high(other.1))
    }

    #[inline(always)]
    fn average(self, other: Self) -> Self {
        Twice(self.0.average(other.0), self.1.average(other.1))
    }
}

/// Turns 8 rows into columns with a function for 4 rows.
#[inline(always)]
fn transpose<T: Copy>(rows: &mut [Twice<T>], transpose4: impl Fn(&mut [T])) {
    let rows: &mut [Twice<T>; 8] = first_mut(rows);
    let [a, b, c, d, e, f, g, h] = *rows;
    let (mut upper_left, mut upper_right) = ([a.0, b.0, c.0, d.0], [a.1, b.1, c.1, d.1]);
    let (mut lower_left, mut lower_right) = ([e.0, f.0, g.0, h.0], [e.1, f.1, g.1, h.1]);
    transpose4(&mut upper_left);
    transpose4(&mut upper_right);
    transpose4(&mut lower_left);
    transpose4(&mut lower_right);
    for i in 0..4 {
        rows[i] = Twice(upper_left[i], lower_left[i]);
        rows[i + 4] = Twice(upper_right[i], lower_right[i]);
    }
}

impl<T: Bytes> Bytes for Twice<T> {
    type Shorts = Twice<T::Shorts>;

    #[inline(always)]
    fn pack([first, second]: [Self::Shorts; 2]) -> Self {
        Twice(T::pack([first.0, second.0]), T::pack([first.1, second.1]))
    }

    #[inline(always)]
    fn to_shorts(self) -> Self::Shorts {
        Twice(self.0.to_shorts(), self.1.to_shorts())
    }

    #[inline(always)]
    fn from_shorts(values: Self::Shorts) -> Self {
        Twice(T::from_shorts(values.0), T::from_shorts(values.1))
    }

    #[inline(always)]
    fn store_start<S: Short>(self, output: &mut [S]) {
        let (first, last) = output.split_at_mut(output.len().min(16));
        self.0.store_start(first);
        if !last.is_empty() {
            self.1.store_start(last);
        }
    }

    #[inline(always)]
    fn store_rows<S: Short, const W: usize, const B: usize>(
        self,
        rows: &mut RowsMut<S, W, B>,
        y: usize,
    ) {
        self.0.store_rows(rows, y);
        self.1.store_rows(rows, y + 16 / W);
    }

    #[inline(always)]
    fn add_and_limit(self, other: Self) -> Self {
        Twice(self.0.add_and_limit(other.0), self.1.add_and_limit(other.1))
    }

    #[inline(always)]
    fn add_and_limit_unsigned(self, other: Self) -> Self {
        let first = self.0.add_and_limit_unsigned(other.0);
        Twice(first, self.1.add_and_limit_unsigned(other.1))
    }

    #[inline(always)]
    fn subtract_and_limit(self, other: Self) -> Self {
        Twice(self.0.subtract_and_limit(other.0), self.1.subtract_and_limit(other.1))
    }

    #[inline(always)]
    fn abs(self) -> Self {
        Twice(self.0.abs(), self.1.abs())
    }

    #[inline(always)]
    fn min(self, other: Self) -> Self {
        Twice(self.0.min(other.0), self.1.min(other.1))
    }

    #[inline(always)]
    fn max(self, other: Self) -> Self {
        Twice(self.0.max(other.0), self.1.max(other.1))
    }

    #[inline(always)]
    fn min_unsigned(self, other: Self) -> Self {
        Twice(self.0.min_unsigned(other.0), self.1.min_unsigned(other.1))
    }

    #[inline(always)]
    fn max_unsigned(self, other: Self) -> Self {
        Twice(self.0.max_unsigned(other.0), self.1.max_unsigned(other.1))
    }

    #[inline(always)]
    fn reduce(self, other: Self) -> Self {
        Twice(self.0.reduce(other.0), self.1.reduce(other.1))
    }

    #[inline(always)]
    fn shift_right(self, bits: u32) -> Self {
        Twice(self.0.shift_right(bits), self.1.shift_right(bits))
    }

    #[inline(always)]
    fn shift_right_unsigned(self, bits: u32) -> Self {
        Twice(self.0.shift_right_unsigned(bits), self.1.shift_right_unsigned(bits))
    }

    #[inline(always)]
    fn average(self, other: Self) -> Self {
        Twice(self.0.average(other.0), self.1.average(other.1))
    }

    #[inline(always)]
    fn negate_with(self, other: Self) -> Self {
        Twice(self.0.negate_with(other.0), self.1.negate_with(other.1))
    }

    #[inline(always)]
    fn distance(self, other: Self) -> Self {
        Twice(self.0.distance(other.0), self.1.distance(other.1))
    }

    #[inline(always)]
    fn limit_size(self, size: Self, limit: Self) -> Self {
        let first = self.0.limit_size(size.0, limit.0);
        Twice(first, self.1.limit_size(size.1, limit.1))
    }

    #[inline(always)]
    fn is_equal(self, other: Self) -> Self {
        Twice(self.0.is_equal(other.0), self.1.is_equal(other.1))
    }

    #[inline(always)]
    fn is_at_most(self, limit: Self) -> Self {
        Twice(self.0.is_at_most(limit.0), self.1.is_at_most(limit.1))
    }

    #[inline(always)]
    fn and(self, mask: Self) -> Self {
        Twice(self.0.and(mask.0), self.1.and(mask.1))
    }

    #[inline(always)]
    fn replace(self, mask: Self, other: Self) -> Self {
        Twice(self.0.replace(mask.0, other.0), self.1.replace(mask.1, other.1))
    }

    #[inline(always)]
    fn interleave(self, other: Self) -> [Self; 2] {
        let ([a, b], [c, d]) = (self.0.interleave(other.0), self.1.interleave(other.1));
        [Twice(a, c), Twice(b, d)]
    }

    #[inline(always)]
    fn transpose(mut rows: [Self; 8]) -> [Self; 8] {
        let first = T::transpose(rows.map(|row| row.0));
        let second = T::transpose(rows.map(|row| row.1));
        for i in 0..8 {
            rows[i] = Twice(first[i], second[i]);
        }
        rows
    }

    #[inline(always)]
    fn widen(self) -> [Self::Shorts; 2] {
        let ([a, b], [c, d]) = (self.0.widen(), self.1.widen());
        [Twice(a, c), Twice(b, d)]
    }

    #[inline(always)]
    fn narrow([first, second]: [Self::Shorts; 2]) -> Self {
        Twice(T::narrow([first.0, second.0]), T::narrow([first.1, second.1]))
    }

    #[inline(always)]
    fn narrow_and_clamp([first, second]: [Self::Shorts; 2]) -> Self {
        let [low, high] = [[first.0, second.0], [first.1, second.1]].map(T::narrow_and_clamp);
        Twice(low, high)
    }

    #[inline(always)]
    fn mix(self, other: Self, factors: [u8; 2]) -> [Self::Shorts; 2] {
        let ([a, b], [c, d]) = (self.0.mix(other.0, factors), self.1.mix(other.1, factors));
        [Twice(a, c), Twice(b, d)]
    }

    #[inline(always)]
    fn look_up(self, places: Self) -> Self {
        Twice(self.0.look_up(places.0), self.1.look_up(places.1))
    }

    #[inline(always)]
    fn multiply_pairs(self, factors: Self) -> Self::Shorts {
        Twice(self.0.multiply_pairs(factors.0), self.1.multiply_pairs(factors.1))
    }
}
