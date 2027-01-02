//! Numbers of several rows or columns that go through a transform side by side.

use crate::simd::{Ints, RowsMut, Short, Shorts, Simd};

/// Numbers that a transform can work with. Factors are 4096 times as large as what they stand for.
/// Sums have up to `range` bits, sign included. Larger ones become the closest number that does not
/// need more.
pub(super) trait Numbers: Copy {
    fn add(self, other: Self, range: u32) -> Self;
    fn subtract(self, other: Self, range: u32) -> Self;
    fn scale(self, factor: i32) -> Self;
    /// Multiplies both numbers with two factors for each result, and adds the products.
    fn mix(self, other: Self, factors: [[i32; 2]; 2]) -> [Self; 2];
    /// The same for four numbers and results.
    fn mix_four(numbers: [Self; 4], factors: [[i32; 4]; 4]) -> [Self; 4];
}

/// Numbers with 32 bits.
#[derive(Clone, Copy)]
pub(super) struct Large<I>(pub I);

/// Divides by a power of two.
#[inline(always)]
pub(super) fn round<I: Ints>(values: I, shift: u32) -> I {
    values.offset((1 << shift) >> 1).shift_right(shift)
}

/// Keeps numbers within some bits, sign included.
#[inline(always)]
pub(super) fn limit<I: Ints>(values: I, bits: u32) -> I {
    values.clamp(-1 << (bits - 1), (1 << (bits - 1)) - 1)
}

impl<I: Ints> Numbers for Large<I> {
    #[inline(always)]
    fn add(self, other: Self, range: u32) -> Self {
        Large(limit(self.0 + other.0, range))
    }

    #[inline(always)]
    fn subtract(self, other: Self, range: u32) -> Self {
        Large(limit(self.0 - other.0, range))
    }

    #[inline(always)]
    fn scale(self, factor: i32) -> Self {
        Large(round(self.0 * factor, 12))
    }

    #[inline(always)]
    fn mix(self, other: Self, [first, second]: [[i32; 2]; 2]) -> [Self; 2] {
        let first = self.0 * first[0] + other.0 * first[1];
        let second = self.0 * second[0] + other.0 * second[1];
        [Large(round(first, 12)), Large(round(second, 12))]
    }

    #[inline(always)]
    fn mix_four([a, b, c, d]: [Self; 4], factors: [[i32; 4]; 4]) -> [Self; 4] {
        let mut results = [a; 4];
        for (result, [first, second, third, fourth]) in results.iter_mut().zip(factors) {
            let sum = a.0 * first + b.0 * second + c.0 * third + d.0 * fourth;
            *result = Large(round(sum, 12));
        }
        results
    }
}

/// Numbers with 16 bits. All sums have that many, whatever their range is.
pub(super) trait Small: Numbers {
    type Simd: Simd;

    fn repeat(simd: Self::Simd, value: i16) -> Self;
    fn load<const L: usize>(simd: Self::Simd, values: &[i16; L]) -> Self;
    /// Loads numbers with 32 bits. Those that need more than 16 become the closest number that does
    /// not.
    fn load_ints<const L: usize>(simd: Self::Simd, values: &[i32; L]) -> Self;
    /// Replaces numbers with zeros.
    fn clear<const L: usize>(simd: Self::Simd, values: &mut [i32; L]);
    /// Divides by a power of two, which is not one.
    fn divide(self, shift: u32) -> Self;
    /// Adds the absolute values of other numbers.
    fn add_absolute(self, other: Self) -> Self;
    /// Whether all numbers are below a limit.
    fn is_below(self, limit: i16) -> bool;
    /// Turns rows into columns, and stores them.
    fn store_columns<const L: usize>(rows: &[Self; L], output: RowsMut<i16, L>);
    /// Adds the numbers to samples.
    fn add_to<T: Short, const L: usize>(self, samples: &mut [T; L], max: i16);
}

/// A vector full of them.
#[derive(Clone, Copy)]
pub(super) struct Full<S: Simd>(S, S::Shorts);

/// A vector whose parts with 128 bits have only 4 of them, in the first half. All products fit into
/// one vector then.
#[derive(Clone, Copy)]
pub(super) struct Spread<S: Simd>(S, S::Shorts);

/// How sums of products are divided: what is added for rounding, and the number of bits.
const DIVISION: (i32, u32) = (1 << 11, 12);

/// Repeats two factors in turns.
#[inline(always)]
fn both<S: Simd>(simd: S, factors: [i32; 2]) -> S::Shorts {
    simd.short_pairs(factors[0] as i16, factors[1] as i16)
}

/// What is the same for both kinds of vectors.
macro_rules! small_numbers {
    () => {
        #[inline(always)]
        fn add(self, other: Self, _: u32) -> Self {
            Self(self.0, self.1.add_and_limit(other.1))
        }

        #[inline(always)]
        fn subtract(self, other: Self, _: u32) -> Self {
            Self(self.0, self.1.subtract_and_limit(other.1))
        }

        #[inline(always)]
        fn scale(self, factor: i32) -> Self {
            Self(self.0, self.1.multiply_high(self.0.shorts((factor * 8) as i16)))
        }
    };
}

macro_rules! small_vectors {
    () => {
        type Simd = S;

        #[inline(always)]
        fn repeat(simd: S, value: i16) -> Self {
            Self(simd, simd.shorts(value))
        }

        #[inline(always)]
        fn clear<const L: usize>(simd: S, values: &mut [i32; L]) {
            for values in values.chunks_exact_mut(S::LANES) {
                simd.ints(0).store(values);
            }
        }

        #[inline(always)]
        fn divide(self, shift: u32) -> Self {
            Self(self.0, self.1.multiply_high(self.0.shorts(1 << (15 - shift))))
        }

        #[inline(always)]
        fn add_absolute(self, other: Self) -> Self {
            // The lowest number has no absolute value with 16 bits.
            let values = other.1.max(self.0.shorts(-i16::MAX)).abs();
            Self(self.0, self.1.add_and_limit(values))
        }

        #[inline(always)]
        fn is_below(self, limit: i16) -> bool {
            self.1.is_above(self.0.shorts(limit - 1)).is_zero()
        }
    };
}

impl<S: Simd> Numbers for Full<S> {
    small_numbers!();

    #[inline(always)]
    fn mix(self, other: Self, [first, second]: [[i32; 2]; 2]) -> [Self; 2] {
        let (simd, pairs) = (self.0, [self.1.pair(other.1)]);
        let first = simd.mix(&pairs, &[both(simd, first)], DIVISION);
        [Full(simd, first), Full(simd, simd.mix(&pairs, &[both(simd, second)], DIVISION))]
    }

    #[inline(always)]
    fn mix_four([a, b, c, d]: [Self; 4], factors: [[i32; 4]; 4]) -> [Self; 4] {
        let (simd, pairs) = (a.0, [a.1.pair(b.1), c.1.pair(d.1)]);
        let mut results = [a; 4];
        for (result, [first, second, third, fourth]) in results.iter_mut().zip(factors) {
            let factors = [both(simd, [first, second]), both(simd, [third, fourth])];
            result.1 = simd.mix(&pairs, &factors, DIVISION);
        }
        results
    }
}

impl<S: Simd> Small for Full<S> {
    small_vectors!();

    #[inline(always)]
    fn load<const L: usize>(simd: S, values: &[i16; L]) -> Self {
        Full(simd, simd.load_shorts::<_, L>(values))
    }

    #[inline(always)]
    fn load_ints<const L: usize>(simd: S, values: &[i32; L]) -> Self {
        Full(simd, simd.shorts_from_ints(values))
    }

    #[inline(always)]
    fn store_columns<const L: usize>(rows: &[Self; L], mut output: RowsMut<i16, L>) {
        assert!(L == 8 || L == 16);
        let mut rows = *rows;
        // Taking numbers from two rows in turns, three times, turns 8 rows into columns, in both
        // halves of the vectors.
        for rows in rows.chunks_exact_mut(8) {
            for _ in 0..3 {
                let mut results = [rows[0]; 8];
                for i in 0..4 {
                    [results[2 * i].1, results[2 * i + 1].1] = rows[i].1.interleave(rows[i + 4].1);
                }
                rows.copy_from_slice(&results);
            }
        }
        if L == 8 {
            for (i, row) in rows.iter().enumerate() {
                row.1.store::<_, L>(output.row(i));
            }
            return;
        }
        for i in 0..8 {
            let [first, second] = rows[i].1.join_halves(rows[i + 8].1);
            first.store::<_, L>(output.row(i));
            second.store::<_, L>(output.row(i + 8));
        }
    }

    #[inline(always)]
    fn add_to<T: Short, const L: usize>(self, samples: &mut [T; L], max: i16) {
        add_to_samples::<_, T, L>(self.0, self.1, samples, max);
    }
}

impl<S: Simd> Numbers for Spread<S> {
    small_numbers!();

    #[inline(always)]
    fn mix(self, other: Self, [first, second]: [[i32; 2]; 2]) -> [Self; 2] {
        let (simd, pairs) = (self.0, [self.1.pair(other.1)]);
        let factors: [&[S::Shorts]; 2] = [&[both(simd, first)], &[both(simd, second)]];
        let results = simd.mix_halves(&pairs, factors, DIVISION);
        [Spread(simd, results), Spread(simd, results.swap_halves())]
    }

    #[inline(always)]
    fn mix_four([a, b, c, d]: [Self; 4], factors: [[i32; 4]; 4]) -> [Self; 4] {
        let (simd, pairs) = (a.0, [a.1.pair(b.1), c.1.pair(d.1)]);
        let mut lists = [[simd.shorts(0); 2]; 4];
        for (list, [first, second, third, fourth]) in lists.iter_mut().zip(factors) {
            *list = [both(simd, [first, second]), both(simd, [third, fourth])];
        }
        let first = simd.mix_halves(&pairs, [&lists[0], &lists[1]], DIVISION);
        let second = simd.mix_halves(&pairs, [&lists[2], &lists[3]], DIVISION);
        [
            Spread(simd, first),
            Spread(simd, first.swap_halves()),
            Spread(simd, second),
            Spread(simd, second.swap_halves()),
        ]
    }
}

impl<S: Simd> Small for Spread<S> {
    small_vectors!();

    #[inline(always)]
    fn load<const L: usize>(simd: S, values: &[i16; L]) -> Self {
        Spread(simd, simd.spread(simd.four().load_shorts::<_, L>(values)))
    }

    #[inline(always)]
    fn load_ints<const L: usize>(simd: S, values: &[i32; L]) -> Self {
        let values = simd.load_ints(values);
        Spread(simd, values.pack(values))
    }

    #[inline(always)]
    fn store_columns<const L: usize>(rows: &[Self; L], mut output: RowsMut<i16, L>) {
        assert!(L == 4 || L == 8);
        let (simd, mut columns) = (rows[0].0, [rows[0].1; 4]);
        for (columns, rows) in columns.chunks_exact_mut(2).zip(rows.chunks_exact(4)) {
            // Taking numbers from two rows in turns, twice, turns 4 rows into columns. Each half of a
            // part has one of them then.
            let (even, odd) = (rows[0].1.interleave(rows[2].1), rows[1].1.interleave(rows[3].1));
            [columns[0], columns[1]] = even[0].interleave(odd[0]);
        }
        if L == 8 {
            let [a, b, c, d] = columns;
            let ([first, third], [second, fourth]) = (a.join_halves(c), b.join_halves(d));
            columns = [first, second, third, fourth];
        }
        for (i, columns) in columns[..L / 2].iter().enumerate() {
            simd.gather(*columns).store::<_, L>(output.row(2 * i));
            simd.gather(columns.swap_halves()).store::<_, L>(output.row(2 * i + 1));
        }
    }

    #[inline(always)]
    fn add_to<T: Short, const L: usize>(self, samples: &mut [T; L], max: i16) {
        add_to_samples::<_, T, L>(self.0.four(), self.0.gather(self.1), samples, max);
    }
}

#[inline(always)]
fn add_to_samples<S: Simd, T: Short, const L: usize>(
    simd: S,
    values: S::Shorts,
    samples: &mut [T; L],
    max: i16,
) {
    let sum = simd.load_shorts::<_, L>(samples).add_and_limit(values);
    if T::IS_BYTE && S::LIMITS_BYTES {
        sum.store::<_, L>(samples);
    } else {
        sum.clamp(0, max).store::<_, L>(samples);
    }
}
