//! Vector instructions, which do the same with several numbers at once.
//!
//! A type with the trait [`Simd`] stands for the instructions of a processor. Code that uses this
//! trait works with AVX-512, AVX2, SSE4.1, NEON, and with `Portable`, which leaves everything to the
//! compiler. The results are always the same. [`dispatch!`] makes functions that pick the best
//! type while the program runs.
//!
//! All unsafe code for this is in here. It is right because there are no values of the types for
//! instructions that the processor does not have.

#[cfg(target_arch = "aarch64")]
mod neon;
mod parts;
#[cfg(any(test, not(target_arch = "aarch64")))]
mod portable;
mod rows;
mod strips;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
mod twice;
#[cfg(target_arch = "x86_64")]
mod x86;

#[cfg(target_arch = "aarch64")]
pub(crate) use neon::Neon;
pub(crate) use parts::Parts;
#[cfg(any(test, not(target_arch = "aarch64")))]
pub(crate) use portable::Portable;
pub(crate) use rows::{
    Distances, Lines, LinesAround, LinesMut, Offset, Rows, RowsAndSide, RowsMut, Strip, StripMut,
    Surroundings,
};
use std::ops::{Add, Deref, DerefMut, Mul, Neg, Sub};
pub(crate) use strips::{ColumnStrip, Step};
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub(crate) use twice::Twice;
#[cfg(all(test, target_arch = "x86_64"))]
pub(crate) use x86::with_each_level;
#[cfg(target_arch = "x86_64")]
pub(crate) use x86::{Level, Xmm, Ymm, Zmm};

/// The instructions that every processor of this kind has.
#[cfg(target_arch = "aarch64")]
pub(crate) const COMMON: Twice<Neon> = Neon::COMMON;
#[cfg(not(target_arch = "aarch64"))]
pub(crate) const COMMON: Portable<8> = Portable;

/// Whether there are vectors whose instructions were not chosen by the compiler.
#[inline(always)]
pub(crate) fn has_vectors() -> bool {
    #[cfg(target_arch = "x86_64")]
    return !matches!(Level::get(), Level::Lower);
    #[cfg(not(target_arch = "x86_64"))]
    cfg!(target_arch = "aarch64")
}

/// The name of the vector instructions that the decoder and the encoder use on this processor, for
/// example `AVX2`. There is none if the compiler had to choose them.
pub fn vector_instructions() -> Option<&'static str> {
    #[cfg(target_arch = "x86_64")]
    return match Level::get() {
        Level::Avx512(_) => Some("AVX-512"),
        Level::Avx2(_) => Some("AVX2"),
        Level::Sse4(_) => Some("SSE4.1"),
        Level::Lower => None,
    };
    #[cfg(target_arch = "aarch64")]
    return Some("NEON");
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    None
}

/// The instructions of a processor for vectors of one size.
///
/// Functions that load something need slices that are long enough, and leave the rest alone.
pub(crate) trait Simd: Copy {
    /// The number of 32-bit numbers in a vector.
    const LANES: usize;
    /// Whether numbers that do not fit into a byte become 0 or 255 if they are stored as bytes.
    const LIMITS_BYTES: bool;
    /// Whether the compiler has to find the instructions. Moving numbers inside of vectors is slow
    /// then.
    const IS_PORTABLE: bool;
    /// Whether there is [`look_up`](Self::look_up).
    const CAN_LOOK_UP: bool = false;
    /// Whether a vector has room for 8x8 bytes, and there is [`fill_strips`](Self::fill_strips).
    const HAS_STRIPS: bool = false;
    /// Whether the processor has no vectors of this size, and two smaller ones are used instead.
    const IS_TWICE: bool = false;
    /// Whether [`Shorts::pair`] leaves the numbers where they are, so that it takes no time.
    const PAIRS_ARE_FREE: bool = false;
    type Floats: Floats<Ints = Self::Ints>;
    type Ints: Ints<Shorts = Self::Shorts, Mask = Self::Mask>;
    type Shorts: Shorts<Ints = Self::Ints>;
    type Bytes: Bytes<Shorts = Self::Shorts>;
    type Mask: Mask;
    /// A block of 8x8 bytes.
    type Block: Copy;
    /// The same for vectors with 4 and 8 numbers of 32 bits.
    type Four: Simd;
    type Eight: Simd;

    fn four(self) -> Self::Four;
    fn eight(self) -> Self::Eight;

    /// Repeats a number.
    fn floats(self, value: f32) -> Self::Floats;
    fn load_floats(self, values: &[f32]) -> Self::Floats;
    /// Loads numbers and repeats each of them `GROUP` times, which is 2 or 4.
    fn repeat_floats<const GROUP: usize>(self, values: &[f32]) -> Self::Floats;
    fn floats_from_ints(self, values: Self::Ints) -> Self::Floats;
    /// Repeats a number.
    fn ints(self, value: i32) -> Self::Ints;
    fn load_ints(self, values: &[i32]) -> Self::Ints;
    /// Turns numbers with 16 bits into others.
    fn floats_from_shorts(self, values: &[i16]) -> Self::Floats;
    fn ints_from_samples<T: Short>(self, values: &[T]) -> Self::Ints;

    /// Repeats two numbers in turns.
    fn short_pairs(self, first: i16, second: i16) -> Self::Shorts;
    /// Repeats a number.
    #[inline(always)]
    fn shorts(self, value: i16) -> Self::Shorts {
        self.short_pairs(value, value)
    }
    /// Repeats each byte of a number 4 times, from the lowest one on, as many as the vector has room
    /// for.
    fn repeat_bytes(self, bytes: u64) -> Self::Shorts;
    /// The same with 8 bits, so there is room for twice as many. They start again after the 8th byte.
    fn repeat_in_bytes(self, bytes: u64) -> Self::Bytes;
    /// Loads `N` numbers. If the vector has 128 bits, this can also be 2 or 4 instead of 8, and then
    /// the others are zero.
    fn load_shorts<T: Short, const N: usize>(self, values: &[T]) -> Self::Shorts;
    /// Multiplies `N` bytes next to each other with factors, and adds up the products. The first result
    /// is for the first byte of a row and those after it, the second one starts a byte later, and so
    /// on. Each row has `W` results, and the vector has as many rows as there is room for, or one.
    /// `y` is the first of them.
    ///
    /// `W` is at least 4, and `C` is `W + 4` or, if `W` is larger, `W + 8`. `N` is 4, 6 or 8, but only
    /// 4 if `W` is. The factors have 8 bits and are in pairs, whose second one is in the upper bits. The
    /// sum of all of them is 64. `start` is added to each result. No sum may need more than 16 bits, not
    /// even with only some of the products.
    fn sum_bytes<T: Short, const W: usize, const C: usize, const N: usize>(
        self,
        rows: Rows<T, C>,
        y: usize,
        factors: &[Self::Shorts; 4],
        start: i16,
    ) -> Self::Shorts;
    /// The same for 16 bytes and two vectors with 8 numbers.
    #[inline(always)]
    fn sum_bytes_twice<T: Short, const N: usize>(
        self,
        bytes: &[T; 24],
        factors: &[Self::Shorts; 4],
        start: i16,
    ) -> [Self::Shorts; 2] {
        let row = Rows::<T, 24>::new((bytes, 24), 1);
        [
            self.sum_bytes::<T, 8, 16, N>(row.columns(0), 0, factors, start),
            self.sum_bytes::<T, 8, 16, N>(row.columns(8), 0, factors, start),
        ]
    }
    /// Multiplies the numbers of several pairs of vectors with two factors each, and adds the products
    /// to a number. The sums are divided by a power of two and rounded down. Those that need more than
    /// 16 bits become the closest number that does not.
    ///
    /// The pairs come from [`Shorts::pair`], and the factors from [`short_pairs`](Self::short_pairs).
    /// There are up to 4 of each.
    #[inline(always)]
    fn mix(
        self,
        pairs: &[[Self::Shorts; 2]],
        factors: &[Self::Shorts],
        (offset, shift): (i32, u32),
    ) -> Self::Shorts {
        let (mut first, mut second) = (self.ints(offset), self.ints(offset));
        for (&[a, b], &factors) in pairs.iter().zip(factors) {
            first = first + a.multiply_pairs(factors);
            second = second + b.multiply_pairs(factors);
        }
        first.shift_right(shift).pack(second.shift_right(shift))
    }
    /// The same for only the first 4 numbers of each part with 128 bits, but for two lists of factors.
    /// The results for the first one are in the first half of each part.
    #[inline(always)]
    fn mix_halves(
        self,
        pairs: &[[Self::Shorts; 2]],
        factors: [&[Self::Shorts]; 2],
        (offset, shift): (i32, u32),
    ) -> Self::Shorts {
        let mut sums = [self.ints(offset); 2];
        for (sum, factors) in sums.iter_mut().zip(factors) {
            for (&[first, _], &factors) in pairs.iter().zip(factors) {
                *sum = *sum + first.multiply_pairs(factors);
            }
        }
        sums[0].shift_right(shift).pack(sums[1].shift_right(shift))
    }
    /// Repeats a number.
    fn bytes(self, value: u8) -> Self::Bytes;
    /// Gives each part with 128 bits the 8 bytes of both numbers, from the lowest one on.
    fn bytes_of(self, numbers: [u64; 2]) -> Self::Bytes;
    /// Loads as many bytes as the vector has room for.
    fn load_bytes<T: Short>(self, values: &[T]) -> Self::Bytes;
    /// The same as [`load_rows`](Self::load_rows) for a vector of bytes, which has twice as many.
    fn load_rows_of_bytes<T: Short, const W: usize, const B: usize>(
        self,
        rows: Rows<T, W, B>,
        y: usize,
    ) -> Self::Bytes;
    /// Loads as many numbers as the vector has room for.
    fn load_line<T: Short>(self, values: &[T]) -> Self::Shorts;
    /// Loads as many rows as the vector has room for, one after the other. `y` is the first one, and
    /// `W` is 4 or 8.
    fn load_rows<T: Short, const W: usize, const B: usize>(
        self,
        rows: Rows<T, W, B>,
        y: usize,
    ) -> Self::Shorts;
    /// Loads as many numbers with 32 bits as the vector has room for. Those that need more than 16 bits
    /// become the closest number that does not.
    fn shorts_from_ints(self, values: &[i32]) -> Self::Shorts;
    /// Gives each part with 128 bits 4 numbers, which take its first half. The vector has up to 256
    /// bits.
    fn spread(self, values: <Self::Four as Simd>::Shorts) -> Self::Shorts;
    /// Takes the first 4 numbers of each part with 128 bits. The vector has up to 256 bits.
    fn gather(self, values: Self::Shorts) -> <Self::Four as Simd>::Shorts;
    /// Loads 8 numbers from each of several places, as many as the vector has room for.
    fn load_parts<T: Short>(self, parts: &[&[T; 8]]) -> Self::Shorts;
    /// Loads two bytes from each place in a table. The places are numbers from 0 to 255, and the last
    /// two bytes of the table have to be the same.
    fn look_up(self, _table: &[u8; 257], _places: Self::Shorts) -> Self::Shorts {
        panic!("there is no instruction for this");
    }

    /// Divides 12 rows into strips, and adds 128 to each sample. The upper bits are lost.
    fn fill_strips<T: Short>(self, _rows: Rows<T, 64>, _strips: &mut [ColumnStrip; 8]) {
        panic!("there are no instructions for this");
    }
    /// Loads 8x8 samples that are some rows and columns away from those of a block. The strips are the
    /// one with the first columns of the block and the next one.
    fn load_from_strips(self, _strips: [&ColumnStrip; 2], _step: &Step) -> Self::Bytes {
        panic!("there are no instructions for this");
    }

    fn load_block(self, rows: Rows<u8, 8>) -> Self::Block;
    /// Compares a block with 8 others, which start next to each other. Returns the lowest sum of a
    /// price and the absolute differences, and the first place that has it. Sums do not get larger
    /// than `u16::MAX`.
    fn find_closest(
        self,
        block: Self::Block,
        others: Rows<u8, 16>,
        prices: &[u16; 8],
    ) -> (u16, usize);

    /// Adds up the absolute differences between two blocks of bytes. The width is 4, 8, or a
    /// multiple of 16, and the height is even.
    fn add_up_differences<const W: usize>(
        self,
        a: Rows<u8, W>,
        b: Rows<u8, W>,
        height: usize,
    ) -> u32;

    /// The same for a block and four others.
    fn add_up_four_differences<const W: usize>(
        self,
        block: Rows<u8, W>,
        others: [Rows<u8, W>; 4],
        height: usize,
    ) -> [u32; 4];
}

/// `Simd::LANES` floating point numbers.
pub(crate) trait Floats:
    Copy
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Neg<Output = Self>
    + Mul<f32, Output = Self>
{
    type Ints: Ints;

    /// The numbers whose bits in memory are the same.
    fn to_bits(self) -> Self::Ints;
    /// The nearest whole numbers.
    fn round(self) -> Self::Ints;
    fn abs(self) -> Self;
    fn min(self, other: Self) -> Self;
    /// Compares each number: which ones are larger than the others?
    fn is_above(self, other: Self) -> <Self::Ints as Ints>::Mask;
    /// Turns the numbers where the mask is not set into zeros.
    fn only(self, mask: <Self::Ints as Ints>::Mask) -> Self;
    fn store(self, output: &mut [f32]);
    /// Turns `Simd::LANES` rows into columns.
    fn transpose(rows: &mut [Self]);
}

/// `Simd::LANES` whole numbers with 32 bits. If a result is too large, its upper bits are lost.
pub(crate) trait Ints:
    Copy
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Neg<Output = Self>
    + Mul<i32, Output = Self>
{
    type Shorts: Shorts;
    type Mask: Mask;

    fn store(self, output: &mut [i32]);
    /// Divides by a power of two, and rounds down.
    fn shift_right(self, bits: u32) -> Self;
    fn max(self, other: Self) -> Self;
    fn clamp(self, lowest: i32, highest: i32) -> Self;
    /// Adds a number to all others.
    fn offset(self, value: i32) -> Self;
    /// Turns `Simd::LANES` rows into columns.
    fn transpose(rows: &mut [Self]);
    /// Adds up all numbers.
    fn sum(self) -> i32;
    /// Adds neighbors. Each part with 128 bits gets two sums from this vector, and then two from
    /// the other one.
    fn add_neighbors(self, other: Self) -> Self;
    /// Stores numbers from 0 to 65535.
    fn store_samples<T: Short>(self, output: &mut [T]);

    /// Stores numbers. Those that need more than 16 bits become the closest number that does not.
    fn store_shorts(self, output: &mut [i16]);

    /// Compares each number: which ones are larger than the others?
    fn is_above(self, other: Self) -> Self::Mask;
    /// Takes the numbers from the other vector where the mask is set.
    fn replace(self, mask: Self::Mask, other: Self) -> Self;

    /// Turns two vectors into one, whose parts with 128 bits have 4 numbers from each. Those that
    /// need more than 16 bits become the closest number that does not.
    fn pack(self, other: Self) -> Self::Shorts;
    /// Divides by a power of two of up to 16 bits, and takes numbers from both vectors in turns.
    /// They have to fit into 16 bits.
    fn shift_and_alternate(self, other: Self, bits: u32) -> Self::Shorts;
}

/// Whether something is true for each of `Simd::LANES` numbers.
pub(crate) trait Mask: Copy {
    fn and(self, other: Self) -> Self;
    /// A number with one bit for each, where the lowest one is for the first.
    fn bits(self) -> u32;
}

/// Twice as many whole numbers with 16 bits as `Simd::LANES`. If a sum is too large, its upper bits
/// are lost. Some functions work on each part with 128 bits alone, which has 8 of them.
pub(crate) trait Shorts: Copy + Add<Output = Self> + Sub<Output = Self> {
    type Ints: Ints;

    /// Stores the first `N` numbers, see [`Simd::load_shorts`].
    fn store<T: Short, const N: usize>(self, output: &mut [T]);
    /// Stores all numbers.
    fn store_line<T: Short>(self, output: &mut [T]);
    /// Stores as many of the first numbers as there is room for. This is a multiple of 4. The
    /// numbers in memory have 16 bits, only portable vectors can also store bytes.
    fn store_start<T: Short>(self, output: &mut [T]);
    /// Stores several rows, see [`Simd::load_rows`].
    fn store_rows<T: Short, const W: usize, const B: usize>(
        self,
        rows: &mut RowsMut<T, W, B>,
        y: usize,
    );
    fn clamp(self, lowest: i16, highest: i16) -> Self;
    /// Adds numbers. If a sum needs more than 16 bits, the result is the closest number that does not.
    fn add_and_limit(self, other: Self) -> Self;
    /// The same for the difference.
    fn subtract_and_limit(self, other: Self) -> Self;
    /// Divides by a power of two, and rounds down.
    fn shift_right(self, bits: u32) -> Self;
    /// The same for numbers from 0 to 65535.
    fn shift_right_unsigned(self, bits: u32) -> Self;
    fn abs(self) -> Self;
    fn min(self, other: Self) -> Self;
    fn max(self, other: Self) -> Self;
    /// The same for numbers from 0 to 65535.
    fn min_unsigned(self, other: Self) -> Self;
    /// Subtracts numbers from 0 to 65535. The result is zero if it would be below.
    fn reduce(self, other: Self) -> Self;
    /// How far numbers are from those of another vector. All differences have to fit in 16 bits.
    #[inline(always)]
    fn distance(self, other: Self) -> Self {
        (self - other).abs()
    }
    /// Negates the numbers where the others are negative. They must be zero where those are.
    fn negate_with(self, other: Self) -> Self;
    /// Brings numbers closer to zero whose absolute value is above a limit. `size` has the absolute
    /// values.
    #[inline(always)]
    fn limit_size(self, size: Self, limit: Self) -> Self {
        limit.min_unsigned(size).negate_with(self)
    }
    /// Multiplies the numbers of both vectors. The upper bits of the products are lost.
    fn multiply(self, other: Self) -> Self;
    /// Compares each number: sets all bits of those that are larger than the others, and none of
    /// the rest. The result can be used as a mask.
    fn is_above(self, other: Self) -> Self;
    fn and(self, mask: Self) -> Self;
    /// Takes the numbers from the other vector where the mask is set.
    fn replace(self, mask: Self, other: Self) -> Self;
    /// Whether all numbers are zero.
    fn is_zero(self) -> bool;
    /// Leaves out the first numbers, and adds as many of the first ones of another vector at the end.
    /// `count` is the number of them divided by 4.
    fn slide(self, count: usize, next: Self) -> Self;
    /// Takes numbers from both vectors in turns. The first result has the first 4 of each part, and
    /// the second the last 4.
    fn interleave(self, other: Self) -> [Self; 2];
    /// Puts numbers together that are multiplied with two factors, see [`Simd::mix`]. The processor
    /// decides about their order.
    #[inline(always)]
    fn pair(self, other: Self) -> [Self; 2] {
        self.interleave(other)
    }
    /// Exchanges the first 4 numbers of each part with 128 bits and the last 4.
    fn swap_halves(self) -> Self;
    /// Exchanges the two numbers of each pair.
    fn swap_neighbors(self) -> Self;
    /// Reverses the order of the 8 bytes in each group of 4 numbers.
    fn reverse_bytes(self) -> Self;
    /// Makes a vector of the first halves of both, and one of the second halves. They have 256 bits.
    fn join_halves(self, other: Self) -> [Self; 2];
    /// Multiplies the numbers of both vectors, and adds the products of neighbors.
    fn multiply_pairs(self, other: Self) -> Self::Ints;
    /// Multiplies the numbers of both vectors, divides by 2^15, and rounds.
    fn multiply_high(self, other: Self) -> Self;
    /// The numbers in the middle between those of both vectors, which are from 0 to 65535. If there
    /// are two, it is the larger one.
    fn average(self, other: Self) -> Self;
}

/// Four times as many whole numbers with 8 bits as `Simd::LANES`. If a sum is too large, its upper
/// bits are lost.
pub(crate) trait Bytes: Copy + Add<Output = Self> + Sub<Output = Self> {
    type Shorts: Shorts;

    /// Turns two vectors into one, for those that [`mix`](Self::mix) gives. Numbers that need more
    /// than 8 bits become the closest one that does not.
    fn pack(values: [Self::Shorts; 2]) -> Self;
    /// Each pair of bytes as one number, whose lower bits are the first byte.
    fn to_shorts(self) -> Self::Shorts;
    /// The opposite of this.
    fn from_shorts(values: Self::Shorts) -> Self;
    /// Stores as many of the first bytes as there is room for. This is a multiple of 4.
    fn store_start<T: Short>(self, output: &mut [T]);
    /// Stores several rows, see [`Simd::load_rows_of_bytes`].
    fn store_rows<T: Short, const W: usize, const B: usize>(
        self,
        rows: &mut RowsMut<T, W, B>,
        y: usize,
    );
    /// Adds numbers. If a sum needs more than 8 bits, the result is the closest number that does not.
    fn add_and_limit(self, other: Self) -> Self;
    /// The same for numbers from 0 to 255.
    fn add_and_limit_unsigned(self, other: Self) -> Self;
    /// Subtracts numbers in the same way.
    fn subtract_and_limit(self, other: Self) -> Self;
    fn abs(self) -> Self;
    fn min(self, other: Self) -> Self;
    fn max(self, other: Self) -> Self;
    /// The same for numbers from 0 to 255.
    fn min_unsigned(self, other: Self) -> Self;
    fn max_unsigned(self, other: Self) -> Self;
    /// Subtracts numbers from 0 to 255. The result is zero if it would be below.
    fn reduce(self, other: Self) -> Self;
    /// Divides by a power of two, and rounds down.
    fn shift_right(self, bits: u32) -> Self;
    /// The same for numbers from 0 to 255.
    fn shift_right_unsigned(self, bits: u32) -> Self;
    /// The numbers in the middle between those of both vectors, which are from 0 to 255. If there are
    /// two, it is the larger one.
    fn average(self, other: Self) -> Self;
    /// How far numbers from 0 to 255 are from those of another vector.
    #[inline(always)]
    fn distance(self, other: Self) -> Self {
        // One of the two is zero.
        self.reduce(other) + other.reduce(self)
    }
    /// Negates the numbers where the others are negative. They must be zero where those are.
    fn negate_with(self, other: Self) -> Self;
    /// Brings numbers closer to zero whose absolute value is above a limit, which is up to 127. `size`
    /// has the absolute values.
    #[inline(always)]
    fn limit_size(self, size: Self, limit: Self) -> Self {
        limit.min_unsigned(size).negate_with(self)
    }
    /// Compares each number: sets all bits of those that are the same as the others, and none of the
    /// rest. The result can be used as a mask.
    fn is_equal(self, other: Self) -> Self;
    /// The same for numbers from 0 to 255 that are not above a limit.
    #[inline(always)]
    fn is_at_most(self, limit: Self) -> Self {
        self.min_unsigned(limit).is_equal(self)
    }
    fn and(self, mask: Self) -> Self;
    /// Takes the numbers from the other vector where the mask is set.
    fn replace(self, mask: Self, other: Self) -> Self;
    /// Takes numbers from both vectors in turns. The first result has the first 8 of each part with 128
    /// bits, and the second the last 8.
    fn interleave(self, other: Self) -> [Self; 2];
    /// Turns 8 rows into columns, in both halves of each part with 128 bits.
    fn transpose(rows: [Self; 8]) -> [Self; 8];
    /// Turns numbers from 0 to 255 into numbers with 16 bits. The first vector gets the first 8 numbers
    /// of each part with 128 bits, and the second vector gets the others.
    fn widen(self) -> [Self::Shorts; 2];
    /// Turns such numbers into bytes again. They still have to be from 0 to 255.
    fn narrow(values: [Self::Shorts; 2]) -> Self;
    /// The same for all numbers. Those that are too small or too large become 0 or 255.
    fn narrow_and_clamp(values: [Self::Shorts; 2]) -> Self;
    /// Multiplies the numbers of both vectors with a factor each, and adds the products. The results
    /// are in an order that only [`pack`](Self::pack) knows.
    fn mix(self, other: Self, factors: [u8; 2]) -> [Self::Shorts; 2];
    /// The numbers at some places in the same part with 128 bits. The places are from 0 to 15.
    fn look_up(self, places: Self) -> Self;
    /// Takes the number for -32 from the start of a table, and so on up to 31. All others become 0.
    /// This is only for vectors with [`Simd::HAS_STRIPS`].
    fn look_up_near(self, _table: &[u8; 64]) -> Self {
        panic!("there is no instruction for this");
    }
    /// Multiplies numbers from 0 to 255 with factors from -128 to 127, and adds the products of
    /// neighbors. No sum may need more than 16 bits.
    fn multiply_pairs(self, factors: Self) -> Self::Shorts;
}

/// Numbers in memory that become `i16` in vectors. Those with 16 bits stay as they are, so `u16` can
/// also be used for larger numbers. Bytes only work for numbers from 0 to 255.
///
/// # Safety
///
/// They need 16 bits, or 8 if they are bytes, and every pattern of bits has to be right.
#[allow(unsafe_code)]
pub(crate) unsafe trait Short: Copy + Default + Send + Sync + 'static {
    const IS_BYTE: bool = size_of::<Self>() == 1;

    fn from_i16(value: i16) -> Self;
    fn to_i16(self) -> i16;
}

macro_rules! shorts {
    ($($type:ident)*) => {$(
        // SAFETY: This is true for whole numbers with 8 or 16 bits.
        #[allow(unsafe_code)]
        unsafe impl Short for $type {
            #[inline(always)]
            fn from_i16(value: i16) -> Self {
                value as $type
            }

            #[inline(always)]
            fn to_i16(self) -> i16 {
                self as i16
            }
        }
    )*};
}
shorts!(i16 u16 u8);

/// Something in memory that starts at a cache line. Large vectors are faster if each of them is in
/// a single line.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug)]
pub(crate) struct Aligned<T>(pub T);

impl<T> Deref for Aligned<T> {
    type Target = T;
    #[inline(always)]
    fn deref(&self) -> &T {
        &self.0
    }
}

impl<T> DerefMut for Aligned<T> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut T {
        &mut self.0
    }
}

/// The first values, which have to be there.
#[inline(always)]
pub(crate) fn first<T, const N: usize>(values: &[T]) -> &[T; N] {
    values.first_chunk().expect("there are enough values")
}

#[inline(always)]
fn first_mut<T, const N: usize>(values: &mut [T]) -> &mut [T; N] {
    values.first_chunk_mut().expect("there is enough room")
}

/// Makes a function that calls another one with the best instructions of the processor. The first
/// argument of the other one is a value with the trait [`Simd`].
///
/// The other function and everything in it that uses vectors needs `#[inline(always)]`, because the
/// compiler only knows inside of the function made here that it may use the instructions. That is
/// why such code has loops instead of closures, which it could not make part of this function.
macro_rules! dispatch {
    ($(
        $(#[$attribute:meta])*
        $visibility:vis fn $name:ident $([$($generics:tt)*])? ($($argument:ident: $type:ty),* $(,)?)
        $(-> $result:ty)? = $work:ident;
    )*) => {$(
        $(#[$attribute])*
        #[inline]
        #[allow(unsafe_code, clippy::too_many_arguments)]
        $visibility fn $name $(<$($generics)*>)? ($($argument: $type),*) $(-> $result)? {
            #[cfg(target_arch = "x86_64")]
            {
                use $crate::simd::{Level, Twice, Xmm, Ymm, Zmm};

                #[target_feature(enable = "sse4.1")]
                fn with_sse4 $(<$($generics)*>)? (
                    simd: Twice<Xmm>, $($argument: $type),*
                ) $(-> $result)? {
                    $work(simd, $($argument),*)
                }

                #[target_feature(enable = "avx2,bmi1,bmi2,fma,lzcnt,popcnt")]
                fn with_avx2 $(<$($generics)*>)? (
                    simd: Ymm, $($argument: $type),*
                ) $(-> $result)? {
                    $work(simd, $($argument),*)
                }

                #[target_feature(enable = "avx2,bmi1,bmi2,fma,lzcnt,popcnt")]
                #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
                #[target_feature(enable = "avx512vbmi,avx512vbmi2,avx512vnni")]
                fn with_avx512 $(<$($generics)*>)? (
                    simd: Zmm, $($argument: $type),*
                ) $(-> $result)? {
                    $work(simd, $($argument),*)
                }

                match Level::known() {
                    // SAFETY: Such a value exists only if the processor has these instructions.
                    Level::Avx512(simd) => return unsafe { with_avx512(simd, $($argument),*) },
                    // SAFETY: Such a value exists only if the processor has these instructions.
                    Level::Avx2(simd) => return unsafe { with_avx2(simd, $($argument),*) },
                    // SAFETY: Such a value exists only if the processor has these instructions.
                    Level::Sse4(simd) => return unsafe { with_sse4(simd, $($argument),*) },
                    Level::Lower => {}
                }
            }
            #[inline(never)]
            fn with_others $(<$($generics)*>)? ($($argument: $type),*) $(-> $result)? {
                // If nobody knew the level, at least the next call will. All of them do the same.
                #[cfg(target_arch = "x86_64")]
                $crate::simd::Level::get();
                $work($crate::simd::COMMON, $($argument),*)
            }

            with_others($($argument),*)
        }
    )*};
}
pub(crate) use dispatch;

/// Asks the processor to load a block of values that will be needed soon. It does this on the side.
#[inline(always)]
pub(crate) fn load_early<T>(values: &[T], stride: usize, rows: usize, columns: usize) {
    let start = values.as_ptr().cast::<u8>();
    let (stride, size) = (stride * size_of::<T>(), columns * size_of::<T>());
    // The processor loads at least 64 bytes at once.
    for y in 0..rows {
        load_address_early(start.wrapping_add(y * stride));
        load_address_early(start.wrapping_add(y * stride + size - 1));
    }
    for x in (64..size - 1).step_by(64) {
        for y in 0..rows {
            load_address_early(start.wrapping_add(y * stride + x));
        }
    }
}

/// The same for the memory around an address. Nothing happens if there is none.
#[inline(always)]
#[allow(unsafe_code)]
pub(crate) fn load_address_early(address: *const u8) {
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
        // SAFETY: This works with every address.
        unsafe { _mm_prefetch::<_MM_HINT_T0>(address.cast()) };
    }
    #[cfg(target_arch = "aarch64")]
    // SAFETY: This works with every address, and the program cannot see a difference.
    unsafe {
        std::arch::asm!(
            "prfm pldl1keep, [{}]",
            in(reg) address,
            options(nostack, preserves_flags, readonly)
        );
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = address;
}

/// Calls a function with everything that this processor has, and with the portable vectors.
#[cfg(test)]
macro_rules! with_all_vectors {
    ($function:ident($($argument:expr),*)) => {
        $function($crate::simd::Portable::<4>, $($argument),*);
        $function($crate::simd::Portable::<8>, $($argument),*);
        #[cfg(target_arch = "aarch64")]
        {
            $function($crate::simd::COMMON.0, $($argument),*);
            $function($crate::simd::COMMON, $($argument),*);
            if let Some(simd) = $crate::simd::Neon::with_matrices() {
                $function(simd.0, $($argument),*);
                $function(simd, $($argument),*);
            }
        }
        #[cfg(target_arch = "x86_64")]
        match $crate::simd::Level::get() {
            $crate::simd::Level::Avx512(simd) => {
                $function($crate::simd::Simd::four(simd), $($argument),*);
                $function($crate::simd::Simd::eight($crate::simd::Simd::four(simd)), $($argument),*);
                $function($crate::simd::Simd::eight(simd), $($argument),*);
                $function(simd, $($argument),*);
            }
            $crate::simd::Level::Avx2(simd) => {
                $function($crate::simd::Simd::four(simd), $($argument),*);
                $function($crate::simd::Simd::eight($crate::simd::Simd::four(simd)), $($argument),*);
                $function(simd, $($argument),*);
            }
            $crate::simd::Level::Sse4(simd) => {
                $function($crate::simd::Simd::four(simd), $($argument),*);
                $function(simd, $($argument),*);
            }
            $crate::simd::Level::Lower => {}
        }
    };
}
#[cfg(test)]
pub(crate) use with_all_vectors;

#[cfg(all(test, not(target_arch = "x86_64")))]
pub(crate) fn with_each_level(mut test: impl FnMut()) {
    test();
}
