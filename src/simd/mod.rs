//! Vector instructions, which do the same with several numbers at once.
//!
//! A type with the trait [`Simd`] stands for the instructions of a processor. Code that uses this
//! trait works with AVX-512, AVX2, SSE4.1, and with [`Portable`], which leaves everything to the
//! compiler. The results are always the same. [`dispatch!`] makes functions that pick the best
//! type while the program runs.
//!
//! All unsafe code for this is in here. It is right because there are no values of the types for
//! instructions that the processor does not have.

mod parts;
mod portable;
mod rows;
#[cfg(target_arch = "x86_64")]
mod twice;
#[cfg(target_arch = "x86_64")]
mod x86;

pub(crate) use parts::Parts;
pub(crate) use portable::Portable;
pub(crate) use rows::{
    Distances, Lines, LinesAround, LinesMut, Offset, Rows, RowsMut, Strip, StripMut, Surroundings,
};
use std::ops::{Add, Deref, DerefMut, Mul, Neg, Sub};
#[cfg(target_arch = "x86_64")]
pub(crate) use twice::Twice;
#[cfg(all(test, target_arch = "x86_64"))]
pub(crate) use x86::with_each_level;
#[cfg(target_arch = "x86_64")]
pub(crate) use x86::{Level, Xmm, Ymm, Zmm};

/// Whether there are vectors whose instructions were not chosen by the compiler.
#[inline(always)]
pub(crate) fn has_vectors() -> bool {
    #[cfg(target_arch = "x86_64")]
    return !matches!(Level::get(), Level::Lower);
    #[cfg(not(target_arch = "x86_64"))]
    false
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
    #[cfg(not(target_arch = "x86_64"))]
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
    /// Whether the compiler has to find the instructions. [`Shorts::arrange`] is slow then.
    const IS_PORTABLE: bool;
    /// Whether there is [`look_up`](Self::look_up).
    const CAN_LOOK_UP: bool = false;
    /// Whether there are instructions for [`add_up_lines`](Self::add_up_lines).
    const ADDS_UP_LINES: bool = false;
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
    /// Loads `N` numbers. If the vector has 128 bits, this can also be 2 or 4 instead of 8, and then
    /// the others are zero.
    fn load_shorts<T: Short, const N: usize>(self, values: &[T]) -> Self::Shorts;
    /// Multiplies `N` bytes next to each other with factors, and adds up the products. The first result
    /// is for the first byte of a row and those after it, the second one starts a byte later, and so
    /// on. Each row has `W` results, and the vector has as many rows as there is room for, or one.
    /// `y` is the first of them.
    ///
    /// `W` is at least 4, and `C` is `W + 4` or, if `W` is larger, `W + 8`. `N` is 4, 6 or 8, but only
    /// 4 if `W` is. The factors have 8 bits and are in pairs, whose second one is in the upper bits. No
    /// sum may need more than 16 bits, not even with only some of the products.
    fn sum_bytes<T: Short, const W: usize, const C: usize, const N: usize>(
        self,
        rows: Rows<T, C>,
        y: usize,
        factors: &[Self::Shorts; 4],
    ) -> Self::Shorts;
    /// Repeats a number.
    fn bytes(self, value: u8) -> Self::Bytes;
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

    /// Adds up samples of a block along lines. They are divided by a power of two before, so that a
    /// byte has room for them, and 128 is taken away from each.
    fn add_up_lines<T: Short, const N: usize>(
        self,
        _block: Rows<T, 8>,
        _shift: u32,
        _lines: &[BlockLines; N],
    ) -> [Self::Ints; N] {
        panic!("there is no instruction for this");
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

/// Up to 16 lines through a block of 8x8 samples, for [`Simd::add_up_lines`].
pub(crate) struct BlockLines {
    /// Where the first 4 samples of each line are in the block, and the other ones. The last array
    /// has 1 for those that exist, and 0 for the others.
    places: [[u8; 64]; 2],
    exists: [[i8; 64]; 2],
    /// -128 for each sample
    start: [i32; 16],
}

impl BlockLines {
    /// Makes lines that have no samples yet.
    pub const EMPTY: Self =
        BlockLines { places: [[0; 64]; 2], exists: [[0; 64]; 2], start: [0; 16] };

    /// Adds a sample to a line. Returns how many it has then.
    pub const fn add(&mut self, line: usize, (row, column): (usize, usize)) -> i32 {
        let count = (-self.start[line] / 128) as usize;
        let i = 4 * line + count % 4;
        self.places[count / 4][i] = (8 * row + column) as u8;
        self.exists[count / 4][i] = 1;
        self.start[line] -= 128;
        count as i32 + 1
    }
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
    /// numbers in memory have 16 bits.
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
    /// Negates the numbers where the others are negative. They must be zero where those are.
    fn negate_with(self, other: Self) -> Self;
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
    /// Exchanges the first 4 numbers of each part with 128 bits and the last 4.
    fn swap_halves(self) -> Self;
    /// Makes a vector of the first halves of both, and one of the second halves. They have 256 bits.
    fn join_halves(self, other: Self) -> [Self; 2];
    /// Takes the bytes at these places, in each part with 128 bits. Those with the upper bit set give
    /// zeros. [`arrange`] helps to make the places.
    fn arrange(self, places: &[u8; 16]) -> Self;
    /// Multiplies the numbers of both vectors, and adds the products of neighbors.
    fn multiply_pairs(self, other: Self) -> Self::Ints;
    /// Multiplies the numbers of both vectors, divides by 2^15, and rounds.
    fn multiply_high(self, other: Self) -> Self;
}

/// Four times as many whole numbers with 8 bits as `Simd::LANES`. If a sum is too large, its upper
/// bits are lost.
pub(crate) trait Bytes: Copy + Add<Output = Self> + Sub<Output = Self> {
    type Shorts: Shorts;

    /// Turns two vectors into one, for those that [`mix`](Self::mix) gives. Numbers that need more
    /// than 8 bits become the closest one that does not.
    fn pack(values: [Self::Shorts; 2]) -> Self;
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
    /// The same for the difference.
    fn subtract_and_limit(self, other: Self) -> Self;
    fn abs(self) -> Self;
    fn min(self, other: Self) -> Self;
    fn max(self, other: Self) -> Self;
    /// The same for numbers from 0 to 255.
    fn min_unsigned(self, other: Self) -> Self;
    /// Subtracts numbers from 0 to 255. The result is zero if it would be below.
    fn reduce(self, other: Self) -> Self;
    /// Divides numbers from 0 to 255 by a power of two, and rounds down.
    fn shift_right_unsigned(self, bits: u32) -> Self;
    /// The numbers in the middle between those of both vectors, which are from 0 to 255. If there are
    /// two, it is the larger one.
    fn average(self, other: Self) -> Self;
    /// Negates the numbers where the others are negative. They must be zero where those are.
    fn negate_with(self, other: Self) -> Self;
    /// Compares each number: sets all bits of those that are the same as the others, and none of the
    /// rest. The result can be used as a mask.
    fn is_equal(self, other: Self) -> Self;
    fn and(self, mask: Self) -> Self;
    /// Multiplies the numbers of both vectors with a factor each, and adds the products. The results
    /// are in an order that only [`pack`](Self::pack) knows.
    fn mix(self, other: Self, factors: [u8; 2]) -> [Self::Shorts; 2];
}

/// The places of bytes for [`Shorts::arrange`]: result `i` is the number at `start + step * i`, or
/// zero if there is none.
pub(crate) const fn arrange(start: isize, step: isize) -> [u8; 16] {
    let mut places = [0x80; 16];
    let mut i = 0;
    while i < 8 {
        let place = start + step * i as isize;
        if place >= 0 && place < 8 {
            places[2 * i] = 2 * place as u8;
            places[2 * i + 1] = 2 * place as u8 + 1;
        }
        i += 1;
    }
    places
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
                #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vbmi,avx512vnni")]
                fn with_avx512 $(<$($generics)*>)? (
                    simd: Zmm, $($argument: $type),*
                ) $(-> $result)? {
                    $work(simd, $($argument),*)
                }

                match Level::get() {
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
                $work($crate::simd::Portable::<8>, $($argument),*)
            }

            with_others($($argument),*)
        }
    )*};
}
pub(crate) use dispatch;

/// Asks the processor to load a block of values that will be needed soon. It does this on the side.
#[inline(always)]
#[allow(unsafe_code)]
pub(crate) fn load_early<T>(values: &[T], stride: usize, rows: usize, columns: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
        let start = values.as_ptr().cast::<i8>();
        let (stride, size) = (stride * size_of::<T>(), columns * size_of::<T>());
        // SAFETY: This works with every address.
        let load = |place: usize| unsafe { _mm_prefetch::<_MM_HINT_T0>(start.wrapping_add(place)) };
        // The processor loads 64 bytes at once.
        for y in 0..rows {
            load(y * stride);
            load(y * stride + size - 1);
        }
        for x in (64..size - 1).step_by(64) {
            for y in 0..rows {
                load(y * stride + x);
            }
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (values, stride, rows, columns);
}

/// Calls a function with everything that this processor has, and with the portable vectors.
#[cfg(test)]
macro_rules! with_all_vectors {
    ($function:ident($($argument:expr),*)) => {
        $function($crate::simd::Portable::<4>, $($argument),*);
        $function($crate::simd::Portable::<8>, $($argument),*);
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
