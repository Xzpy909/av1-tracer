//! Vectors for x86 processors.
#![allow(unsafe_code)]

use super::{
    first, first_mut, Aligned, ColumnStrip, Floats, Ints, Mask, Rows, RowsMut, Short, Shorts, Simd,
    Step, Twice,
};
use std::arch::x86_64::*;
use std::ops::{Add, Mul, Neg, Sub};
use std::sync::atomic::{AtomicU8, Ordering};

/// Vectors with 128 bits. The processor has SSE4.1.
#[derive(Clone, Copy)]
pub(crate) struct Xmm(());

/// Vectors with 256 bits. The processor has AVX2.
#[derive(Clone, Copy)]
pub(crate) struct Ymm(());

/// Vectors with 512 bits. The processor has AVX-512.
#[derive(Clone, Copy)]
pub(crate) struct Zmm(());

/// The best instructions that the processor has.
#[derive(Clone, Copy)]
pub(crate) enum Level {
    /// Everything that Ice Lake and Zen 4 have. Older processors become slower with large vectors.
    Avx512(Zmm),
    Avx2(Ymm),
    /// Vectors with 128 bits.
    Sse4(Twice<Xmm>),
    Lower,
}

/// The level as a number, or zero until somebody asks for it. Reading it takes fewer instructions
/// than `OnceLock`.
static LEVEL: AtomicU8 = AtomicU8::new(0);

impl Level {
    #[inline]
    pub fn get() -> Self {
        if LEVEL.load(Ordering::Relaxed) == 0 {
            Self::find();
        }
        Self::known()
    }

    /// The same, or `Lower` as long as nobody called `get`. Functions that ask for this need nothing
    /// but a jump, because they never have to keep their arguments for later.
    #[inline(always)]
    pub fn known() -> Self {
        let level = match LEVEL.load(Ordering::Relaxed) {
            4.. => Level::Avx512(Zmm(())),
            3 => Level::Avx2(Ymm(())),
            2 => Level::Sse4(Twice(Xmm(()), Xmm(()))),
            _ => Level::Lower,
        };
        #[cfg(test)]
        let level = level.limit(LIMIT.get());
        /// Whether the program is only for processors that have all of these.
        macro_rules! always_has {
            ($($feature:literal)*) => { cfg!(all($(target_feature = $feature),*)) };
        }
        let has_avx2 = always_has!("avx2" "bmi1" "bmi2" "fma" "lzcnt" "popcnt");
        let has_avx512 = has_avx2
            && always_has!("avx512f" "avx512bw" "avx512dq" "avx512vl")
            && always_has!("avx512vbmi" "avx512vbmi2" "avx512vnni");
        // This changes nothing, but it lets the compiler leave out what is only for older ones.
        match level {
            Level::Avx2(_) | Level::Sse4(_) | Level::Lower if has_avx512 => Level::Avx512(Zmm(())),
            Level::Sse4(_) | Level::Lower if has_avx2 => Level::Avx2(Ymm(())),
            Level::Lower if always_has!("sse4.1") => Level::Sse4(Twice(Xmm(()), Xmm(()))),
            _ => level,
        }
    }

    /// A lower level, if this one is above the limit.
    #[cfg(test)]
    fn limit(self, limit: usize) -> Self {
        match (self, limit) {
            (_, 0) => Level::Lower,
            (Level::Avx512(simd), 1) => Level::Sse4(simd.four().eight()),
            (Level::Avx2(simd), 1) => Level::Sse4(simd.four().eight()),
            (Level::Avx512(simd), 2) => Level::Avx2(simd.eight()),
            _ => self,
        }
    }

    /// Asks the processor what it has.
    #[cold]
    fn find() {
        macro_rules! has {
            ($($feature:tt)*) => { true $(&& is_x86_feature_detected!($feature))* };
        }
        let level = if !has!("sse4.1") {
            1
        } else if !has!("avx2" "bmi1" "bmi2" "fma" "lzcnt" "popcnt") {
            2
        } else if has!("avx512f" "avx512bw" "avx512dq" "avx512vl")
            && has!("avx512vbmi" "avx512vbmi2" "avx512vnni")
        {
            4
        } else {
            3
        };
        LEVEL.store(level, Ordering::Relaxed);
    }
}

#[cfg(test)]
thread_local! {
    static LIMIT: std::cell::Cell<usize> = const { std::cell::Cell::new(3) };
}

/// Runs a test with each kind of instructions that the processor has, in functions of `dispatch!`.
#[cfg(test)]
pub(crate) fn with_each_level(mut test: impl FnMut()) {
    for limit in 0..=3 {
        LIMIT.set(limit);
        test();
    }
}

// SAFETY for everything below: Values of the types above only come from `Level`, which has checked
// the processor, or from each other. Those with vectors only come from functions that have a value
// of the types above. So the processor has all instructions. Whatever reads from memory or writes
// to it has a reference to an array with the right size.
macro_rules! run {
    ($($code:tt)*) => {{
        // SAFETY: see above
        unsafe { $($code)* }
    }};
}

/// Newtypes, because floating point and whole numbers of a size have different operators.
macro_rules! types {
    ($($name:ident($vector:ident);)*) => {$(
        #[derive(Clone, Copy)]
        pub(crate) struct $name(pub(in crate::simd::x86) $vector);
    )*};
}
types! {
    Floats4(__m128); Floats8(__m256); Floats16(__m512);
    Ints4(__m128i); Ints8(__m256i); Ints16(__m512i);
    Shorts8(__m128i); Shorts16(__m256i); Shorts32(__m512i);
    Mask4(__m128i); Mask8(__m256i); Mask16(__mmask16);
}

macro_rules! operators {
    ($($trait:ident::$method:ident for $type:ident = $function:ident;)*) => {$(
        impl $trait for $type {
            type Output = Self;
            #[inline(always)]
            fn $method(self, other: Self) -> Self {
                run!($type($function(self.0, other.0)))
            }
        }
    )*};
}
operators! {
    Add::add for Floats4 = _mm_add_ps;
    Add::add for Floats8 = _mm256_add_ps;
    Add::add for Floats16 = _mm512_add_ps;
    Sub::sub for Floats4 = _mm_sub_ps;
    Sub::sub for Floats8 = _mm256_sub_ps;
    Sub::sub for Floats16 = _mm512_sub_ps;
    Mul::mul for Floats4 = _mm_mul_ps;
    Mul::mul for Floats8 = _mm256_mul_ps;
    Mul::mul for Floats16 = _mm512_mul_ps;
    Add::add for Ints4 = _mm_add_epi32;
    Add::add for Ints8 = _mm256_add_epi32;
    Add::add for Ints16 = _mm512_add_epi32;
    Sub::sub for Ints4 = _mm_sub_epi32;
    Sub::sub for Ints8 = _mm256_sub_epi32;
    Sub::sub for Ints16 = _mm512_sub_epi32;
    Mul::mul for Ints4 = _mm_mullo_epi32;
    Mul::mul for Ints8 = _mm256_mullo_epi32;
    Mul::mul for Ints16 = _mm512_mullo_epi32;
    Add::add for Shorts8 = _mm_add_epi16;
    Add::add for Shorts16 = _mm256_add_epi16;
    Add::add for Shorts32 = _mm512_add_epi16;
    Sub::sub for Shorts8 = _mm_sub_epi16;
    Sub::sub for Shorts16 = _mm256_sub_epi16;
    Sub::sub for Shorts32 = _mm512_sub_epi16;
}

mod bytes;
mod strips;
use bytes::*;

macro_rules! factors {
    ($($type:ident * $number:ident = $function:ident with $set:ident;)*) => {$(
        impl Mul<$number> for $type {
            type Output = Self;
            #[inline(always)]
            fn mul(self, factor: $number) -> Self {
                run!($type($function(self.0, $set(factor))))
            }
        }
    )*};
}
factors! {
    Floats4 * f32 = _mm_mul_ps with _mm_set1_ps;
    Floats8 * f32 = _mm256_mul_ps with _mm256_set1_ps;
    Floats16 * f32 = _mm512_mul_ps with _mm512_set1_ps;
    Ints4 * i32 = _mm_mullo_epi32 with _mm_set1_epi32;
    Ints8 * i32 = _mm256_mullo_epi32 with _mm256_set1_epi32;
    Ints16 * i32 = _mm512_mullo_epi32 with _mm512_set1_epi32;
}

macro_rules! numbers {
    ($($floats:ident, $ints:ident, $shorts:ident, $mask:ident {
        floats: $xor:ident, $and_not:ident, $min_float:ident, $round:ident, $set_float:ident,
        only: $only:ident,
        compare: $above_float:ident, $above:ident, $replace:ident,
        store: $store_floats:ident, $store_ints:ident,
        shift: $shift:ident, $shift_left:ident,
        limits: $max:ident, $min:ident, $add:ident, $subtract:ident, $set:ident,
        casts: $to_floats:ident, $to_ints:ident,
        shorts: $pack:ident, $alternate:ident,
        others: $transpose:ident, $store_samples:ident, $store_closest:ident, $sum:ident, $shuffle:ident,
    })*) => {$(
        impl Neg for $floats {
            type Output = Self;
            #[inline(always)]
            fn neg(self) -> Self {
                run!($floats($xor(self.0, $set_float(-0.0))))
            }
        }

        impl Neg for $ints {
            type Output = Self;
            #[inline(always)]
            fn neg(self) -> Self {
                run!($ints($subtract($set(0), self.0)))
            }
        }

        impl Floats for $floats {
            type Ints = $ints;

            #[inline(always)]
            fn to_bits(self) -> $ints {
                run!($ints($to_ints(self.0)))
            }

            #[inline(always)]
            fn round(self) -> $ints {
                run!($ints($round(self.0)))
            }

            #[inline(always)]
            fn abs(self) -> Self {
                run!($floats($and_not($set_float(-0.0), self.0)))
            }

            #[inline(always)]
            fn min(self, other: Self) -> Self {
                run!($floats($min_float(self.0, other.0)))
            }

            #[inline(always)]
            fn is_above(self, other: Self) -> $mask {
                $above_float(self, other)
            }

            #[inline(always)]
            fn only(self, mask: $mask) -> Self {
                $only(self, mask)
            }

            #[inline(always)]
            fn store(self, output: &mut [f32]) {
                let output: &mut [f32; size_of::<Self>() / 4] = first_mut(output);
                run!($store_floats(output.as_mut_ptr(), self.0))
            }

            #[inline(always)]
            fn transpose(rows: &mut [Self]) {
                $transpose(first_mut(rows));
            }
        }

        impl Ints for $ints {
            type Shorts = $shorts;
            type Mask = $mask;

            #[inline(always)]
            fn store(self, output: &mut [i32]) {
                let output: &mut [i32; size_of::<Self>() / 4] = first_mut(output);
                run!($store_ints(output.as_mut_ptr().cast(), self.0))
            }

            #[inline(always)]
            fn shift_right(self, bits: u32) -> Self {
                run!($ints($shift(self.0, _mm_cvtsi32_si128(bits as i32))))
            }

            #[inline(always)]
            fn max(self, other: Self) -> Self {
                run!($ints($max(self.0, other.0)))
            }

            #[inline(always)]
            fn is_above(self, other: Self) -> $mask {
                run!($mask($above(self.0, other.0)))
            }

            #[inline(always)]
            fn replace(self, mask: $mask, other: Self) -> Self {
                $replace(self, mask, other)
            }

            #[inline(always)]
            fn clamp(self, lowest: i32, highest: i32) -> Self {
                run!($ints($min($max(self.0, $set(lowest)), $set(highest))))
            }

            #[inline(always)]
            fn offset(self, value: i32) -> Self {
                run!($ints($add(self.0, $set(value))))
            }

            #[inline(always)]
            fn transpose(rows: &mut [Self]) {
                let rows: &mut [Self; size_of::<Self>() / 4] = first_mut(rows);
                let mut floats = run!([$floats($set_float(0.0)); size_of::<Self>() / 4]);
                for (floats, row) in floats.iter_mut().zip(rows.iter()) {
                    floats.0 = run!($to_floats(row.0));
                }
                $transpose(&mut floats);
                for (floats, row) in floats.iter().zip(rows) {
                    row.0 = run!($to_ints(floats.0));
                }
            }

            #[inline(always)]
            fn sum(self) -> i32 {
                $sum(self)
            }

            #[inline(always)]
            fn add_neighbors(self, other: Self) -> Self {
                run! {
                    let (first, second) = ($to_floats(self.0), $to_floats(other.0));
                    let even = $to_ints($shuffle::<0b10_00_10_00>(first, second));
                    let odd = $to_ints($shuffle::<0b11_01_11_01>(first, second));
                    $ints($add(even, odd))
                }
            }

            #[inline(always)]
            fn store_samples<T: Short>(self, output: &mut [T]) {
                $store_samples(self, first_mut(output));
            }

            #[inline(always)]
            fn store_shorts(self, output: &mut [i16]) {
                $store_closest(self, first_mut(output));
            }

            #[inline(always)]
            fn pack(self, other: Self) -> $shorts {
                run!($shorts($pack(self.0, other.0)))
            }

            #[inline(always)]
            fn shift_and_alternate(self, other: Self, bits: u32) -> $shorts {
                run! {
                    let first = $shift(self.0, _mm_cvtsi32_si128(bits as i32));
                    let second = $shift_left(other.0, _mm_cvtsi32_si128(16 - bits as i32));
                    $shorts($alternate(first, second))
                }
            }
        }
    )*};
}
numbers! {
    Floats4, Ints4, Shorts8, Mask4 {
        floats: _mm_xor_ps, _mm_andnot_ps, _mm_min_ps, _mm_cvtps_epi32, _mm_set1_ps,
        only: only4,
        compare: is_above4, _mm_cmpgt_epi32, replace4,
        store: _mm_storeu_ps, _mm_storeu_si128,
        shift: _mm_sra_epi32, _mm_sll_epi32,
        limits: _mm_max_epi32, _mm_min_epi32, _mm_add_epi32, _mm_sub_epi32, _mm_set1_epi32,
        casts: _mm_castsi128_ps, _mm_castps_si128,
        shorts: _mm_packs_epi32, alternate8,
        others: transpose4, store_samples4, store_closest4, sum4, _mm_shuffle_ps,
    }
    Floats8, Ints8, Shorts16, Mask8 {
        floats: _mm256_xor_ps, _mm256_andnot_ps, _mm256_min_ps, _mm256_cvtps_epi32, _mm256_set1_ps,
        only: only8,
        compare: is_above8, _mm256_cmpgt_epi32, replace8,
        store: _mm256_storeu_ps, _mm256_storeu_si256,
        shift: _mm256_sra_epi32, _mm256_sll_epi32,
        limits: _mm256_max_epi32, _mm256_min_epi32, _mm256_add_epi32, _mm256_sub_epi32, _mm256_set1_epi32,
        casts: _mm256_castsi256_ps, _mm256_castps_si256,
        shorts: _mm256_packs_epi32, alternate16,
        others: transpose8, store_samples8, store_closest8, sum8, _mm256_shuffle_ps,
    }
    Floats16, Ints16, Shorts32, Mask16 {
        floats: _mm512_xor_ps, _mm512_andnot_ps, _mm512_min_ps, _mm512_cvtps_epi32, _mm512_set1_ps,
        only: only16,
        compare: is_above16, _mm512_cmpgt_epi32_mask, replace16,
        store: _mm512_storeu_ps, _mm512_storeu_si512,
        shift: _mm512_sra_epi32, _mm512_sll_epi32,
        limits: _mm512_max_epi32, _mm512_min_epi32, _mm512_add_epi32, _mm512_sub_epi32, _mm512_set1_epi32,
        casts: _mm512_castsi512_ps, _mm512_castps_si512,
        shorts: _mm512_packs_epi32, alternate32,
        others: transpose16, store_samples16, store_closest16, sum16, _mm512_shuffle_ps,
    }
}

impl Mask for Mask4 {
    #[inline(always)]
    fn and(self, other: Self) -> Self {
        run!(Mask4(_mm_and_si128(self.0, other.0)))
    }

    #[inline(always)]
    fn bits(self) -> u32 {
        run!(_mm_movemask_ps(_mm_castsi128_ps(self.0)) as u32)
    }
}

impl Mask for Mask8 {
    #[inline(always)]
    fn and(self, other: Self) -> Self {
        run!(Mask8(_mm256_and_si256(self.0, other.0)))
    }

    #[inline(always)]
    fn bits(self) -> u32 {
        run!(_mm256_movemask_ps(_mm256_castsi256_ps(self.0)) as u32)
    }
}

impl Mask for Mask16 {
    #[inline(always)]
    fn and(self, other: Self) -> Self {
        Mask16(self.0 & other.0)
    }

    #[inline(always)]
    fn bits(self) -> u32 {
        u32::from(self.0)
    }
}

/// One part with 128 bits is the whole vector.
#[inline(always)]
fn same8(part: __m128i) -> __m128i {
    part
}

macro_rules! shorts {
    ($($shorts:ident, $ints:ident {
        store: $store:ident, $store_rows:ident, $store_start:ident,
        limits: $max:ident, $min:ident, $set:ident, $add_and_limit:ident, $subtract_and_limit:ident,
        unsigned: $min_unsigned:ident, $reduce:ident, $average:ident,
        others: $shift:ident, $shift_unsigned:ident, $abs:ident, $negate_with:ident,
        masks: $above:ident, $and:ident, $replace:ident, $is_zero:ident,
        order: $slide:ident, $low:ident, $high:ident, $shuffle_ints:ident, $join_halves:ident,
        bytes: $shuffle:ident, $repeat:ident,
        multiply: $multiply:ident, $multiply_high:ident, $multiply_low:ident,
    })*) => {$(
        impl $shorts {
            /// Takes the bytes at these places, in each part with 128 bits.
            #[inline(always)]
            fn move_bytes(self, places: &[u8; 16]) -> Self {
                run!($shorts($shuffle(self.0, $repeat(_mm_loadu_si128(places.as_ptr().cast())))))
            }
        }

        impl Shorts for $shorts {
            type Ints = $ints;

            #[inline(always)]
            fn store<T: Short, const N: usize>(self, output: &mut [T]) {
                let output: &mut [T; N] = first_mut(output);
                $store(self, output);
            }

            #[inline(always)]
            fn store_line<T: Short>(self, output: &mut [T]) {
                self.store::<T, { size_of::<$shorts>() / 2 }>(output);
            }

            #[inline(always)]
            fn store_start<T: Short>(self, output: &mut [T]) {
                assert!(size_of::<T>() == 2 && 2 * output.len() <= size_of::<Self>());
                // The array has twice as many bytes as numbers, and all of them are in the vector.
                run!($store_start(self.0, output.as_mut_ptr().cast(), 2 * output.len()));
            }

            #[inline(always)]
            fn store_rows<T: Short, const W: usize, const B: usize>(
                self,
                rows: &mut RowsMut<T, W, B>,
                y: usize,
            ) {
                $store_rows(self, rows, y);
            }

            #[inline(always)]
            fn clamp(self, lowest: i16, highest: i16) -> Self {
                run!($shorts($min($max(self.0, $set(lowest)), $set(highest))))
            }

            #[inline(always)]
            fn add_and_limit(self, other: Self) -> Self {
                run!($shorts($add_and_limit(self.0, other.0)))
            }

            #[inline(always)]
            fn subtract_and_limit(self, other: Self) -> Self {
                run!($shorts($subtract_and_limit(self.0, other.0)))
            }

            #[inline(always)]
            fn shift_right(self, bits: u32) -> Self {
                run!($shorts($shift(self.0, _mm_cvtsi32_si128(bits as i32))))
            }

            #[inline(always)]
            fn shift_right_unsigned(self, bits: u32) -> Self {
                run!($shorts($shift_unsigned(self.0, _mm_cvtsi32_si128(bits as i32))))
            }

            #[inline(always)]
            fn abs(self) -> Self {
                run!($shorts($abs(self.0)))
            }

            #[inline(always)]
            fn min(self, other: Self) -> Self {
                run!($shorts($min(self.0, other.0)))
            }

            #[inline(always)]
            fn max(self, other: Self) -> Self {
                run!($shorts($max(self.0, other.0)))
            }

            #[inline(always)]
            fn min_unsigned(self, other: Self) -> Self {
                run!($shorts($min_unsigned(self.0, other.0)))
            }

            #[inline(always)]
            fn reduce(self, other: Self) -> Self {
                run!($shorts($reduce(self.0, other.0)))
            }

            #[inline(always)]
            fn negate_with(self, other: Self) -> Self {
                $negate_with(self, other)
            }

            #[inline(always)]
            fn multiply(self, other: Self) -> Self {
                run!($shorts($multiply_low(self.0, other.0)))
            }

            #[inline(always)]
            fn is_above(self, other: Self) -> Self {
                $above(self, other)
            }

            #[inline(always)]
            fn and(self, mask: Self) -> Self {
                run!($shorts($and(self.0, mask.0)))
            }

            #[inline(always)]
            fn replace(self, mask: Self, other: Self) -> Self {
                $replace(self, mask, other)
            }

            #[inline(always)]
            fn is_zero(self) -> bool {
                $is_zero(self)
            }

            #[inline(always)]
            fn slide(self, count: usize, next: Self) -> Self {
                $slide(self, count, next)
            }

            #[inline(always)]
            fn interleave(self, other: Self) -> [Self; 2] {
                run!([$shorts($low(self.0, other.0)), $shorts($high(self.0, other.0))])
            }

            #[inline(always)]
            fn swap_halves(self) -> Self {
                run!($shorts($shuffle_ints::<0b01_00_11_10>(self.0)))
            }

            #[inline(always)]
            fn swap_neighbors(self) -> Self {
                self.move_bytes(&[2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13])
            }

            #[inline(always)]
            fn reverse_bytes(self) -> Self {
                self.move_bytes(&[7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8])
            }

            #[inline(always)]
            fn join_halves(self, other: Self) -> [Self; 2] {
                $join_halves(self, other)
            }

            #[inline(always)]
            fn multiply_pairs(self, other: Self) -> $ints {
                run!($ints($multiply(self.0, other.0)))
            }

            #[inline(always)]
            fn multiply_high(self, other: Self) -> Self {
                run!($shorts($multiply_high(self.0, other.0)))
            }

            #[inline(always)]
            fn average(self, other: Self) -> Self {
                run!($shorts($average(self.0, other.0)))
            }
        }
    )*};
}
shorts! {
    Shorts8, Ints4 {
        store: store_shorts8, store_rows8, store_start16,
        limits: _mm_max_epi16, _mm_min_epi16, _mm_set1_epi16, _mm_adds_epi16, _mm_subs_epi16,
        unsigned: _mm_min_epu16, _mm_subs_epu16, _mm_avg_epu16,
        others: _mm_sra_epi16, _mm_srl_epi16, _mm_abs_epi16, negate_with8,
        masks: is_short_above8, _mm_and_si128, replace_shorts8, is_zero8,
        order: slide8, _mm_unpacklo_epi16, _mm_unpackhi_epi16, _mm_shuffle_epi32, join_halves8,
        bytes: _mm_shuffle_epi8, same8,
        multiply: _mm_madd_epi16, _mm_mulhrs_epi16, _mm_mullo_epi16,
    }
    Shorts16, Ints8 {
        store: store_shorts16, store_rows16, store_start32,
        limits: _mm256_max_epi16, _mm256_min_epi16, _mm256_set1_epi16, _mm256_adds_epi16, _mm256_subs_epi16,
        unsigned: _mm256_min_epu16, _mm256_subs_epu16, _mm256_avg_epu16,
        others: _mm256_sra_epi16, _mm256_srl_epi16, _mm256_abs_epi16, negate_with16,
        masks: is_short_above16, _mm256_and_si256, replace_shorts16, is_zero16,
        order: slide16, _mm256_unpacklo_epi16, _mm256_unpackhi_epi16, _mm256_shuffle_epi32, join_halves16,
        bytes: _mm256_shuffle_epi8, _mm256_broadcastsi128_si256,
        multiply: _mm256_madd_epi16, _mm256_mulhrs_epi16, _mm256_mullo_epi16,
    }
    Shorts32, Ints16 {
        store: store_shorts32, store_rows32, store_start64,
        limits: _mm512_max_epi16, _mm512_min_epi16, _mm512_set1_epi16, _mm512_adds_epi16, _mm512_subs_epi16,
        unsigned: _mm512_min_epu16, _mm512_subs_epu16, _mm512_avg_epu16,
        others: _mm512_sra_epi16, _mm512_srl_epi16, _mm512_abs_epi16, negate_with32,
        masks: is_short_above32, _mm512_and_si512, replace_shorts32, is_zero32,
        order: slide32, _mm512_unpacklo_epi16, _mm512_unpackhi_epi16, _mm512_shuffle_epi32, join_halves32,
        bytes: _mm512_shuffle_epi8, _mm512_broadcast_i32x4,
        multiply: _mm512_madd_epi16, _mm512_mulhrs_epi16, _mm512_mullo_epi16,
    }
}

macro_rules! instructions {
    ($($simd:ident($lanes:literal): $floats:ident, $ints:ident, $shorts:ident, $mask:ident {
        eight: $eight:ty = $make_eight:expr,
        repeat: $repeat_floats:ident,
        set: $set_float:ident, $set_int:ident, $set_short:ident,
        load: $load_floats:ident, $load_ints:ident,
        quarter: $load_quarter:ident, $from_bytes:ident,
        half: $load_half:ident, $from_signed:ident, $from_unsigned:ident, $to_floats:ident,
        shorts: $load_shorts:ident, $load_rows:ident, $load_parts:ident, $sum_bytes:ident,
        narrow: $shorts_from_ints:ident, $spread:ident, $gather:ident,
        $(special: $look_up:ident, $fill_strips:ident, $load_from_strips:ident,)?
        repeat_bytes: $repeat_bytes:ident, $repeat_in_bytes:ident,
        rows: $bytes:ident, $repeat_byte:ident, $join_numbers:ident, $load_bytes:ident,
        bytes: $block:ty, $load_block:ident, $find_closest:ident,
        differences: $add_up_differences:ident, $add_up_four_differences:ident,
    })*) => {$(
        impl Simd for $simd {
            const LANES: usize = $lanes;
            const LIMITS_BYTES: bool = true;
            const IS_PORTABLE: bool = false;
            $(
                const CAN_LOOK_UP: bool = true;
                const HAS_STRIPS: bool = true;

                #[inline(always)]
                fn look_up(self, table: &[u8; 257], places: $shorts) -> $shorts {
                    $look_up(table, places)
                }

                #[inline(always)]
                fn fill_strips<T: Short>(
                    self,
                    rows: Rows<T, 64>,
                    strips: &mut [ColumnStrip; 8],
                ) {
                    strips::$fill_strips(rows, strips);
                }

                #[inline(always)]
                fn load_from_strips(self, strips: [&ColumnStrip; 2], step: &Step) -> $bytes {
                    strips::$load_from_strips(strips, step)
                }
            )?
            type Floats = $floats;
            type Ints = $ints;
            type Shorts = $shorts;
            type Bytes = $bytes;
            type Mask = $mask;
            type Block = $block;
            type Four = Xmm;
            type Eight = $eight;

            #[inline(always)]
            fn four(self) -> Xmm {
                Xmm(())
            }

            #[inline(always)]
            fn eight(self) -> $eight {
                $make_eight
            }

            #[inline(always)]
            fn floats(self, value: f32) -> $floats {
                run!($floats($set_float(value)))
            }

            #[inline(always)]
            fn load_floats(self, values: &[f32]) -> $floats {
                let values: &[f32; $lanes] = first(values);
                run!($floats($load_floats(values.as_ptr())))
            }

            #[inline(always)]
            fn repeat_floats<const GROUP: usize>(self, values: &[f32]) -> $floats {
                $repeat_floats::<GROUP>(values)
            }

            #[inline(always)]
            fn floats_from_ints(self, values: $ints) -> $floats {
                run!($floats($to_floats(values.0)))
            }

            #[inline(always)]
            fn ints(self, value: i32) -> $ints {
                run!($ints($set_int(value)))
            }

            #[inline(always)]
            fn load_ints(self, values: &[i32]) -> $ints {
                let values: &[i32; $lanes] = first(values);
                run!($ints($load_ints(values.as_ptr().cast())))
            }

            #[inline(always)]
            fn floats_from_shorts(self, values: &[i16]) -> $floats {
                let values: &[i16; $lanes] = first(values);
                run!($floats($to_floats($from_signed($load_half(values.as_ptr().cast())))))
            }

            #[inline(always)]
            fn ints_from_samples<T: Short>(self, values: &[T]) -> $ints {
                let values: &[T; $lanes] = first(values);
                if T::IS_BYTE {
                    return run!($ints($from_bytes($load_quarter(values.as_ptr().cast()))));
                }
                run!($ints($from_unsigned($load_half(values.as_ptr().cast()))))
            }

            #[inline(always)]
            fn short_pairs(self, first: i16, second: i16) -> $shorts {
                run!($shorts($set_int(i32::from(first as u16) | i32::from(second) << 16)))
            }

            #[inline(always)]
            fn shorts(self, value: i16) -> $shorts {
                run!($shorts($set_short(value)))
            }

            #[inline(always)]
            fn repeat_bytes(self, bytes: u64) -> $shorts {
                $repeat_bytes(bytes)
            }

            #[inline(always)]
            fn repeat_in_bytes(self, bytes: u64) -> $bytes {
                $repeat_in_bytes(bytes)
            }

            #[inline(always)]
            fn load_shorts<T: Short, const N: usize>(self, values: &[T]) -> $shorts {
                let values: &[T; N] = first(values);
                $load_shorts(values)
            }

            #[inline(always)]
            fn sum_bytes<T: Short, const W: usize, const C: usize, const N: usize>(
                self,
                rows: Rows<T, C>,
                y: usize,
                factors: &[$shorts; 4],
                start: i16,
            ) -> $shorts {
                $sum_bytes::<T, W, C, N>(rows, y, factors, self.shorts(start))
            }

            #[inline(always)]
            fn bytes(self, value: u8) -> $bytes {
                $repeat_byte(value)
            }

            #[inline(always)]
            fn bytes_of(self, numbers: [u64; 2]) -> $bytes {
                $join_numbers(numbers)
            }

            #[inline(always)]
            fn load_bytes<T: Short>(self, values: &[T]) -> $bytes {
                <$bytes>::load(values)
            }

            #[inline(always)]
            fn load_rows_of_bytes<T: Short, const W: usize, const B: usize>(
                self,
                rows: Rows<T, W, B>,
                y: usize,
            ) -> $bytes {
                $load_bytes(rows, y)
            }

            #[inline(always)]
            fn load_line<T: Short>(self, values: &[T]) -> $shorts {
                self.load_shorts::<T, { size_of::<$shorts>() / 2 }>(values)
            }

            #[inline(always)]
            fn load_rows<T: Short, const W: usize, const B: usize>(
                self,
                rows: Rows<T, W, B>,
                y: usize,
            ) -> $shorts {
                $load_rows(rows, y)
            }

            #[inline(always)]
            fn shorts_from_ints(self, values: &[i32]) -> $shorts {
                $shorts_from_ints(first(values))
            }

            #[inline(always)]
            fn spread(self, values: Shorts8) -> $shorts {
                $spread(values)
            }

            #[inline(always)]
            fn gather(self, values: $shorts) -> Shorts8 {
                $gather(values)
            }

            #[inline(always)]
            fn load_parts<T: Short>(self, parts: &[&[T; 8]]) -> $shorts {
                $load_parts(parts)
            }

            #[inline(always)]
            fn load_block(self, rows: Rows<u8, 8>) -> $block {
                $load_block(rows)
            }

            #[inline(always)]
            fn find_closest(
                self,
                block: $block,
                others: Rows<u8, 16>,
                prices: &[u16; 8],
            ) -> (u16, usize) {
                $find_closest(block, others, prices)
            }

            #[inline(always)]
            fn add_up_differences<const W: usize>(
                self,
                a: Rows<u8, W>,
                b: Rows<u8, W>,
                height: usize,
            ) -> u32 {
                $add_up_differences(a, b, height)
            }

            #[inline(always)]
            fn add_up_four_differences<const W: usize>(
                self,
                block: Rows<u8, W>,
                others: [Rows<u8, W>; 4],
                height: usize,
            ) -> [u32; 4] {
                $add_up_four_differences(block, others, height)
            }
        }
    )*};
}
instructions! {
    Xmm(4): Floats4, Ints4, Shorts8, Mask4 {
        eight: Twice<Xmm> = Twice(Xmm(()), Xmm(())),
        repeat: repeat_floats4,
        set: _mm_set1_ps, _mm_set1_epi32, _mm_set1_epi16,
        load: _mm_loadu_ps, _mm_loadu_si128,
        quarter: _mm_loadu_si32, _mm_cvtepu8_epi32,
        half: _mm_loadl_epi64, _mm_cvtepi16_epi32, _mm_cvtepu16_epi32, _mm_cvtepi32_ps,
        shorts: load_shorts8, load_rows8, load_parts8, sum_bytes8,
        narrow: shorts8_from_ints, spread8, gather8,
        repeat_bytes: repeat_bytes8, repeat_in_bytes16,
        rows: Bytes16, repeat16, join_numbers16, load16,
        bytes: [__m128i; 4], load_block16, find_closest16,
        differences: add_up_differences16, add_up_four_differences16,
    }
    Ymm(8): Floats8, Ints8, Shorts16, Mask8 {
        eight: Ymm = Ymm(()),
        repeat: repeat_floats8,
        set: _mm256_set1_ps, _mm256_set1_epi32, _mm256_set1_epi16,
        load: _mm256_loadu_ps, _mm256_loadu_si256,
        quarter: _mm_loadl_epi64, _mm256_cvtepu8_epi32,
        half: _mm_loadu_si128, _mm256_cvtepi16_epi32, _mm256_cvtepu16_epi32, _mm256_cvtepi32_ps,
        shorts: load_shorts16, load_rows16, load_parts16, sum_bytes16,
        narrow: shorts16_from_ints, spread16, gather16,
        repeat_bytes: repeat_bytes16, repeat_in_bytes32,
        rows: Bytes32, repeat32, join_numbers32, load32,
        bytes: [__m256i; 4], load_block32, find_closest32,
        differences: add_up_differences32, add_up_four_differences32,
    }
    Zmm(16): Floats16, Ints16, Shorts32, Mask16 {
        eight: Ymm = Ymm(()),
        repeat: repeat_floats16,
        set: _mm512_set1_ps, _mm512_set1_epi32, _mm512_set1_epi16,
        load: _mm512_loadu_ps, _mm512_loadu_si512,
        quarter: _mm_loadu_si128, _mm512_cvtepu8_epi32,
        half: _mm256_loadu_si256, _mm512_cvtepi16_epi32, _mm512_cvtepu16_epi32, _mm512_cvtepi32_ps,
        shorts: load_shorts32, load_rows32, load_parts32, sum_bytes32,
        narrow: shorts32_from_ints, spread32, gather32,
        special: look_up32, fill_strips64, load_from_strips64,
        repeat_bytes: repeat_bytes32, repeat_in_bytes64,
        rows: Bytes64, repeat64, join_numbers64, load64,
        bytes: [__m256i; 4], load_block32, find_closest32,
        differences: add_up_differences32, add_up_four_differences32,
    }
}

/// Turns 4 rows into columns, in each part with 128 bits.
macro_rules! transpose_parts {
    ($rows:expr, $low:ident, $high:ident, $join:ident) => {{
        let [a, b, c, d] = $rows;
        let (first, second) = ($low(a.0, b.0), $low(c.0, d.0));
        let (third, fourth) = ($high(a.0, b.0), $high(c.0, d.0));
        [
            $join::<0x44>(first, second),
            $join::<0xEE>(first, second),
            $join::<0x44>(third, fourth),
            $join::<0xEE>(third, fourth),
        ]
    }};
}

#[inline(always)]
fn transpose4(rows: &mut [Floats4; 4]) {
    run! {
        let [a, b, c, d] =
            transpose_parts!(*rows, _mm_unpacklo_ps, _mm_unpackhi_ps, _mm_shuffle_ps);
        *rows = [Floats4(a), Floats4(b), Floats4(c), Floats4(d)];
    }
}

#[inline(always)]
fn transpose8(rows: &mut [Floats8; 8]) {
    macro_rules! parts {
        ($rows:expr) => {
            transpose_parts!($rows, _mm256_unpacklo_ps, _mm256_unpackhi_ps, _mm256_shuffle_ps)
        };
    }
    run! {
        let [a, b, c, d, e, f, g, h] = *rows;
        let (above, below) = (parts!([a, b, c, d]), parts!([e, f, g, h]));
        for i in 0..4 {
            rows[i] = Floats8(_mm256_permute2f128_ps::<0x20>(above[i], below[i]));
            rows[i + 4] = Floats8(_mm256_permute2f128_ps::<0x31>(above[i], below[i]));
        }
    }
}

#[inline(always)]
fn transpose16(rows: &mut [Floats16; 16]) {
    macro_rules! parts {
        ($rows:expr) => {
            transpose_parts!($rows, _mm512_unpacklo_ps, _mm512_unpackhi_ps, _mm512_shuffle_ps)
        };
    }
    run! {
        let [a, b, c, d, e, f, g, h, i, j, k, l, m, n, o, p] = *rows;
        let (first, second) = (parts!([a, b, c, d]), parts!([e, f, g, h]));
        let (third, fourth) = (parts!([i, j, k, l]), parts!([m, n, o, p]));
        // The same again, with parts instead of numbers
        for i in 0..4 {
            let a = _mm512_shuffle_f32x4::<0x44>(first[i], second[i]);
            let b = _mm512_shuffle_f32x4::<0x44>(third[i], fourth[i]);
            let c = _mm512_shuffle_f32x4::<0xEE>(first[i], second[i]);
            let d = _mm512_shuffle_f32x4::<0xEE>(third[i], fourth[i]);
            rows[i] = Floats16(_mm512_shuffle_f32x4::<0x88>(a, b));
            rows[i + 4] = Floats16(_mm512_shuffle_f32x4::<0xDD>(a, b));
            rows[i + 8] = Floats16(_mm512_shuffle_f32x4::<0x88>(c, d));
            rows[i + 12] = Floats16(_mm512_shuffle_f32x4::<0xDD>(c, d));
        }
    }
}

#[inline(always)]
fn sum4(values: Ints4) -> i32 {
    run! {
        let pairs = _mm_add_epi32(values.0, _mm_unpackhi_epi64(values.0, values.0));
        _mm_cvtsi128_si32(_mm_add_epi32(pairs, _mm_shuffle_epi32::<1>(pairs)))
    }
}

#[inline(always)]
fn sum8(values: Ints8) -> i32 {
    let last = run!(Ints4(_mm256_extracti128_si256::<1>(values.0)));
    sum4(run!(Ints4(_mm256_castsi256_si128(values.0))) + last)
}

#[inline(always)]
fn sum16(values: Ints16) -> i32 {
    let last = run!(Ints8(_mm512_extracti64x4_epi64::<1>(values.0)));
    sum8(run!(Ints8(_mm512_castsi512_si256(values.0))) + last)
}

#[inline(always)]
fn store_samples4<T: Short>(values: Ints4, output: &mut [T; 4]) {
    store_shorts8(run!(Shorts8(_mm_packus_epi32(values.0, values.0))), output);
}

#[inline(always)]
fn store_samples8<T: Short>(values: Ints8, output: &mut [T; 8]) {
    let packed = run! {
        let packed = _mm256_packus_epi32(values.0, values.0);
        Shorts8(_mm256_castsi256_si128(_mm256_permute4x64_epi64::<0b1000>(packed)))
    };
    store_shorts8(packed, output);
}

#[inline(always)]
fn store_samples16<T: Short>(values: Ints16, output: &mut [T; 16]) {
    store_shorts16(run!(Shorts16(_mm512_cvtepi32_epi16(values.0))), output);
}

#[inline(always)]
fn store_closest4(values: Ints4, output: &mut [i16; 4]) {
    run!(_mm_storel_epi64(output.as_mut_ptr().cast(), _mm_packs_epi32(values.0, values.0)))
}

#[inline(always)]
fn store_closest8(values: Ints8, output: &mut [i16; 8]) {
    run! {
        let (first, second) =
            (_mm256_castsi256_si128(values.0), _mm256_extracti128_si256::<1>(values.0));
        _mm_storeu_si128(output.as_mut_ptr().cast(), _mm_packs_epi32(first, second))
    }
}

#[inline(always)]
fn store_closest16(values: Ints16, output: &mut [i16; 16]) {
    run!(_mm256_storeu_si256(output.as_mut_ptr().cast(), _mm512_cvtsepi32_epi16(values.0)))
}

#[inline(always)]
fn is_short_above8(a: Shorts8, b: Shorts8) -> Shorts8 {
    run!(Shorts8(_mm_cmpgt_epi16(a.0, b.0)))
}

#[inline(always)]
fn is_short_above16(a: Shorts16, b: Shorts16) -> Shorts16 {
    run!(Shorts16(_mm256_cmpgt_epi16(a.0, b.0)))
}

#[inline(always)]
fn is_short_above32(a: Shorts32, b: Shorts32) -> Shorts32 {
    run!(Shorts32(_mm512_movm_epi16(_mm512_cmpgt_epi16_mask(a.0, b.0))))
}

#[inline(always)]
fn replace_shorts8(values: Shorts8, mask: Shorts8, others: Shorts8) -> Shorts8 {
    run!(Shorts8(_mm_blendv_epi8(values.0, others.0, mask.0)))
}

#[inline(always)]
fn replace_shorts16(values: Shorts16, mask: Shorts16, others: Shorts16) -> Shorts16 {
    run!(Shorts16(_mm256_blendv_epi8(values.0, others.0, mask.0)))
}

#[inline(always)]
fn replace_shorts32(values: Shorts32, mask: Shorts32, others: Shorts32) -> Shorts32 {
    // Takes each bit from the second vector if it is set in the first one, or else from the third.
    run!(Shorts32(_mm512_ternarylogic_epi32::<0xCA>(mask.0, others.0, values.0)))
}

#[inline(always)]
fn is_zero8(values: Shorts8) -> bool {
    run!(_mm_testz_si128(values.0, values.0) == 1)
}

#[inline(always)]
fn is_zero16(values: Shorts16) -> bool {
    run!(_mm256_testz_si256(values.0, values.0) == 1)
}

#[inline(always)]
fn is_zero32(values: Shorts32) -> bool {
    run!(_mm512_test_epi32_mask(values.0, values.0) == 0)
}

#[inline(always)]
fn load_shorts8<T: Short, const N: usize>(values: &[T; N]) -> Shorts8 {
    let start = values.as_ptr();
    if T::IS_BYTE {
        return run!(Shorts8(_mm_cvtepu8_epi16(match N {
            8 => _mm_loadl_epi64(start.cast()),
            4 => _mm_loadu_si32(start.cast()),
            2 => _mm_loadu_si16(start.cast()),
            _ => panic!("there is no such vector"),
        })));
    }
    run!(Shorts8(match N {
        8 => _mm_loadu_si128(start.cast()),
        4 => _mm_loadl_epi64(start.cast()),
        2 => _mm_loadu_si32(start.cast()),
        _ => panic!("there is no such vector"),
    }))
}

#[inline(always)]
fn load_shorts16<T: Short, const N: usize>(values: &[T; N]) -> Shorts16 {
    assert!(N == 16);
    let start = values.as_ptr();
    if T::IS_BYTE {
        return run!(Shorts16(_mm256_cvtepu8_epi16(_mm_loadu_si128(start.cast()))));
    }
    run!(Shorts16(_mm256_loadu_si256(start.cast())))
}

#[inline(always)]
fn load_shorts32<T: Short, const N: usize>(values: &[T; N]) -> Shorts32 {
    assert!(N == 32);
    let start = values.as_ptr();
    if T::IS_BYTE {
        return run!(Shorts32(_mm512_cvtepu8_epi16(_mm256_loadu_si256(start.cast()))));
    }
    run!(Shorts32(_mm512_loadu_si512(start.cast())))
}

#[inline(always)]
fn load_rows8<T: Short, const W: usize, const B: usize>(rows: Rows<T, W, B>, y: usize) -> Shorts8 {
    if W == 8 {
        return load_shorts8(rows.row(y));
    }
    if T::IS_BYTE {
        return run!(Shorts8(_mm_cvtepu8_epi16(load_bytes(rows, y))));
    }
    let (first, second) = (load_shorts8(rows.row(y)), load_shorts8(rows.row(y + 1)));
    run!(Shorts8(_mm_unpacklo_epi64(first.0, second.0)))
}

#[inline(always)]
fn load_rows16<T: Short, const W: usize, const B: usize>(
    rows: Rows<T, W, B>,
    y: usize,
) -> Shorts16 {
    if T::IS_BYTE {
        return run!(Shorts16(_mm256_cvtepu8_epi16(load_16_bytes(rows, y))));
    }
    join8(load_rows8(rows, y), load_rows8(rows, y + 8 / W))
}

#[inline(always)]
fn load_rows32<T: Short, const W: usize, const B: usize>(
    rows: Rows<T, W, B>,
    y: usize,
) -> Shorts32 {
    if T::IS_BYTE {
        let (first, second) = (load_16_bytes(rows, y), load_16_bytes(rows, y + 16 / W));
        return run!(Shorts32(_mm512_cvtepu8_epi16(_mm256_set_m128i(second, first))));
    }
    join16(load_rows16(rows, y), load_rows16(rows, y + 16 / W))
}

/// Loads 8 bytes from one or two rows.
#[inline(always)]
fn load_bytes<T: Short, const W: usize, const B: usize>(rows: Rows<T, W, B>, y: usize) -> __m128i {
    assert!(T::IS_BYTE);
    match W {
        8 => run!(_mm_loadl_epi64(rows.row(y).as_ptr().cast())),
        4 => run! {
            let first = _mm_loadu_si32(rows.row(y).as_ptr().cast());
            _mm_insert_epi32::<1>(first, rows.row(y + 1).as_ptr().cast::<i32>().read_unaligned())
        },
        _ => panic!("there is no such vector"),
    }
}

/// The same for 16 bytes.
#[inline(always)]
fn load_16_bytes<T: Short, const W: usize, const B: usize>(
    rows: Rows<T, W, B>,
    y: usize,
) -> __m128i {
    let (first, second) = (load_bytes(rows, y), load_bytes(rows, y + 8 / W));
    run!(_mm_unpacklo_epi64(first, second))
}

#[inline(always)]
fn load_parts8<T: Short>(parts: &[&[T; 8]]) -> Shorts8 {
    load_shorts8(parts[0])
}

#[inline(always)]
fn load_parts16<T: Short>(parts: &[&[T; 8]]) -> Shorts16 {
    join8(load_parts8(parts), load_parts8(&parts[1..]))
}

#[inline(always)]
fn load_parts32<T: Short>(parts: &[&[T; 8]]) -> Shorts32 {
    join16(load_parts16(parts), load_parts16(&parts[2..]))
}

#[inline(always)]
fn shorts8_from_ints(values: &[i32; 8]) -> Shorts8 {
    let start = values.as_ptr();
    run!(Shorts8(_mm_packs_epi32(
        _mm_loadu_si128(start.cast()),
        _mm_loadu_si128(start.add(4).cast())
    )))
}

#[inline(always)]
fn shorts16_from_ints(values: &[i32; 16]) -> Shorts16 {
    let start = values.as_ptr();
    run! {
        let (first, second) =
            (_mm256_loadu_si256(start.cast()), _mm256_loadu_si256(start.add(8).cast()));
        Shorts16(_mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_packs_epi32(first, second)))
    }
}

#[inline(always)]
fn shorts32_from_ints(values: &[i32; 32]) -> Shorts32 {
    join16(shorts16_from_ints(first(values)), shorts16_from_ints(first(&values[16..])))
}

/// See [`Simd::spread`].
#[inline(always)]
fn spread8(values: Shorts8) -> Shorts8 {
    values
}

#[inline(always)]
fn spread16(values: Shorts8) -> Shorts16 {
    run!(Shorts16(_mm256_permute4x64_epi64::<0b01_01_00_00>(_mm256_castsi128_si256(values.0))))
}

fn spread32(_: Shorts8) -> Shorts32 {
    panic!("the vector is too large");
}

#[inline(always)]
fn gather8(values: Shorts8) -> Shorts8 {
    values
}

#[inline(always)]
fn gather16(values: Shorts16) -> Shorts8 {
    run!(Shorts8(_mm256_castsi256_si128(_mm256_permute4x64_epi64::<0b10_00>(values.0))))
}

fn gather32(_: Shorts32) -> Shorts8 {
    panic!("the vector is too large");
}

/// See [`Simd::look_up`]. An instruction can search in 128 bytes.
#[inline(always)]
fn look_up32(table: &[u8; 257], places: Shorts32) -> Shorts32 {
    let (parts, _) = table.as_chunks::<64>();
    run!({
        let load = |part: &[u8; 64]| _mm512_loadu_si512(part.as_ptr().cast());
        // The upper bytes are for the next places. There is none after the last one.
        let places = _mm512_mullo_epi16(places.0, _mm512_set1_epi16(0x101));
        let places = _mm512_adds_epu8(places, _mm512_set1_epi16(0x100));
        let low = _mm512_permutex2var_epi8(load(&parts[0]), places, load(&parts[1]));
        let high = _mm512_permutex2var_epi8(load(&parts[2]), places, load(&parts[3]));
        Shorts32(_mm512_mask_blend_epi8(_mm512_movepi8_mask(places), low, high))
    })
}

/// See [`Shorts::join_halves`].
fn join_halves8(_: Shorts8, _: Shorts8) -> [Shorts8; 2] {
    panic!("the vector is too small");
}

#[inline(always)]
fn join_halves16(first: Shorts16, second: Shorts16) -> [Shorts16; 2] {
    run!([
        Shorts16(_mm256_permute2x128_si256::<0x20>(first.0, second.0)),
        Shorts16(_mm256_permute2x128_si256::<0x31>(first.0, second.0))
    ])
}

fn join_halves32(_: Shorts32, _: Shorts32) -> [Shorts32; 2] {
    panic!("the vector is too large");
}

/// The places for repeating each byte 4 times, with a zero behind it. Each part with 128 bits has
/// all bytes before.
const REPEATED: Aligned<[u8; 64]> = {
    let mut places = [0x80; 64];
    let mut i = 0;
    while i < 32 {
        places[2 * i] = (i / 4) as u8;
        i += 1;
    }
    Aligned(places)
};

#[inline(always)]
fn repeat_bytes8(bytes: u64) -> Shorts8 {
    run! {
        let places = _mm_load_si128(const { &REPEATED }.0.as_ptr().cast());
        Shorts8(_mm_shuffle_epi8(_mm_cvtsi64_si128(bytes as i64), places))
    }
}

#[inline(always)]
fn repeat_bytes16(bytes: u64) -> Shorts16 {
    run! {
        let places = _mm256_load_si256(const { &REPEATED }.0.as_ptr().cast());
        Shorts16(_mm256_shuffle_epi8(_mm256_set1_epi64x(bytes as i64), places))
    }
}

#[inline(always)]
fn repeat_bytes32(bytes: u64) -> Shorts32 {
    run! {
        let places = _mm512_load_si512(const { &REPEATED }.0.as_ptr().cast());
        Shorts32(_mm512_shuffle_epi8(_mm512_set1_epi64(bytes as i64), places))
    }
}

/// The places of the bytes that are multiplied with each pair of factors. Each part with 128 bits
/// has those for 8 results. If `W` is 4, they are for two rows, which have 8 bytes each. `step` is
/// how much later the bytes of the next part start.
const fn places<const W: usize, const L: usize>(step: usize) -> [Aligned<[u8; L]>; 4] {
    let mut places = [Aligned([0; L]); 4];
    let mut i = 0;
    while i < 4 * L {
        let (pair, x) = (i / L, i % L);
        let (part, result) = (x / 16, x % 16 / 2);
        let start = if W == 4 { result / 4 * 8 + result % 4 } else { result };
        places[pair].0[x] = (part * step + start + x % 2 + 2 * pair) as u8;
        i += 1;
    }
    places
}

/// Loads the bytes for 8 results of [`Simd::sum_bytes`]. `part` is the number of those before.
#[inline(always)]
fn load_part<T: Short, const W: usize, const C: usize>(
    rows: Rows<T, C>,
    y: usize,
    part: usize,
) -> __m128i {
    assert!(T::IS_BYTE);
    if W == 4 {
        return load_16_bytes(rows.columns::<8>(0), y + 2 * part);
    }
    let (row, column) = (y + 8 * part / W, 8 * part % W);
    let bytes: &[T; 16] = first(&rows.row(row)[column..]);
    run!(_mm_loadu_si128(bytes.as_ptr().cast()))
}

#[inline(always)]
fn sum_bytes8<T: Short, const W: usize, const C: usize, const N: usize>(
    rows: Rows<T, C>,
    y: usize,
    factors: &[Shorts8; 4],
    Shorts8(mut sum): Shorts8,
) -> Shorts8 {
    let bytes = load_part::<T, W, C>(rows, y, 0);
    let places = const { &places::<W, 16>(0) };
    for i in 0..N / 2 {
        run! {
            let pairs = _mm_shuffle_epi8(bytes, _mm_load_si128(places[i].0.as_ptr().cast()));
            sum = _mm_add_epi16(sum, _mm_maddubs_epi16(pairs, factors[i].0));
        }
    }
    Shorts8(sum)
}

#[inline(always)]
fn sum_bytes16<T: Short, const W: usize, const C: usize, const N: usize>(
    rows: Rows<T, C>,
    y: usize,
    factors: &[Shorts16; 4],
    Shorts16(mut sum): Shorts16,
) -> Shorts16 {
    let (first, second) = (load_part::<T, W, C>(rows, y, 0), load_part::<T, W, C>(rows, y, 1));
    let bytes = run!(_mm256_set_m128i(second, first));
    let places = const { &places::<W, 32>(0) };
    for i in 0..N / 2 {
        run! {
            let pairs = _mm256_shuffle_epi8(bytes, _mm256_load_si256(places[i].0.as_ptr().cast()));
            sum = _mm256_add_epi16(sum, _mm256_maddubs_epi16(pairs, factors[i].0));
        }
    }
    Shorts16(sum)
}

#[inline(always)]
fn sum_bytes32<T: Short, const W: usize, const C: usize, const N: usize>(
    rows: Rows<T, C>,
    y: usize,
    factors: &[Shorts32; 4],
    Shorts32(mut sum): Shorts32,
) -> Shorts32 {
    if W == 32 {
        // All parts come from the same row, whose bytes are loaded together. The mask leaves out what
        // is behind them.
        assert!(T::IS_BYTE && C < 64);
        let row = rows.row(y).as_ptr().cast();
        let bytes = run!(_mm512_maskz_loadu_epi8((1 << C) - 1, row));
        let places = const { &places::<W, 64>(8) };
        for i in 0..N / 2 {
            run! {
                let places = _mm512_load_si512(places[i].0.as_ptr().cast());
                let pairs = _mm512_permutexvar_epi8(places, bytes);
                sum = _mm512_add_epi16(sum, _mm512_maddubs_epi16(pairs, factors[i].0));
            }
        }
        return Shorts32(sum);
    }
    let parts = [0, 1, 2, 3].map(|part| load_part::<T, W, C>(rows, y, part));
    let places = const { &places::<W, 64>(0) };
    run! {
        let (first, last) =
            (_mm256_set_m128i(parts[1], parts[0]), _mm256_set_m128i(parts[3], parts[2]));
        let bytes = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(first), last);
        for i in 0..N / 2 {
            let pairs = _mm512_shuffle_epi8(bytes, _mm512_load_si512(places[i].0.as_ptr().cast()));
            sum = _mm512_add_epi16(sum, _mm512_maddubs_epi16(pairs, factors[i].0));
        }
    }
    Shorts32(sum)
}

/// Leaves out the first numbers of a vector, see [`Shorts::slide`].
#[inline(always)]
fn slide8(values: Shorts8, count: usize, next: Shorts8) -> Shorts8 {
    match count {
        0 => values,
        1 => run!(Shorts8(_mm_alignr_epi8::<8>(next.0, values.0))),
        2 => next,
        _ => panic!("a vector has 2 times 4 numbers"),
    }
}

#[inline(always)]
fn slide16(values: Shorts16, count: usize, next: Shorts16) -> Shorts16 {
    let middle = run!(_mm256_permute2x128_si256::<0x21>(values.0, next.0));
    match count {
        0 => values,
        1 => run!(Shorts16(_mm256_alignr_epi8::<8>(middle, values.0))),
        2 => Shorts16(middle),
        3 => run!(Shorts16(_mm256_alignr_epi8::<8>(next.0, middle))),
        4 => next,
        _ => panic!("a vector has 4 times 4 numbers"),
    }
}

#[inline(always)]
fn slide32(values: Shorts32, count: usize, next: Shorts32) -> Shorts32 {
    run!(Shorts32(match count {
        0 => values.0,
        1 => _mm512_alignr_epi64::<1>(next.0, values.0),
        2 => _mm512_alignr_epi64::<2>(next.0, values.0),
        3 => _mm512_alignr_epi64::<3>(next.0, values.0),
        4 => _mm512_alignr_epi64::<4>(next.0, values.0),
        5 => _mm512_alignr_epi64::<5>(next.0, values.0),
        6 => _mm512_alignr_epi64::<6>(next.0, values.0),
        7 => _mm512_alignr_epi64::<7>(next.0, values.0),
        8 => next.0,
        _ => panic!("a vector has 8 times 4 numbers"),
    }))
}

/// Makes a vector from two smaller ones.
#[inline(always)]
fn join8(first: Shorts8, second: Shorts8) -> Shorts16 {
    run!(Shorts16(_mm256_inserti128_si256::<1>(_mm256_castsi128_si256(first.0), second.0)))
}

#[inline(always)]
fn join16(first: Shorts16, second: Shorts16) -> Shorts32 {
    run!(Shorts32(_mm512_inserti64x4::<1>(_mm512_castsi256_si512(first.0), second.0)))
}

#[inline(always)]
fn store_rows8<T: Short, const W: usize, const B: usize>(
    values: Shorts8,
    rows: &mut RowsMut<T, W, B>,
    y: usize,
) {
    store_shorts8(values, rows.row(y));
    if W == 4 {
        let second = run!(Shorts8(_mm_unpackhi_epi64(values.0, values.0)));
        store_shorts8(second, rows.row(y + 1));
    }
}

#[inline(always)]
fn store_rows16<T: Short, const W: usize, const B: usize>(
    values: Shorts16,
    rows: &mut RowsMut<T, W, B>,
    y: usize,
) {
    store_rows8(run!(Shorts8(_mm256_castsi256_si128(values.0))), rows, y);
    store_rows8(run!(Shorts8(_mm256_extracti128_si256::<1>(values.0))), rows, y + 8 / W);
}

#[inline(always)]
fn store_rows32<T: Short, const W: usize, const B: usize>(
    values: Shorts32,
    rows: &mut RowsMut<T, W, B>,
    y: usize,
) {
    store_rows16(run!(Shorts16(_mm512_castsi512_si256(values.0))), rows, y);
    store_rows16(run!(Shorts16(_mm512_extracti64x4_epi64::<1>(values.0))), rows, y + 16 / W);
}

#[inline(always)]
fn negate_with8(values: Shorts8, others: Shorts8) -> Shorts8 {
    run!(Shorts8(_mm_sign_epi16(values.0, others.0)))
}

#[inline(always)]
fn negate_with16(values: Shorts16, others: Shorts16) -> Shorts16 {
    run!(Shorts16(_mm256_sign_epi16(values.0, others.0)))
}

#[inline(always)]
fn negate_with32(values: Shorts32, others: Shorts32) -> Shorts32 {
    run! {
        let mask = _mm512_movepi16_mask(others.0);
        Shorts32(_mm512_mask_sub_epi16(values.0, mask, _mm512_setzero_si512(), values.0))
    }
}

#[inline(always)]
fn store_shorts8<T: Short, const N: usize>(values: Shorts8, output: &mut [T; N]) {
    let start = output.as_mut_ptr();
    if T::IS_BYTE {
        return run! {
            let bytes = _mm_packus_epi16(values.0, values.0);
            match N {
                8 => _mm_storel_epi64(start.cast(), bytes),
                4 => _mm_storeu_si32(start.cast(), bytes),
                2 => _mm_storeu_si16(start.cast(), bytes),
                _ => panic!("there is no such vector"),
            }
        };
    }
    run!(match N {
        8 => _mm_storeu_si128(start.cast(), values.0),
        4 => _mm_storel_epi64(start.cast(), values.0),
        2 => _mm_storeu_si32(start.cast(), values.0),
        _ => panic!("there is no such vector"),
    })
}

#[inline(always)]
fn store_shorts16<T: Short, const N: usize>(values: Shorts16, output: &mut [T; N]) {
    assert!(N == 16);
    let start = output.as_mut_ptr();
    if T::IS_BYTE {
        let (first, second) =
            run!((_mm256_castsi256_si128(values.0), _mm256_extracti128_si256::<1>(values.0)));
        return run!(_mm_storeu_si128(start.cast(), _mm_packus_epi16(first, second)));
    }
    run!(_mm256_storeu_si256(start.cast(), values.0))
}

#[inline(always)]
fn store_shorts32<T: Short, const N: usize>(values: Shorts32, output: &mut [T; N]) {
    assert!(N == 32);
    let start = output.as_mut_ptr();
    if T::IS_BYTE {
        return run! {
            let bytes = _mm512_packus_epi16(values.0, values.0);
            let places = _mm512_setr_epi64(0, 2, 4, 6, 0, 0, 0, 0);
            let bytes = _mm512_castsi512_si256(_mm512_permutexvar_epi64(places, bytes));
            _mm256_storeu_si256(start.cast(), bytes)
        };
    }
    run!(_mm512_storeu_si512(start.cast(), values.0))
}

#[inline(always)]
fn repeat_floats4<const GROUP: usize>(values: &[f32]) -> Floats4 {
    run!(Floats4(match GROUP {
        2 => {
            let values: &[f32; 2] = first(values);
            _mm_setr_ps(values[0], values[0], values[1], values[1])
        }
        4 => _mm_set1_ps(values[0]),
        _ => unreachable!("the size of a group is 2 or 4"),
    }))
}

#[inline(always)]
fn repeat_floats8<const GROUP: usize>(values: &[f32]) -> Floats8 {
    run!(Floats8(match GROUP {
        2 => {
            let values: &[f32; 4] = first(values);
            let values = _mm256_castps128_ps256(_mm_loadu_ps(values.as_ptr()));
            _mm256_permutevar8x32_ps(values, _mm256_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3))
        }
        4 => {
            let values: &[f32; 2] = first(values);
            _mm256_set_m128(_mm_set1_ps(values[1]), _mm_set1_ps(values[0]))
        }
        _ => unreachable!("the size of a group is 2 or 4"),
    }))
}

#[inline(always)]
fn repeat_floats16<const GROUP: usize>(values: &[f32]) -> Floats16 {
    run!(Floats16(match GROUP {
        2 => {
            let values: &[f32; 8] = first(values);
            let places = _mm512_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7);
            let values = _mm512_castps256_ps512(_mm256_loadu_ps(values.as_ptr()));
            _mm512_permutexvar_ps(places, values)
        }
        4 => {
            let values: &[f32; 4] = first(values);
            let places = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
            let values = _mm512_castps128_ps512(_mm_loadu_ps(values.as_ptr()));
            _mm512_permutexvar_ps(places, values)
        }
        _ => unreachable!("the size of a group is 2 or 4"),
    }))
}

#[inline(always)]
fn only4(values: Floats4, mask: Mask4) -> Floats4 {
    run!(Floats4(_mm_and_ps(values.0, _mm_castsi128_ps(mask.0))))
}

#[inline(always)]
fn only8(values: Floats8, mask: Mask8) -> Floats8 {
    run!(Floats8(_mm256_and_ps(values.0, _mm256_castsi256_ps(mask.0))))
}

#[inline(always)]
fn only16(values: Floats16, mask: Mask16) -> Floats16 {
    run!(Floats16(_mm512_maskz_mov_ps(mask.0, values.0)))
}

#[inline(always)]
fn is_above4(a: Floats4, b: Floats4) -> Mask4 {
    run!(Mask4(_mm_castps_si128(_mm_cmpgt_ps(a.0, b.0))))
}

#[inline(always)]
fn is_above8(a: Floats8, b: Floats8) -> Mask8 {
    run!(Mask8(_mm256_castps_si256(_mm256_cmp_ps::<_CMP_GT_OQ>(a.0, b.0))))
}

#[inline(always)]
fn is_above16(a: Floats16, b: Floats16) -> Mask16 {
    run!(Mask16(_mm512_cmp_ps_mask::<_CMP_GT_OQ>(a.0, b.0)))
}

#[inline(always)]
fn replace4(values: Ints4, mask: Mask4, others: Ints4) -> Ints4 {
    run! {
        let (values, others) = (_mm_castsi128_ps(values.0), _mm_castsi128_ps(others.0));
        Ints4(_mm_castps_si128(_mm_blendv_ps(values, others, _mm_castsi128_ps(mask.0))))
    }
}

#[inline(always)]
fn replace8(values: Ints8, mask: Mask8, others: Ints8) -> Ints8 {
    run! {
        let (values, others) = (_mm256_castsi256_ps(values.0), _mm256_castsi256_ps(others.0));
        Ints8(_mm256_castps_si256(_mm256_blendv_ps(values, others, _mm256_castsi256_ps(mask.0))))
    }
}

#[inline(always)]
fn replace16(values: Ints16, mask: Mask16, others: Ints16) -> Ints16 {
    run!(Ints16(_mm512_mask_blend_epi32(mask.0, values.0, others.0)))
}

/// Takes the lower halves of numbers with 32 bits from the first vector, and the upper ones from
/// the second.
#[inline(always)]
fn alternate8(first: __m128i, second: __m128i) -> __m128i {
    run!(_mm_blend_epi16::<0xAA>(first, second))
}

#[inline(always)]
fn alternate16(first: __m256i, second: __m256i) -> __m256i {
    run!(_mm256_blend_epi16::<0xAA>(first, second))
}

#[inline(always)]
fn alternate32(first: __m512i, second: __m512i) -> __m512i {
    run!(_mm512_mask_blend_epi16(0xAAAA_AAAA, first, second))
}

/// See [`Simd::load_block`]. Each vector has two rows.
#[inline(always)]
fn load_block16(rows: Rows<u8, 8>) -> [__m128i; 4] {
    let mut block = [run!(_mm_setzero_si128()); 4];
    for (i, pair) in block.iter_mut().enumerate() {
        *pair = load_pair(rows.row(2 * i), rows.row(2 * i + 1));
    }
    block
}

/// The same for vectors with a row in each half.
#[inline(always)]
fn load_block32(rows: Rows<u8, 8>) -> [__m256i; 4] {
    let mut block = [run!(_mm256_setzero_si256()); 4];
    for (i, pair) in block.iter_mut().enumerate() {
        // Each half only needs its first 8 bytes.
        let rows = run!(_mm256_castsi128_si256(load_pair(rows.row(2 * i), rows.row(2 * i + 1))));
        *pair = run!(_mm256_permute4x64_epi64::<0b01_01_00_00>(rows));
    }
    block
}

/// See [`Simd::find_closest`].
#[inline(always)]
fn find_closest16(block: [__m128i; 4], others: Rows<u8, 16>, prices: &[u16; 8]) -> (u16, usize) {
    let mut sums = run!(_mm_loadu_si128(prices.as_ptr().cast()));
    for (i, rows) in block.into_iter().enumerate() {
        let (above, below) = (others.row(2 * i).as_ptr(), others.row(2 * i + 1).as_ptr());
        run! {
            let (above, below) = (_mm_loadu_si128(above.cast()), _mm_loadu_si128(below.cast()));
            // The left half of each row, and then the right one
            sums = _mm_adds_epu16(sums, _mm_mpsadbw_epu8::<0b000>(above, rows));
            sums = _mm_adds_epu16(sums, _mm_mpsadbw_epu8::<0b101>(above, rows));
            sums = _mm_adds_epu16(sums, _mm_mpsadbw_epu8::<0b010>(below, rows));
            sums = _mm_adds_epu16(sums, _mm_mpsadbw_epu8::<0b111>(below, rows));
        }
    }
    find_lowest(sums)
}

/// The same for two rows at a time.
#[inline(always)]
fn find_closest32(block: [__m256i; 4], others: Rows<u8, 16>, prices: &[u16; 8]) -> (u16, usize) {
    let mut sums = run!(_mm256_setzero_si256());
    for (i, rows) in block.into_iter().enumerate() {
        let (above, below) = (others.row(2 * i).as_ptr(), others.row(2 * i + 1).as_ptr());
        run! {
            let (above, below) = (_mm_loadu_si128(above.cast()), _mm_loadu_si128(below.cast()));
            let others = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(above), below);
            sums = _mm256_add_epi16(sums, _mm256_mpsadbw_epu8::<0b000_000>(others, rows));
            sums = _mm256_add_epi16(sums, _mm256_mpsadbw_epu8::<0b101_101>(others, rows));
        }
    }
    find_lowest(run! {
        let (above, below) = (_mm256_castsi256_si128(sums), _mm256_extracti128_si256::<1>(sums));
        let prices = _mm_loadu_si128(prices.as_ptr().cast());
        _mm_adds_epu16(_mm_add_epi16(above, below), prices)
    })
}

/// The lowest number, and the first place that has it.
#[inline(always)]
fn find_lowest(numbers: __m128i) -> (u16, usize) {
    let lowest = run!(_mm_cvtsi128_si32(_mm_minpos_epu16(numbers))) as u32;
    (lowest as u16, (lowest >> 16) as usize)
}

/// See [`Simd::add_up_differences`]. This works with 16 bytes at a time.
#[inline(always)]
fn add_up_differences16<const W: usize>(a: Rows<u8, W>, b: Rows<u8, W>, height: usize) -> u32 {
    let mut sum = run!(_mm_setzero_si128());
    let (a, b) = (a.pairs(), b.pairs());
    for y in 0..height / 2 {
        let (above, below) = ((a[0].row(y), b[0].row(y)), (a[1].row(y), b[1].row(y)));
        if W < 16 {
            let (a, b) = (load_pair(above.0, below.0), load_pair(above.1, below.1));
            sum = run!(_mm_add_epi64(sum, _mm_sad_epu8(a, b)));
            continue;
        }
        for (a, b) in [above, below] {
            for x in (0..W).step_by(16) {
                let (a, b): (&[u8; 16], &[u8; 16]) = (first(&a[x..]), first(&b[x..]));
                let (a, b) = (a.as_ptr().cast(), b.as_ptr().cast());
                let part = run!(_mm_sad_epu8(_mm_loadu_si128(a), _mm_loadu_si128(b)));
                sum = run!(_mm_add_epi64(sum, part));
            }
        }
    }
    run!(_mm_cvtsi128_si32(_mm_add_epi64(sum, _mm_unpackhi_epi64(sum, sum))) as u32)
}

/// The same for up to 32 bytes at a time.
#[inline(always)]
fn add_up_differences32<const W: usize>(a: Rows<u8, W>, b: Rows<u8, W>, height: usize) -> u32 {
    if W < 32 {
        return add_up_differences16(a, b, height);
    }
    let mut sum = run!(_mm256_setzero_si256());
    for y in 0..height {
        let (a, b) = (a.row(y), b.row(y));
        for x in (0..W).step_by(32) {
            let (a, b): (&[u8; 32], &[u8; 32]) = (first(&a[x..]), first(&b[x..]));
            let (a, b) = (a.as_ptr().cast(), b.as_ptr().cast());
            let part = run!(_mm256_sad_epu8(_mm256_loadu_si256(a), _mm256_loadu_si256(b)));
            sum = run!(_mm256_add_epi64(sum, part));
        }
    }
    // The sums have less than 32 bits.
    sum8(Ints8(sum)) as u32
}

/// See [`Simd::add_up_four_differences`]. This works with 16 bytes at a time.
#[inline(always)]
fn add_up_four_differences16<const W: usize>(
    block: Rows<u8, W>,
    others: [Rows<u8, W>; 4],
    height: usize,
) -> [u32; 4] {
    let mut sums = [run!(_mm_setzero_si128()); 4];
    if W < 16 {
        let (block, others) = (block.pairs(), others.map(Rows::pairs));
        for y in 0..height / 2 {
            let samples = load_pair(block[0].row(y), block[1].row(y));
            for (sum, other) in sums.iter_mut().zip(&others) {
                let other = load_pair(other[0].row(y), other[1].row(y));
                *sum = run!(_mm_add_epi64(*sum, _mm_sad_epu8(samples, other)));
            }
        }
        return add_halves(sums);
    }
    for y in 0..height {
        for x in (0..W).step_by(16) {
            let samples: &[u8; 16] = first(&block.row(y)[x..]);
            let samples = run!(_mm_loadu_si128(samples.as_ptr().cast()));
            for (sum, other) in sums.iter_mut().zip(&others) {
                let other: &[u8; 16] = first(&other.row(y)[x..]);
                let other = run!(_mm_loadu_si128(other.as_ptr().cast()));
                *sum = run!(_mm_add_epi64(*sum, _mm_sad_epu8(samples, other)));
            }
        }
    }
    add_halves(sums)
}

/// The same for up to 32 bytes at a time.
#[inline(always)]
fn add_up_four_differences32<const W: usize>(
    block: Rows<u8, W>,
    others: [Rows<u8, W>; 4],
    height: usize,
) -> [u32; 4] {
    if W < 16 {
        return add_up_four_differences16(block, others, height);
    }
    let mut sums = [run!(_mm256_setzero_si256()); 4];
    if W == 16 {
        let (block, others) = (block.pairs(), others.map(Rows::pairs));
        for y in 0..height / 2 {
            let samples = load_two_rows(first(block[0].row(y)), first(block[1].row(y)));
            for (sum, other) in sums.iter_mut().zip(&others) {
                let other = load_two_rows(first(other[0].row(y)), first(other[1].row(y)));
                *sum = run!(_mm256_add_epi64(*sum, _mm256_sad_epu8(samples, other)));
            }
        }
    } else {
        for y in 0..height {
            for x in (0..W).step_by(32) {
                let samples: &[u8; 32] = first(&block.row(y)[x..]);
                let samples = run!(_mm256_loadu_si256(samples.as_ptr().cast()));
                for (sum, other) in sums.iter_mut().zip(&others) {
                    let other: &[u8; 32] = first(&other.row(y)[x..]);
                    let other = run!(_mm256_loadu_si256(other.as_ptr().cast()));
                    *sum = run!(_mm256_add_epi64(*sum, _mm256_sad_epu8(samples, other)));
                }
            }
        }
    }
    let mut halves = [run!(_mm_setzero_si128()); 4];
    for (half, sum) in halves.iter_mut().zip(sums) {
        *half = run! {
            _mm_add_epi64(_mm256_castsi256_si128(sum), _mm256_extracti128_si256::<1>(sum))
        };
    }
    add_halves(halves)
}

/// Adds the upper half of each vector to the lower one. The sums have less than 32 bits.
#[inline(always)]
fn add_halves([a, b, c, d]: [__m128i; 4]) -> [u32; 4] {
    let sums = run! {
        let first = _mm_add_epi64(_mm_unpacklo_epi64(a, b), _mm_unpackhi_epi64(a, b));
        let second = _mm_add_epi64(_mm_unpacklo_epi64(c, d), _mm_unpackhi_epi64(c, d));
        let (first, second) = (_mm_castsi128_ps(first), _mm_castsi128_ps(second));
        _mm_castps_si128(_mm_shuffle_ps::<0b10_00_10_00>(first, second))
    };
    let mut output = [0; 4];
    Ints4(sums).store(&mut output);
    output.map(|sum| sum as u32)
}

/// Loads two rows with 16 bytes.
#[inline(always)]
fn load_two_rows(a: &[u8; 16], b: &[u8; 16]) -> __m256i {
    run! {
        let (a, b) = (_mm_loadu_si128(a.as_ptr().cast()), _mm_loadu_si128(b.as_ptr().cast()));
        _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(a), b)
    }
}

/// Loads two rows with 4 or 8 bytes.
#[inline(always)]
fn load_pair<const W: usize>(a: &[u8; W], b: &[u8; W]) -> __m128i {
    let (a, b) = (a.as_ptr(), b.as_ptr());
    run!(match W {
        4 => _mm_unpacklo_epi32(_mm_loadu_si32(a.cast()), _mm_loadu_si32(b.cast())),
        8 => _mm_unpacklo_epi64(_mm_loadl_epi64(a.cast()), _mm_loadl_epi64(b.cast())),
        _ => panic!("there is no such vector"),
    })
}
