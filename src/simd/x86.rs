//! Vectors for x86 processors.
#![allow(unsafe_code)]

use super::{first, first_mut, Floats, Ints, Mask, Rows, RowsMut, Short, Shorts, Simd, Twice};
use std::arch::x86_64::*;
use std::ops::{Add, Mul, Neg, Sub};
use std::sync::OnceLock;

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

impl Level {
    #[inline]
    pub fn get() -> Self {
        static LEVEL: OnceLock<Level> = OnceLock::new();
        *LEVEL.get_or_init(Level::find)
    }

    fn find() -> Self {
        macro_rules! has {
            ($($feature:tt)*) => { true $(&& is_x86_feature_detected!($feature))* };
        }
        if !has!("sse4.1") {
            Level::Lower
        } else if !has!("avx2" "bmi1" "bmi2" "fma" "lzcnt" "popcnt") {
            Level::Sse4(Twice(Xmm(()), Xmm(())))
        } else if has!("avx512f" "avx512bw" "avx512dq" "avx512vl" "avx512vbmi" "avx512vnni") {
            Level::Avx512(Zmm(()))
        } else {
            Level::Avx2(Ymm(()))
        }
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
        pub(crate) struct $name($vector);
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
    Add::add for Shorts8 = _mm_add_epi16;
    Add::add for Shorts16 = _mm256_add_epi16;
    Add::add for Shorts32 = _mm512_add_epi16;
    Sub::sub for Shorts8 = _mm_sub_epi16;
    Sub::sub for Shorts16 = _mm256_sub_epi16;
    Sub::sub for Shorts32 = _mm512_sub_epi16;
}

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
        parts: $take_turns:ident, $only:ident, $look_up:ident, $move_on:ident,
        compare: $above_float:ident, $above:ident, $equal:ident, $replace:ident,
        store: $store_floats:ident, $store_ints:ident,
        shift: $shift:ident, $shift_left:ident,
        limits: $max:ident, $min:ident, $add:ident, $subtract:ident, $set:ident,
        casts: $to_floats:ident, $to_ints:ident,
        shorts: $pack:ident, $alternate:ident,
        others: $transpose:ident, $store_samples:ident, $sum:ident, $shuffle:ident,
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
            fn take_turns<const GROUP: usize>(self, other: Self) -> Self {
                $take_turns::<GROUP>(self, other)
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
            fn shift_left(self, bits: u32) -> Self {
                run!($ints($shift_left(self.0, _mm_cvtsi32_si128(bits as i32))))
            }

            #[inline(always)]
            fn shift_right(self, bits: u32) -> Self {
                run!($ints($shift(self.0, _mm_cvtsi32_si128(bits as i32))))
            }

            #[inline(always)]
            fn min(self, other: Self) -> Self {
                run!($ints($min(self.0, other.0)))
            }

            #[inline(always)]
            fn max(self, other: Self) -> Self {
                run!($ints($max(self.0, other.0)))
            }

            #[inline(always)]
            fn is(self, other: Self) -> $mask {
                run!($mask($equal(self.0, other.0)))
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
            fn look_up(self, table: &[i32; 8]) -> Self {
                $look_up(self, table)
            }

            #[inline(always)]
            fn move_on<const N: usize>(self, next: Self) -> Self {
                $move_on::<N>(self, next)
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
            fn store_samples(self, output: &mut [u16]) {
                $store_samples(self, first_mut(output));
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
        parts: take_turns4, only4, look_up4, move_on4,
        compare: is_above4, _mm_cmpgt_epi32, _mm_cmpeq_epi32, replace4,
        store: _mm_storeu_ps, _mm_storeu_si128,
        shift: _mm_sra_epi32, _mm_sll_epi32,
        limits: _mm_max_epi32, _mm_min_epi32, _mm_add_epi32, _mm_sub_epi32, _mm_set1_epi32,
        casts: _mm_castsi128_ps, _mm_castps_si128,
        shorts: _mm_packs_epi32, alternate8,
        others: transpose4, store_samples4, sum4, _mm_shuffle_ps,
    }
    Floats8, Ints8, Shorts16, Mask8 {
        floats: _mm256_xor_ps, _mm256_andnot_ps, _mm256_min_ps, _mm256_cvtps_epi32, _mm256_set1_ps,
        parts: take_turns8, only8, look_up8, move_on8,
        compare: is_above8, _mm256_cmpgt_epi32, _mm256_cmpeq_epi32, replace8,
        store: _mm256_storeu_ps, _mm256_storeu_si256,
        shift: _mm256_sra_epi32, _mm256_sll_epi32,
        limits: _mm256_max_epi32, _mm256_min_epi32, _mm256_add_epi32, _mm256_sub_epi32, _mm256_set1_epi32,
        casts: _mm256_castsi256_ps, _mm256_castps_si256,
        shorts: _mm256_packs_epi32, alternate16,
        others: transpose8, store_samples8, sum8, _mm256_shuffle_ps,
    }
    Floats16, Ints16, Shorts32, Mask16 {
        floats: _mm512_xor_ps, _mm512_andnot_ps, _mm512_min_ps, _mm512_cvtps_epi32, _mm512_set1_ps,
        parts: take_turns16, only16, look_up16, move_on16,
        compare: is_above16, _mm512_cmpgt_epi32_mask, _mm512_cmpeq_epi32_mask, replace16,
        store: _mm512_storeu_ps, _mm512_storeu_si512,
        shift: _mm512_sra_epi32, _mm512_sll_epi32,
        limits: _mm512_max_epi32, _mm512_min_epi32, _mm512_add_epi32, _mm512_sub_epi32, _mm512_set1_epi32,
        casts: _mm512_castsi512_ps, _mm512_castps_si512,
        shorts: _mm512_packs_epi32, alternate32,
        others: transpose16, store_samples16, sum16, _mm512_shuffle_ps,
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

macro_rules! shorts {
    ($($shorts:ident, $ints:ident {
        store: $store:ident, $store_rows:ident,
        limits: $max:ident, $min:ident, $set:ident,
        unsigned: $min_unsigned:ident, $reduce:ident,
        others: $shift:ident, $shift_unsigned:ident, $abs:ident, $negate_with:ident,
        masks: $above:ident, $and:ident, $replace:ident, $is_zero:ident,
        interleave: $low:ident, $high:ident,
        multiply: $multiply:ident, $multiply_high:ident, $multiply_low:ident,
    })*) => {$(
        impl Shorts for $shorts {
            type Ints = $ints;

            #[inline(always)]
            fn store<T: Short, const N: usize>(self, output: &mut [T]) {
                let output: &mut [T; N] = first_mut(output);
                $store(self, output);
            }

            #[inline(always)]
            fn store_rows<T: Short, const W: usize>(self, rows: &mut RowsMut<T, W>, y: usize) {
                $store_rows(self, rows, y);
            }

            #[inline(always)]
            fn clamp(self, lowest: i16, highest: i16) -> Self {
                run!($shorts($min($max(self.0, $set(lowest)), $set(highest))))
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
            fn interleave(self, other: Self) -> [Self; 2] {
                run!([$shorts($low(self.0, other.0)), $shorts($high(self.0, other.0))])
            }

            #[inline(always)]
            fn multiply_pairs(self, other: Self) -> $ints {
                run!($ints($multiply(self.0, other.0)))
            }

            #[inline(always)]
            fn multiply_high(self, other: Self) -> Self {
                run!($shorts($multiply_high(self.0, other.0)))
            }
        }
    )*};
}
shorts! {
    Shorts8, Ints4 {
        store: store_shorts8, store_rows8,
        limits: _mm_max_epi16, _mm_min_epi16, _mm_set1_epi16,
        unsigned: _mm_min_epu16, _mm_subs_epu16,
        others: _mm_sra_epi16, _mm_srl_epi16, _mm_abs_epi16, negate_with8,
        masks: is_short_above8, _mm_and_si128, replace_shorts8, is_zero8,
        interleave: _mm_unpacklo_epi16, _mm_unpackhi_epi16,
        multiply: _mm_madd_epi16, _mm_mulhrs_epi16, _mm_mullo_epi16,
    }
    Shorts16, Ints8 {
        store: store_shorts16, store_rows16,
        limits: _mm256_max_epi16, _mm256_min_epi16, _mm256_set1_epi16,
        unsigned: _mm256_min_epu16, _mm256_subs_epu16,
        others: _mm256_sra_epi16, _mm256_srl_epi16, _mm256_abs_epi16, negate_with16,
        masks: is_short_above16, _mm256_and_si256, replace_shorts16, is_zero16,
        interleave: _mm256_unpacklo_epi16, _mm256_unpackhi_epi16,
        multiply: _mm256_madd_epi16, _mm256_mulhrs_epi16, _mm256_mullo_epi16,
    }
    Shorts32, Ints16 {
        store: store_shorts32, store_rows32,
        limits: _mm512_max_epi16, _mm512_min_epi16, _mm512_set1_epi16,
        unsigned: _mm512_min_epu16, _mm512_subs_epu16,
        others: _mm512_sra_epi16, _mm512_srl_epi16, _mm512_abs_epi16, negate_with32,
        masks: is_short_above32, _mm512_and_si512, replace_shorts32, is_zero32,
        interleave: _mm512_unpacklo_epi16, _mm512_unpackhi_epi16,
        multiply: _mm512_madd_epi16, _mm512_mulhrs_epi16, _mm512_mullo_epi16,
    }
}

macro_rules! instructions {
    ($($simd:ident($lanes:literal): $floats:ident, $ints:ident, $shorts:ident, $mask:ident {
        eight: $eight:ty = $make_eight:expr,
        four_floats: $load_four_floats:ident, $repeat_floats:ident,
        set: $set_float:ident, $set_int:ident,
        load: $load_floats:ident, $load_ints:ident,
        half: $load_half:ident, $from_signed:ident, $from_unsigned:ident, $to_floats:ident,
        shorts: $load_shorts:ident, $load_rows:ident,
    })*) => {$(
        impl Simd for $simd {
            const LANES: usize = $lanes;
            type Floats = $floats;
            type Ints = $ints;
            type Shorts = $shorts;
            type Mask = $mask;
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
            fn load_four_floats(self, values: &[f32]) -> $floats {
                $load_four_floats(first(values))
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
            fn ints_from_samples(self, values: &[u16]) -> $ints {
                let values: &[u16; $lanes] = first(values);
                run!($ints($from_unsigned($load_half(values.as_ptr().cast()))))
            }

            #[inline(always)]
            fn short_pairs(self, first: i16, second: i16) -> $shorts {
                run!($shorts($set_int(i32::from(first as u16) | i32::from(second) << 16)))
            }

            #[inline(always)]
            fn load_shorts<T: Short, const N: usize>(self, values: &[T]) -> $shorts {
                let values: &[T; N] = first(values);
                $load_shorts(values)
            }

            #[inline(always)]
            fn load_rows<T: Short, const W: usize>(self, rows: Rows<T, W>, y: usize) -> $shorts {
                $load_rows(rows, y)
            }

            #[inline(always)]
            fn find_closest(
                self,
                block: Rows<u8, 8>,
                others: Rows<u8, 16>,
                prices: &[u16; 8],
            ) -> (u16, usize) {
                find_closest(block, others, prices)
            }
        }
    )*};
}
instructions! {
    Xmm(4): Floats4, Ints4, Shorts8, Mask4 {
        eight: Twice<Xmm> = Twice(Xmm(()), Xmm(())),
        four_floats: load_four_floats4, repeat_floats4,
        set: _mm_set1_ps, _mm_set1_epi32,
        load: _mm_loadu_ps, _mm_loadu_si128,
        half: _mm_loadl_epi64, _mm_cvtepi16_epi32, _mm_cvtepu16_epi32, _mm_cvtepi32_ps,
        shorts: load_shorts8, load_rows8,
    }
    Ymm(8): Floats8, Ints8, Shorts16, Mask8 {
        eight: Ymm = Ymm(()),
        four_floats: load_four_floats8, repeat_floats8,
        set: _mm256_set1_ps, _mm256_set1_epi32,
        load: _mm256_loadu_ps, _mm256_loadu_si256,
        half: _mm_loadu_si128, _mm256_cvtepi16_epi32, _mm256_cvtepu16_epi32, _mm256_cvtepi32_ps,
        shorts: load_shorts16, load_rows16,
    }
    Zmm(16): Floats16, Ints16, Shorts32, Mask16 {
        eight: Ymm = Ymm(()),
        four_floats: load_four_floats16, repeat_floats16,
        set: _mm512_set1_ps, _mm512_set1_epi32,
        load: _mm512_loadu_ps, _mm512_loadu_si512,
        half: _mm256_loadu_si256, _mm512_cvtepi16_epi32, _mm512_cvtepu16_epi32, _mm512_cvtepi32_ps,
        shorts: load_shorts32, load_rows32,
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
fn store_samples4(values: Ints4, output: &mut [u16; 4]) {
    run!(_mm_storel_epi64(output.as_mut_ptr().cast(), _mm_packus_epi32(values.0, values.0)))
}

#[inline(always)]
fn store_samples8(values: Ints8, output: &mut [u16; 8]) {
    run! {
        let packed = _mm256_packus_epi32(values.0, values.0);
        let packed = _mm256_castsi256_si128(_mm256_permute4x64_epi64::<0b1000>(packed));
        _mm_storeu_si128(output.as_mut_ptr().cast(), packed)
    }
}

#[inline(always)]
fn store_samples16(values: Ints16, output: &mut [u16; 16]) {
    run!(_mm256_storeu_si256(output.as_mut_ptr().cast(), _mm512_cvtepi32_epi16(values.0)))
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
    run!(Shorts16(_mm256_loadu_si256(values.as_ptr().cast())))
}

#[inline(always)]
fn load_shorts32<T: Short, const N: usize>(values: &[T; N]) -> Shorts32 {
    assert!(N == 32);
    run!(Shorts32(_mm512_loadu_si512(values.as_ptr().cast())))
}

#[inline(always)]
fn load_rows8<T: Short, const W: usize>(rows: Rows<T, W>, y: usize) -> Shorts8 {
    if W == 8 {
        return load_shorts8(rows.row(y));
    }
    let (first, second) = (load_shorts8(rows.row(y)), load_shorts8(rows.row(y + 1)));
    run!(Shorts8(_mm_unpacklo_epi64(first.0, second.0)))
}

#[inline(always)]
fn load_rows16<T: Short, const W: usize>(rows: Rows<T, W>, y: usize) -> Shorts16 {
    let (first, second) = (load_rows8(rows, y), load_rows8(rows, y + 8 / W));
    run!(Shorts16(_mm256_inserti128_si256::<1>(_mm256_castsi128_si256(first.0), second.0)))
}

#[inline(always)]
fn load_rows32<T: Short, const W: usize>(rows: Rows<T, W>, y: usize) -> Shorts32 {
    let (first, second) = (load_rows16(rows, y), load_rows16(rows, y + 16 / W));
    run!(Shorts32(_mm512_inserti64x4::<1>(_mm512_castsi256_si512(first.0), second.0)))
}

#[inline(always)]
fn store_rows8<T: Short, const W: usize>(values: Shorts8, rows: &mut RowsMut<T, W>, y: usize) {
    store_shorts8(values, rows.row(y));
    if W == 4 {
        let second = run!(Shorts8(_mm_unpackhi_epi64(values.0, values.0)));
        store_shorts8(second, rows.row(y + 1));
    }
}

#[inline(always)]
fn store_rows16<T: Short, const W: usize>(values: Shorts16, rows: &mut RowsMut<T, W>, y: usize) {
    store_rows8(run!(Shorts8(_mm256_castsi256_si128(values.0))), rows, y);
    store_rows8(run!(Shorts8(_mm256_extracti128_si256::<1>(values.0))), rows, y + 8 / W);
}

#[inline(always)]
fn store_rows32<T: Short, const W: usize>(values: Shorts32, rows: &mut RowsMut<T, W>, y: usize) {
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
    run!(_mm256_storeu_si256(output.as_mut_ptr().cast(), values.0))
}

#[inline(always)]
fn store_shorts32<T: Short, const N: usize>(values: Shorts32, output: &mut [T; N]) {
    assert!(N == 32);
    run!(_mm512_storeu_si512(output.as_mut_ptr().cast(), values.0))
}

#[inline(always)]
fn load_four_floats4(values: &[f32; 4]) -> Floats4 {
    run!(Floats4(_mm_loadu_ps(values.as_ptr())))
}

#[inline(always)]
fn load_four_floats8(values: &[f32; 4]) -> Floats8 {
    run!(Floats8(_mm256_zextps128_ps256(_mm_loadu_ps(values.as_ptr()))))
}

#[inline(always)]
fn load_four_floats16(values: &[f32; 4]) -> Floats16 {
    run!(Floats16(_mm512_zextps128_ps512(_mm_loadu_ps(values.as_ptr()))))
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
fn take_turns4<const GROUP: usize>(a: Floats4, b: Floats4) -> Floats4 {
    run!(Floats4(match GROUP {
        1 => _mm_blend_ps::<0xA>(a.0, b.0),
        2 => _mm_blend_ps::<0xC>(a.0, b.0),
        _ => panic!("there are no such groups"),
    }))
}

#[inline(always)]
fn take_turns8<const GROUP: usize>(a: Floats8, b: Floats8) -> Floats8 {
    run!(Floats8(match GROUP {
        1 => _mm256_blend_ps::<0xAA>(a.0, b.0),
        2 => _mm256_blend_ps::<0xCC>(a.0, b.0),
        4 => _mm256_blend_ps::<0xF0>(a.0, b.0),
        _ => panic!("there are no such groups"),
    }))
}

#[inline(always)]
fn take_turns16<const GROUP: usize>(a: Floats16, b: Floats16) -> Floats16 {
    let mask = match GROUP {
        1 => 0xAAAA,
        2 => 0xCCCC,
        4 => 0xF0F0,
        8 => 0xFF00,
        _ => panic!("there are no such groups"),
    };
    run!(Floats16(_mm512_mask_blend_ps(mask, a.0, b.0)))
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

#[inline(always)]
fn look_up4(indices: Ints4, table: &[i32; 8]) -> Ints4 {
    run! {
        let first = _mm_loadu_si128(table.as_ptr().cast());
        let last = _mm_loadu_si128(table[4..].as_ptr().cast());
        // The places of the bytes in both halves of the table
        let lowest = _mm_setr_epi32(0, 0x0404_0404, 0x0808_0808, 0x0C0C_0C0C);
        let bytes = _mm_shuffle_epi8(indices.0, lowest);
        let bytes = _mm_add_epi8(_mm_slli_epi16::<2>(bytes), _mm_set1_epi32(0x0302_0100));
        let is_last = _mm_cmpgt_epi32(indices.0, _mm_set1_epi32(3));
        let (first, last) = (_mm_shuffle_epi8(first, bytes), _mm_shuffle_epi8(last, bytes));
        Ints4(_mm_blendv_epi8(first, last, is_last))
    }
}

#[inline(always)]
fn look_up8(indices: Ints8, table: &[i32; 8]) -> Ints8 {
    run!(Ints8(_mm256_permutevar8x32_epi32(_mm256_loadu_si256(table.as_ptr().cast()), indices.0)))
}

#[inline(always)]
fn look_up16(indices: Ints16, table: &[i32; 8]) -> Ints16 {
    run! {
        // The second half is not used.
        let table = _mm512_castsi256_si512(_mm256_loadu_si256(table.as_ptr().cast()));
        Ints16(_mm512_permutexvar_epi32(indices.0, table))
    }
}

#[inline(always)]
fn move_on4<const N: usize>(values: Ints4, next: Ints4) -> Ints4 {
    run!(Ints4(match N {
        1 => _mm_alignr_epi8::<4>(next.0, values.0),
        2 => _mm_alignr_epi8::<8>(next.0, values.0),
        _ => panic!("this is not possible"),
    }))
}

#[inline(always)]
fn move_on8<const N: usize>(values: Ints8, next: Ints8) -> Ints8 {
    run! {
        // The last half of the values, and the first half of the next ones
        let middle = _mm256_permute2x128_si256::<0x21>(values.0, next.0);
        Ints8(match N {
            1 => _mm256_alignr_epi8::<4>(middle, values.0),
            2 => _mm256_alignr_epi8::<8>(middle, values.0),
            _ => panic!("this is not possible"),
        })
    }
}

#[inline(always)]
fn move_on16<const N: usize>(values: Ints16, next: Ints16) -> Ints16 {
    run!(Ints16(match N {
        1 => _mm512_alignr_epi32::<1>(next.0, values.0),
        2 => _mm512_alignr_epi32::<2>(next.0, values.0),
        _ => panic!("this is not possible"),
    }))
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

/// See [`Simd::find_closest`].
#[inline(always)]
fn find_closest(block: Rows<u8, 8>, others: Rows<u8, 16>, prices: &[u16; 8]) -> (u16, usize) {
    run! {
        let mut sums = _mm_loadu_si128(prices.as_ptr().cast());
        for y in 0..8 {
            let row = _mm_loadl_epi64(block.row(y).as_ptr().cast());
            let others = _mm_loadu_si128(others.row(y).as_ptr().cast());
            // The left half of the row, and then the right one
            sums = _mm_adds_epu16(sums, _mm_mpsadbw_epu8::<0b000>(others, row));
            sums = _mm_adds_epu16(sums, _mm_mpsadbw_epu8::<0b101>(others, row));
        }
        let best = _mm_cvtsi128_si32(_mm_minpos_epu16(sums)) as u32;
        (best as u16, (best >> 16) as usize)
    }
}

/// Adds up the absolute differences between two blocks whose rows have `W` bytes: 4, 8, or a
/// multiple of 16. The height is even. All processors have the instructions for this.
#[inline]
pub(crate) fn add_up_differences<const W: usize>(
    (a, a_stride): (&[u8], usize),
    (b, b_stride): (&[u8], usize),
    height: usize,
) -> u32 {
    let needed = |stride: usize| (height - 1).saturating_mul(stride).saturating_add(W);
    assert!(height % 2 == 0 && a.len() >= needed(a_stride) && b.len() >= needed(b_stride));
    let (a, b) = (a.as_ptr(), b.as_ptr());
    // SAFETY: All rows are inside of the slices, as the check above makes sure.
    unsafe {
        let mut sum = _mm_setzero_si128();
        for y in (0..height).step_by(if W < 16 { 2 } else { 1 }) {
            let (a, b) = (a.add(y * a_stride), b.add(y * b_stride));
            if W < 16 {
                // Two rows
                let (next_a, next_b) = (a.add(a_stride), b.add(b_stride));
                let load = if W == 4 { load_pair::<4> } else { load_pair::<8> };
                sum = _mm_add_epi64(sum, _mm_sad_epu8(load(a, next_a), load(b, next_b)));
            } else {
                for x in (0..W).step_by(16) {
                    let (a, b) = (a.add(x).cast(), b.add(x).cast());
                    let part = _mm_sad_epu8(_mm_loadu_si128(a), _mm_loadu_si128(b));
                    sum = _mm_add_epi64(sum, part);
                }
            }
        }
        _mm_cvtsi128_si32(_mm_add_epi64(sum, _mm_unpackhi_epi64(sum, sum))) as u32
    }
}

/// Loads `W` bytes from two places, which is 4 or 8.
///
/// # Safety
///
/// Both places need that many bytes.
#[inline(always)]
unsafe fn load_pair<const W: usize>(a: *const u8, b: *const u8) -> __m128i {
    // SAFETY: see above
    unsafe {
        if W == 4 {
            _mm_unpacklo_epi32(_mm_loadu_si32(a.cast()), _mm_loadu_si32(b.cast()))
        } else {
            _mm_unpacklo_epi64(_mm_loadl_epi64(a.cast()), _mm_loadl_epi64(b.cast()))
        }
    }
}
