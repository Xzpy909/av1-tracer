//! Vectors for x86 processors.
#![allow(unsafe_code)]

use super::{first, first_mut, Floats, Ints, Short, Shorts, Simd, Twice};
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
    ($($floats:ident, $ints:ident, $shorts:ident {
        negate: $xor:ident($set_float:ident),
        store: $store_floats:ident, $store_ints:ident,
        shift: $shift:ident, $shift_left:ident,
        limits: $max:ident, $min:ident, $add:ident, $subtract:ident, $set:ident,
        casts: $to_floats:ident, $to_ints:ident,
        shorts: $pack:ident, $alternate:ident,
        others: $transpose:ident, $store_samples:ident, $sum:ident,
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
    Floats4, Ints4, Shorts8 {
        negate: _mm_xor_ps(_mm_set1_ps),
        store: _mm_storeu_ps, _mm_storeu_si128,
        shift: _mm_sra_epi32, _mm_sll_epi32,
        limits: _mm_max_epi32, _mm_min_epi32, _mm_add_epi32, _mm_sub_epi32, _mm_set1_epi32,
        casts: _mm_castsi128_ps, _mm_castps_si128,
        shorts: _mm_packs_epi32, alternate8,
        others: transpose4, store_samples4, sum4,
    }
    Floats8, Ints8, Shorts16 {
        negate: _mm256_xor_ps(_mm256_set1_ps),
        store: _mm256_storeu_ps, _mm256_storeu_si256,
        shift: _mm256_sra_epi32, _mm256_sll_epi32,
        limits: _mm256_max_epi32, _mm256_min_epi32, _mm256_add_epi32, _mm256_sub_epi32, _mm256_set1_epi32,
        casts: _mm256_castsi256_ps, _mm256_castps_si256,
        shorts: _mm256_packs_epi32, alternate16,
        others: transpose8, store_samples8, sum8,
    }
    Floats16, Ints16, Shorts32 {
        negate: _mm512_xor_ps(_mm512_set1_ps),
        store: _mm512_storeu_ps, _mm512_storeu_si512,
        shift: _mm512_sra_epi32, _mm512_sll_epi32,
        limits: _mm512_max_epi32, _mm512_min_epi32, _mm512_add_epi32, _mm512_sub_epi32, _mm512_set1_epi32,
        casts: _mm512_castsi512_ps, _mm512_castps_si512,
        shorts: _mm512_packs_epi32, alternate32,
        others: transpose16, store_samples16, sum16,
    }
}

macro_rules! shorts {
    ($($shorts:ident, $ints:ident {
        store: $store:ident,
        limits: $max:ident, $min:ident, $set:ident,
        others: $shift:ident, $abs:ident,
        interleave: $low:ident, $high:ident,
        multiply: $multiply:ident,
    })*) => {$(
        impl Shorts for $shorts {
            type Ints = $ints;

            #[inline(always)]
            fn store<T: Short, const N: usize>(self, output: &mut [T]) {
                let output: &mut [T; N] = first_mut(output);
                $store(self, output);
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
            fn abs(self) -> Self {
                run!($shorts($abs(self.0)))
            }

            #[inline(always)]
            fn max(self, other: Self) -> Self {
                run!($shorts($max(self.0, other.0)))
            }

            #[inline(always)]
            fn interleave(self, other: Self) -> [Self; 2] {
                run!([$shorts($low(self.0, other.0)), $shorts($high(self.0, other.0))])
            }

            #[inline(always)]
            fn multiply_pairs(self, other: Self) -> $ints {
                run!($ints($multiply(self.0, other.0)))
            }
        }
    )*};
}
shorts! {
    Shorts8, Ints4 {
        store: store_shorts8,
        limits: _mm_max_epi16, _mm_min_epi16, _mm_set1_epi16,
        others: _mm_sra_epi16, _mm_abs_epi16,
        interleave: _mm_unpacklo_epi16, _mm_unpackhi_epi16,
        multiply: _mm_madd_epi16,
    }
    Shorts16, Ints8 {
        store: store_shorts16,
        limits: _mm256_max_epi16, _mm256_min_epi16, _mm256_set1_epi16,
        others: _mm256_sra_epi16, _mm256_abs_epi16,
        interleave: _mm256_unpacklo_epi16, _mm256_unpackhi_epi16,
        multiply: _mm256_madd_epi16,
    }
    Shorts32, Ints16 {
        store: store_shorts32,
        limits: _mm512_max_epi16, _mm512_min_epi16, _mm512_set1_epi16,
        others: _mm512_sra_epi16, _mm512_abs_epi16,
        interleave: _mm512_unpacklo_epi16, _mm512_unpackhi_epi16,
        multiply: _mm512_madd_epi16,
    }
}

macro_rules! instructions {
    ($($simd:ident($lanes:literal): $floats:ident, $ints:ident, $shorts:ident {
        eight: $eight:ty = $make_eight:expr,
        set: $set_float:ident, $set_int:ident,
        load: $load_floats:ident, $load_ints:ident,
        half: $load_half:ident, $from_signed:ident, $from_unsigned:ident, $to_floats:ident,
        shorts: $load_shorts:ident,
    })*) => {$(
        impl Simd for $simd {
            const LANES: usize = $lanes;
            type Floats = $floats;
            type Ints = $ints;
            type Shorts = $shorts;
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
        }
    )*};
}
instructions! {
    Xmm(4): Floats4, Ints4, Shorts8 {
        eight: Twice<Xmm> = Twice(Xmm(()), Xmm(())),
        set: _mm_set1_ps, _mm_set1_epi32,
        load: _mm_loadu_ps, _mm_loadu_si128,
        half: _mm_loadl_epi64, _mm_cvtepi16_epi32, _mm_cvtepu16_epi32, _mm_cvtepi32_ps,
        shorts: load_shorts8,
    }
    Ymm(8): Floats8, Ints8, Shorts16 {
        eight: Ymm = Ymm(()),
        set: _mm256_set1_ps, _mm256_set1_epi32,
        load: _mm256_loadu_ps, _mm256_loadu_si256,
        half: _mm_loadu_si128, _mm256_cvtepi16_epi32, _mm256_cvtepu16_epi32, _mm256_cvtepi32_ps,
        shorts: load_shorts16,
    }
    Zmm(16): Floats16, Ints16, Shorts32 {
        eight: Ymm = Ymm(()),
        set: _mm512_set1_ps, _mm512_set1_epi32,
        load: _mm512_loadu_ps, _mm512_loadu_si512,
        half: _mm256_loadu_si256, _mm512_cvtepi16_epi32, _mm512_cvtepu16_epi32, _mm512_cvtepi32_ps,
        shorts: load_shorts32,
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
