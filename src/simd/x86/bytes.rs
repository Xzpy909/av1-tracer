//! Vectors of bytes for x86 processors.

use super::*;
use crate::simd::Bytes;

types! {
    Bytes16(__m128i); Bytes32(__m256i); Bytes64(__m512i);
}

operators! {
    Add::add for Bytes16 = _mm_add_epi8;
    Add::add for Bytes32 = _mm256_add_epi8;
    Add::add for Bytes64 = _mm512_add_epi8;
}

macro_rules! bytes {
    ($($bytes:ident, $shorts:ident {
        rows: $store_rows:ident,
        limits: $max:ident, $min:ident, $reduce:ident, $add_signed:ident, $set:ident, $set_pair:ident,
        bits: $or:ident, $and:ident, $xor:ident, $shift:ident,
        zero: $negate_where_zero:ident,
        pairs: $low:ident, $high:ident, $multiply:ident, $pack:ident,
    })*) => {$(
        impl Bytes for $bytes {
            type Shorts = $shorts;

            #[inline(always)]
            fn pack([first, second]: [$shorts; 2]) -> Self {
                run!($bytes($pack(first.0, second.0)))
            }

            #[inline(always)]
            fn store_rows<T: Short, const W: usize>(self, rows: &mut RowsMut<T, W>, y: usize) {
                $store_rows(self, rows, y);
            }

            #[inline(always)]
            fn min(self, other: Self) -> Self {
                run!($bytes($min(self.0, other.0)))
            }

            #[inline(always)]
            fn max(self, other: Self) -> Self {
                run!($bytes($max(self.0, other.0)))
            }

            #[inline(always)]
            fn reduce(self, other: Self) -> Self {
                run!($bytes($reduce(self.0, other.0)))
            }

            #[inline(always)]
            fn or(self, other: Self) -> Self {
                run!($bytes($or(self.0, other.0)))
            }

            #[inline(always)]
            fn shift_right(self, bits: u32) -> Self {
                run! {
                    // The bits that come from the next byte are removed.
                    let shifted = $shift(self.0, _mm_cvtsi32_si128(bits as i32));
                    $bytes($and(shifted, $set((0xff >> bits) as i8)))
                }
            }

            #[inline(always)]
            fn negate_where_zero(self, other: Self) -> Self {
                $negate_where_zero(self, other)
            }

            #[inline(always)]
            fn add_signed(self, other: Self) -> Self {
                run! {
                    let middle = $set(-128);
                    $bytes($xor($add_signed($xor(self.0, middle), other.0), middle))
                }
            }

            #[inline(always)]
            fn mix(self, other: Self, factors: [u8; 2]) -> [$shorts; 2] {
                run! {
                    let factors = $set_pair(i16::from_le_bytes(factors));
                    [
                        $shorts($multiply(factors, $low(self.0, other.0))),
                        $shorts($multiply(factors, $high(self.0, other.0))),
                    ]
                }
            }
        }
    )*};
}
bytes! {
    Bytes16, Shorts8 {
        rows: store_rows16,
        limits: _mm_max_epu8, _mm_min_epu8, _mm_subs_epu8, _mm_adds_epi8, _mm_set1_epi8, _mm_set1_epi16,
        bits: _mm_or_si128, _mm_and_si128, _mm_xor_si128, _mm_srl_epi16,
        zero: negate_where_zero16,
        pairs: _mm_unpacklo_epi8, _mm_unpackhi_epi8, _mm_maddubs_epi16, _mm_packs_epi16,
    }
    Bytes32, Shorts16 {
        rows: store_rows32,
        limits: _mm256_max_epu8, _mm256_min_epu8, _mm256_subs_epu8, _mm256_adds_epi8, _mm256_set1_epi8,
            _mm256_set1_epi16,
        bits: _mm256_or_si256, _mm256_and_si256, _mm256_xor_si256, _mm256_srl_epi16,
        zero: negate_where_zero32,
        pairs: _mm256_unpacklo_epi8, _mm256_unpackhi_epi8, _mm256_maddubs_epi16, _mm256_packs_epi16,
    }
    Bytes64, Shorts32 {
        rows: store_rows64,
        limits: _mm512_max_epu8, _mm512_min_epu8, _mm512_subs_epu8, _mm512_adds_epi8, _mm512_set1_epi8,
            _mm512_set1_epi16,
        bits: _mm512_or_si512, _mm512_and_si512, _mm512_xor_si512, _mm512_srl_epi16,
        zero: negate_where_zero64,
        pairs: _mm512_unpacklo_epi8, _mm512_unpackhi_epi8, _mm512_maddubs_epi16, _mm512_packs_epi16,
    }
}

#[inline(always)]
pub(super) fn repeat16(value: u8) -> Bytes16 {
    run!(Bytes16(_mm_set1_epi8(value as i8)))
}

#[inline(always)]
pub(super) fn repeat32(value: u8) -> Bytes32 {
    run!(Bytes32(_mm256_set1_epi8(value as i8)))
}

#[inline(always)]
pub(super) fn repeat64(value: u8) -> Bytes64 {
    run!(Bytes64(_mm512_set1_epi8(value as i8)))
}

#[inline(always)]
pub(super) fn load16<T: Short, const W: usize>(rows: Rows<T, W>, y: usize) -> Bytes16 {
    Bytes16(load_16_bytes(rows, y))
}

#[inline(always)]
pub(super) fn load32<T: Short, const W: usize>(rows: Rows<T, W>, y: usize) -> Bytes32 {
    let (first, second) = (load_16_bytes(rows, y), load_16_bytes(rows, y + 16 / W));
    run!(Bytes32(_mm256_set_m128i(second, first)))
}

#[inline(always)]
pub(super) fn load64<T: Short, const W: usize>(rows: Rows<T, W>, y: usize) -> Bytes64 {
    let (first, second) = (load32(rows, y), load32(rows, y + 32 / W));
    run!(Bytes64(_mm512_inserti64x4::<1>(_mm512_castsi256_si512(first.0), second.0)))
}

#[inline(always)]
fn store_rows16<T: Short, const W: usize>(values: Bytes16, rows: &mut RowsMut<T, W>, y: usize) {
    assert!(T::IS_BYTE && (W == 4 || W == 8));
    let mut values = values.0;
    for y in y..y + 16 / W {
        let start = rows.row(y).as_mut_ptr();
        run! {
            if W == 8 {
                _mm_storel_epi64(start.cast(), values);
                values = _mm_srli_si128::<8>(values);
            } else {
                _mm_storeu_si32(start.cast(), values);
                values = _mm_srli_si128::<4>(values);
            }
        }
    }
}

#[inline(always)]
fn store_rows32<T: Short, const W: usize>(values: Bytes32, rows: &mut RowsMut<T, W>, y: usize) {
    let (first, second) =
        run!((_mm256_castsi256_si128(values.0), _mm256_extracti128_si256::<1>(values.0)));
    store_rows16(Bytes16(first), rows, y);
    store_rows16(Bytes16(second), rows, y + 16 / W);
}

#[inline(always)]
fn store_rows64<T: Short, const W: usize>(values: Bytes64, rows: &mut RowsMut<T, W>, y: usize) {
    let (first, second) =
        run!((_mm512_castsi512_si256(values.0), _mm512_extracti64x4_epi64::<1>(values.0)));
    store_rows32(Bytes32(first), rows, y);
    store_rows32(Bytes32(second), rows, y + 32 / W);
}

#[inline(always)]
fn negate_where_zero16(values: Bytes16, others: Bytes16) -> Bytes16 {
    run! {
        let mask = _mm_cmpeq_epi8(others.0, _mm_setzero_si128());
        Bytes16(_mm_sub_epi8(_mm_xor_si128(values.0, mask), mask))
    }
}

#[inline(always)]
fn negate_where_zero32(values: Bytes32, others: Bytes32) -> Bytes32 {
    run! {
        let mask = _mm256_cmpeq_epi8(others.0, _mm256_setzero_si256());
        Bytes32(_mm256_sub_epi8(_mm256_xor_si256(values.0, mask), mask))
    }
}

#[inline(always)]
fn negate_where_zero64(values: Bytes64, others: Bytes64) -> Bytes64 {
    run! {
        let mask = _mm512_testn_epi8_mask(others.0, others.0);
        Bytes64(_mm512_mask_sub_epi8(values.0, mask, _mm512_setzero_si512(), values.0))
    }
}
