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
    Sub::sub for Bytes16 = _mm_sub_epi8;
    Sub::sub for Bytes32 = _mm256_sub_epi8;
    Sub::sub for Bytes64 = _mm512_sub_epi8;
}

macro_rules! bytes {
    ($($bytes:ident, $shorts:ident {
        memory: $load:ident, $store_rows:ident, $store_start:ident,
        limits: $add:ident, $subtract:ident, $min:ident, $max:ident,
        unsigned: $min_unsigned:ident, $max_unsigned:ident, $add_unsigned:ident, $reduce:ident,
        $average:ident, $shift:ident,
        signs: $abs:ident, $negate_with:ident, $is_equal:ident,
        bits: $and:ident, $replace:ident, $set:ident, $set_pair:ident,
        pairs: $low:ident, $high:ident, $multiply:ident, $pack:ident,
        order: $first_half:ident, $second_half:ident, $narrow:ident, $look_up:ident,
        $(special: $look_up_near:ident,)?
    })*) => {$(
        impl $bytes {
            /// Loads as many bytes as there is room for.
            #[inline(always)]
            pub(super) fn load<T: Short>(values: &[T]) -> Self {
                assert!(T::IS_BYTE);
                let values: &[T; size_of::<Self>()] = first(values);
                run!($bytes($load(values.as_ptr().cast())))
            }
        }

        impl Bytes for $bytes {
            type Shorts = $shorts;

            #[inline(always)]
            fn pack([first, second]: [$shorts; 2]) -> Self {
                run!($bytes($pack(first.0, second.0)))
            }

            #[inline(always)]
            fn to_shorts(self) -> $shorts {
                $shorts(self.0)
            }

            #[inline(always)]
            fn from_shorts(values: $shorts) -> Self {
                $bytes(values.0)
            }

            #[inline(always)]
            fn store_start<T: Short>(self, output: &mut [T]) {
                assert!(T::IS_BYTE && output.len() <= size_of::<Self>());
                run!($store_start(self.0, output.as_mut_ptr().cast(), output.len()));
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
            fn add_and_limit(self, other: Self) -> Self {
                run!($bytes($add(self.0, other.0)))
            }

            #[inline(always)]
            fn add_and_limit_unsigned(self, other: Self) -> Self {
                run!($bytes($add_unsigned(self.0, other.0)))
            }

            #[inline(always)]
            fn subtract_and_limit(self, other: Self) -> Self {
                run!($bytes($subtract(self.0, other.0)))
            }

            #[inline(always)]
            fn abs(self) -> Self {
                run!($bytes($abs(self.0)))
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
            fn min_unsigned(self, other: Self) -> Self {
                run!($bytes($min_unsigned(self.0, other.0)))
            }

            #[inline(always)]
            fn max_unsigned(self, other: Self) -> Self {
                run!($bytes($max_unsigned(self.0, other.0)))
            }

            #[inline(always)]
            fn reduce(self, other: Self) -> Self {
                run!($bytes($reduce(self.0, other.0)))
            }

            #[inline(always)]
            fn shift_right(self, bits: u32) -> Self {
                // There is no instruction for this, so the numbers are made larger than zero.
                run! {
                    let shifted = (self + $bytes($set(-128))).shift_right_unsigned(bits);
                    shifted - $bytes($set((0x80 >> bits) as i8))
                }
            }

            #[inline(always)]
            fn shift_right_unsigned(self, bits: u32) -> Self {
                run! {
                    // The bits that come from the next byte are removed.
                    let shifted = $shift(self.0, _mm_cvtsi32_si128(bits as i32));
                    $bytes($and(shifted, $set((0xff >> bits) as i8)))
                }
            }

            #[inline(always)]
            fn average(self, other: Self) -> Self {
                run!($bytes($average(self.0, other.0)))
            }

            #[inline(always)]
            fn negate_with(self, other: Self) -> Self {
                $negate_with(self, other)
            }

            #[inline(always)]
            fn is_equal(self, other: Self) -> Self {
                $is_equal(self, other)
            }

            #[inline(always)]
            fn and(self, mask: Self) -> Self {
                run!($bytes($and(self.0, mask.0)))
            }

            #[inline(always)]
            fn replace(self, mask: Self, other: Self) -> Self {
                let [values, mask, other] = [self, mask, other].map(Self::to_shorts);
                $bytes($replace(values, mask, other).0)
            }

            #[inline(always)]
            fn interleave(self, other: Self) -> [Self; 2] {
                run!([$bytes($low(self.0, other.0)), $bytes($high(self.0, other.0))])
            }

            #[inline(always)]
            fn transpose(mut rows: [Self; 8]) -> [Self; 8] {
                // The place of a byte in a part with 128 bits is made of a bit for the half and 3 bits
                // for the column, and the vector is chosen by 3 bits of the row. Each step moves all of
                // these bits up by one, and the highest one to the end.
                for _ in 0..3 {
                    let mut next = rows;
                    for i in 0..4 {
                        [next[2 * i], next[2 * i + 1]] = rows[i].interleave(rows[i + 4]);
                    }
                    rows = next;
                }
                // Now the half and the first two bits of the column choose the vector.
                let mut columns = rows;
                for i in 0..4 {
                    let (first, second) = (rows[i].0, rows[i + 4].0);
                    columns[2 * i] = run!($bytes($first_half(first, second)));
                    columns[2 * i + 1] = run!($bytes($second_half(first, second)));
                }
                columns
            }

            #[inline(always)]
            fn widen(self) -> [$shorts; 2] {
                self.interleave(run!($bytes($set(0)))).map(Self::to_shorts)
            }

            #[inline(always)]
            fn narrow([first, second]: [$shorts; 2]) -> Self {
                run!($bytes($narrow(first.0, second.0)))
            }

            #[inline(always)]
            fn narrow_and_clamp(values: [$shorts; 2]) -> Self {
                // This is what the instruction does anyway.
                Self::narrow(values)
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

            #[inline(always)]
            fn look_up(self, places: Self) -> Self {
                run!($bytes($look_up(self.0, places.0)))
            }

            $(
                #[inline(always)]
                fn look_up_near(self, table: &[u8; 64]) -> Self {
                    strips::$look_up_near(self, table)
                }
            )?

            #[inline(always)]
            fn multiply_pairs(self, factors: Self) -> $shorts {
                run!($shorts($multiply(self.0, factors.0)))
            }
        }
    )*};
}
bytes! {
    Bytes16, Shorts8 {
        memory: _mm_loadu_si128, store_rows16, store_start16,
        limits: _mm_adds_epi8, _mm_subs_epi8, _mm_min_epi8, _mm_max_epi8,
        unsigned: _mm_min_epu8, _mm_max_epu8, _mm_adds_epu8, _mm_subs_epu8,
        _mm_avg_epu8, _mm_srl_epi16,
        signs: _mm_abs_epi8, negate_with16, is_equal16,
        bits: _mm_and_si128, replace_shorts8, _mm_set1_epi8, _mm_set1_epi16,
        pairs: _mm_unpacklo_epi8, _mm_unpackhi_epi8, _mm_maddubs_epi16, _mm_packs_epi16,
        order: _mm_unpacklo_epi64, _mm_unpackhi_epi64, _mm_packus_epi16,
        _mm_shuffle_epi8,
    }
    Bytes32, Shorts16 {
        memory: _mm256_loadu_si256, store_rows32, store_start32,
        limits: _mm256_adds_epi8, _mm256_subs_epi8, _mm256_min_epi8, _mm256_max_epi8,
        unsigned: _mm256_min_epu8, _mm256_max_epu8, _mm256_adds_epu8, _mm256_subs_epu8,
        _mm256_avg_epu8, _mm256_srl_epi16,
        signs: _mm256_abs_epi8, negate_with32, is_equal32,
        bits: _mm256_and_si256, replace_shorts16, _mm256_set1_epi8, _mm256_set1_epi16,
        pairs: _mm256_unpacklo_epi8, _mm256_unpackhi_epi8, _mm256_maddubs_epi16, _mm256_packs_epi16,
        order: _mm256_unpacklo_epi64, _mm256_unpackhi_epi64, _mm256_packus_epi16,
        _mm256_shuffle_epi8,
    }
    Bytes64, Shorts32 {
        memory: _mm512_loadu_si512, store_rows64, store_start64,
        limits: _mm512_adds_epi8, _mm512_subs_epi8, _mm512_min_epi8, _mm512_max_epi8,
        unsigned: _mm512_min_epu8, _mm512_max_epu8, _mm512_adds_epu8, _mm512_subs_epu8,
        _mm512_avg_epu8, _mm512_srl_epi16,
        signs: _mm512_abs_epi8, negate_with64, is_equal64,
        bits: _mm512_and_si512, replace_shorts32, _mm512_set1_epi8, _mm512_set1_epi16,
        pairs: _mm512_unpacklo_epi8, _mm512_unpackhi_epi8, _mm512_maddubs_epi16, _mm512_packs_epi16,
        order: _mm512_unpacklo_epi64, _mm512_unpackhi_epi64, _mm512_packus_epi16,
        _mm512_shuffle_epi8,
        special: look_up_near64,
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
pub(super) fn join_numbers16([first, last]: [u64; 2]) -> Bytes16 {
    run!(Bytes16(_mm_set_epi64x(last as i64, first as i64)))
}

#[inline(always)]
pub(super) fn join_numbers32(numbers: [u64; 2]) -> Bytes32 {
    run!(Bytes32(_mm256_broadcastsi128_si256(join_numbers16(numbers).0)))
}

#[inline(always)]
pub(super) fn join_numbers64(numbers: [u64; 2]) -> Bytes64 {
    run!(Bytes64(_mm512_broadcast_i32x4(join_numbers16(numbers).0)))
}

/// The places for repeating each of 8 bytes 4 times.
const REPEATED: Aligned<[u8; 64]> = {
    let mut places = [0; 64];
    let mut i = 0;
    while i < 64 {
        places[i] = (i / 4 % 8) as u8;
        i += 1;
    }
    Aligned(places)
};

#[inline(always)]
pub(super) fn repeat_in_bytes16(bytes: u64) -> Bytes16 {
    run! {
        let places = _mm_load_si128(const { &REPEATED }.0.as_ptr().cast());
        Bytes16(_mm_shuffle_epi8(_mm_cvtsi64_si128(bytes as i64), places))
    }
}

#[inline(always)]
pub(super) fn repeat_in_bytes32(bytes: u64) -> Bytes32 {
    run! {
        let places = _mm256_load_si256(const { &REPEATED }.0.as_ptr().cast());
        Bytes32(_mm256_shuffle_epi8(_mm256_set1_epi64x(bytes as i64), places))
    }
}

#[inline(always)]
pub(super) fn repeat_in_bytes64(bytes: u64) -> Bytes64 {
    run! {
        let places = _mm512_load_si512(const { &REPEATED }.0.as_ptr().cast());
        Bytes64(_mm512_shuffle_epi8(_mm512_set1_epi64(bytes as i64), places))
    }
}

#[inline(always)]
pub(super) fn load16<T: Short, const W: usize, const B: usize>(
    rows: Rows<T, W, B>,
    y: usize,
) -> Bytes16 {
    Bytes16(load_16_bytes(rows, y))
}

#[inline(always)]
pub(super) fn load32<T: Short, const W: usize, const B: usize>(
    rows: Rows<T, W, B>,
    y: usize,
) -> Bytes32 {
    let (first, second) = (load_16_bytes(rows, y), load_16_bytes(rows, y + 16 / W));
    run!(Bytes32(_mm256_set_m128i(second, first)))
}

#[inline(always)]
pub(super) fn load64<T: Short, const W: usize, const B: usize>(
    rows: Rows<T, W, B>,
    y: usize,
) -> Bytes64 {
    let (first, second) = (load32(rows, y), load32(rows, y + 32 / W));
    run!(Bytes64(_mm512_inserti64x4::<1>(_mm512_castsi256_si512(first.0), second.0)))
}

#[inline(always)]
fn store_rows16<T: Short, const W: usize, const B: usize>(
    values: Bytes16,
    rows: &mut RowsMut<T, W, B>,
    y: usize,
) {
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
fn store_rows32<T: Short, const W: usize, const B: usize>(
    values: Bytes32,
    rows: &mut RowsMut<T, W, B>,
    y: usize,
) {
    let (first, second) =
        run!((_mm256_castsi256_si128(values.0), _mm256_extracti128_si256::<1>(values.0)));
    store_rows16(Bytes16(first), rows, y);
    store_rows16(Bytes16(second), rows, y + 16 / W);
}

#[inline(always)]
fn store_rows64<T: Short, const W: usize, const B: usize>(
    values: Bytes64,
    rows: &mut RowsMut<T, W, B>,
    y: usize,
) {
    let (first, second) =
        run!((_mm512_castsi512_si256(values.0), _mm512_extracti64x4_epi64::<1>(values.0)));
    store_rows32(Bytes32(first), rows, y);
    store_rows32(Bytes32(second), rows, y + 32 / W);
}

/// Stores the first bytes of a vector. Their number is a multiple of 4.
///
/// # Safety
///
/// There has to be room for them.
#[inline(always)]
pub(super) unsafe fn store_start16(mut values: __m128i, mut output: *mut u8, count: usize) {
    if count == 16 {
        return _mm_storeu_si128(output.cast(), values);
    }
    if count & 8 != 0 {
        _mm_storel_epi64(output.cast(), values);
        values = _mm_unpackhi_epi64(values, values);
        output = output.add(8);
    }
    if count & 4 != 0 {
        _mm_storeu_si32(output.cast(), values);
    }
}

/// The same for a larger vector.
///
/// # Safety
///
/// There has to be room for the bytes.
#[inline(always)]
pub(super) unsafe fn store_start32(values: __m256i, output: *mut u8, count: usize) {
    if count == 32 {
        return _mm256_storeu_si256(output.cast(), values);
    }
    let first = _mm256_castsi256_si128(values);
    if count <= 16 {
        return store_start16(first, output, count);
    }
    _mm_storeu_si128(output.cast(), first);
    store_start16(_mm256_extracti128_si256::<1>(values), output.add(16), count - 16);
}

/// The same for the largest vector.
///
/// # Safety
///
/// There has to be room for the bytes.
#[inline(always)]
pub(super) unsafe fn store_start64(values: __m512i, output: *mut u8, count: usize) {
    if count == 64 {
        return _mm512_storeu_si512(output.cast(), values);
    }
    let first = _mm512_castsi512_si256(values);
    if count <= 32 {
        return store_start32(first, output, count);
    }
    _mm256_storeu_si256(output.cast(), first);
    store_start32(_mm512_extracti64x4_epi64::<1>(values), output.add(32), count - 32);
}

#[inline(always)]
fn negate_with16(values: Bytes16, others: Bytes16) -> Bytes16 {
    run!(Bytes16(_mm_sign_epi8(values.0, others.0)))
}

#[inline(always)]
fn negate_with32(values: Bytes32, others: Bytes32) -> Bytes32 {
    run!(Bytes32(_mm256_sign_epi8(values.0, others.0)))
}

#[inline(always)]
fn negate_with64(values: Bytes64, others: Bytes64) -> Bytes64 {
    run! {
        let mask = _mm512_movepi8_mask(others.0);
        Bytes64(_mm512_mask_sub_epi8(values.0, mask, _mm512_setzero_si512(), values.0))
    }
}

#[inline(always)]
fn is_equal16(a: Bytes16, b: Bytes16) -> Bytes16 {
    run!(Bytes16(_mm_cmpeq_epi8(a.0, b.0)))
}

#[inline(always)]
fn is_equal32(a: Bytes32, b: Bytes32) -> Bytes32 {
    run!(Bytes32(_mm256_cmpeq_epi8(a.0, b.0)))
}

#[inline(always)]
fn is_equal64(a: Bytes64, b: Bytes64) -> Bytes64 {
    run!(Bytes64(_mm512_movm_epi8(_mm512_cmpeq_epi8_mask(a.0, b.0))))
}
