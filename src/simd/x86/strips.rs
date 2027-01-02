//! Strips of columns for processors with AVX-512.

use super::bytes::Bytes64;
use super::*;

/// See [`Simd::fill_strips`].
#[inline(always)]
pub(super) fn fill_strips64<T: Short>(rows: Rows<T, 64>, strips: &mut [ColumnStrip; 8]) {
    assert!(T::IS_BYTE);
    macro_rules! load {
        ($row:expr) => {
            _mm512_xor_si512(
                _mm512_loadu_si512(rows.row($row).as_ptr().cast()),
                _mm512_set1_epi8(-128),
            )
        };
    }
    /// Takes the parts with 128 bits of two vectors in turns: first every second one of `$a`, and
    /// then the same of `$b`. The second result has the others.
    macro_rules! divide {
        ($a:expr, $b:expr) => {
            (_mm512_shuffle_i64x2::<0x88>($a, $b), _mm512_shuffle_i64x2::<0xdd>($a, $b))
        };
    }
    // For strips 0, 2, 4 and 6, and then for the others
    for odd in 0..2 {
        run! {
            /// 8 bytes of each of two rows for 4 strips.
            macro_rules! pair {
                ($row:expr) => {{
                    let (a, b) = (load!($row), load!($row + 1));
                    if odd == 0 { _mm512_unpacklo_epi64(a, b) } else { _mm512_unpackhi_epi64(a, b) }
                }};
            }
            let (a, b) = divide!(pair!(0), pair!(2));
            let (c, d) = divide!(pair!(4), pair!(6));
            let ((first, third), (second, fourth)) = (divide!(a, c), divide!(b, d));
            // The last 4 rows for two strips each
            let (a, b) = divide!(pair!(8), pair!(10));
            let (a, b) = (_mm512_shuffle_i64x2::<0xd8>(a, a), _mm512_shuffle_i64x2::<0xd8>(b, b));
            let (start, end) = (const { &rows_from(8) }, const { &rows_from(12) });
            store_rows(&mut strips[odd], first, a, start);
            store_rows(&mut strips[2 + odd], second, b, start);
            store_rows(&mut strips[4 + odd], third, a, end);
            store_rows(&mut strips[6 + odd], fourth, b, end);
        }
    }
}

/// Where to find 8 rows from each of the rows 1 to 4 on. The first 8 rows are in one vector, and the
/// place of the next one is given.
const fn rows_from(next: usize) -> Aligned<[[i64; 8]; 4]> {
    let mut places = [[0; 8]; 4];
    let mut i = 0;
    while i < 32 {
        let row = 1 + i / 8 + i % 8;
        places[i / 8][i % 8] = if row < 8 { row } else { row - 8 + next } as i64;
        i += 1;
    }
    Aligned(places)
}

/// Stores the rows of a strip for each distance.
#[inline(always)]
fn store_rows(
    strip: &mut ColumnStrip,
    first: __m512i,
    last: __m512i,
    places: &Aligned<[[i64; 8]; 4]>,
) {
    let [start, others @ ..] = &mut strip.0;
    run! {
        _mm512_store_si512(start.as_mut_ptr().cast(), first);
        for (rows, places) in others.iter_mut().zip(&places.0) {
            let places = _mm512_load_si512(places.as_ptr().cast());
            let values = _mm512_permutex2var_epi64(first, places, last);
            _mm512_store_si512(rows.as_mut_ptr().cast(), values);
        }
    }
}

/// See [`Simd::load_from_strips`].
#[inline(always)]
pub(super) fn load_from_strips64(strips: [&ColumnStrip; 2], step: &Step) -> Bytes64 {
    run! {
        // `Step` has only distances that are there.
        let [first, second] = strips.map(|strip| {
            _mm512_load_si512(strip.0.as_ptr().add(step.rows).cast())
        });
        Bytes64(_mm512_shrdv_epi64(first, second, _mm512_set1_epi64(step.bits as i64)))
    }
}

/// See [`Bytes::look_up_near`](crate::simd::Bytes::look_up_near).
#[inline(always)]
pub(super) fn look_up_near64(values: Bytes64, table: &[u8; 64]) -> Bytes64 {
    run! {
        let places = _mm512_add_epi8(values.0, _mm512_set1_epi8(32));
        let is_near = _mm512_testn_epi8_mask(places, _mm512_set1_epi8(-64));
        let table = _mm512_loadu_si512(table.as_ptr().cast());
        Bytes64(_mm512_maskz_permutexvar_epi8(is_near, places, table))
    }
}
