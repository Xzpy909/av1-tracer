//! Finds a symbol among four with vector instructions.
#![allow(unsafe_code)]

use std::arch::x86_64::*;

/// The part of the range that belongs to a symbol.
pub(crate) struct Split {
    pub symbol: usize,
    pub low: u32,
    pub high: u32,
}

/// Compares `value` with the parts of `range` for four symbols, and makes the one that was found
/// more likely if `adapt` is set. The last number of `cdf` counts its uses.
#[inline(always)]
pub(crate) fn split_four(cdf: &mut [u16; 5], range: u32, value: u16, adapt: bool) -> Split {
    let [a, b, c, d, uses] = *cdf;
    let parts = u64::from(a) | u64::from(b) << 16 | u64::from(c) << 32 | u64::from(d) << 48;
    // SAFETY: All x86-64 processors have SSE2, and nothing here reads from memory or writes to it.
    unsafe {
        let parts = _mm_cvtsi64_si128(parts as i64);
        // The upper half of the products is the same as shifting them.
        let scale = _mm_set1_epi16((range & 0xff00) as i16);
        let shares = _mm_mulhi_epu16(_mm_slli_epi16::<7>(_mm_srli_epi16::<6>(parts)), scale);
        let lows = _mm_add_epi16(shares, _mm_setr_epi16(12, 8, 4, 0, 0, 0, 0, 0));
        // Set for the symbol and all after it, whose lower ends are not above the value
        let above = _mm_subs_epu16(lows, _mm_set1_epi16(value as i16));
        let is_reached = _mm_cmpeq_epi16(above, _mm_setzero_si128());
        // The last lower end is zero, so one of the four is always set.
        let symbol = ((_mm_movemask_epi8(is_reached).trailing_zeros() / 2) & 3) as usize;
        let lows = _mm_cvtsi128_si64(lows) as u64;
        let highs = lows << 16 | u64::from(range);
        if adapt {
            let rate = _mm_cvtsi32_si128(5 + i32::from(uses > 15) + i32::from(uses > 31));
            let rest = _mm_sub_epi16(_mm_set1_epi16(i16::MIN), parts);
            let larger = _mm_add_epi16(parts, _mm_srl_epi16(rest, rate));
            let smaller = _mm_sub_epi16(parts, _mm_srl_epi16(parts, rate));
            let smaller = _mm_and_si128(is_reached, smaller);
            let parts = _mm_or_si128(smaller, _mm_andnot_si128(is_reached, larger));
            let parts = _mm_cvtsi128_si64(parts) as u64;
            let part = |i: u32| (parts >> (16 * i)) as u16;
            *cdf = [part(0), part(1), part(2), part(3), uses + u16::from(uses < 32)];
        }
        let end = |ends: u64| (ends >> (16 * symbol)) as u32 & 0xffff;
        Split { symbol, low: end(lows), high: end(highs) }
    }
}
