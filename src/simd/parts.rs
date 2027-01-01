//! Eight probabilities of a symbol in a vector. This only needs instructions that every x86-64
//! processor has, so there is nothing to choose while the program runs.

pub(crate) use version::Parts;

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
mod version {
    use std::arch::x86_64::*;

    /// Eight numbers with 16 bits.
    #[derive(Clone, Copy)]
    pub(crate) struct Parts(__m128i);

    // SAFETY for everything below: All processors of this kind have SSE2, and nothing else is used.
    // Whatever reads from memory or writes to it has a reference to an array with the right size.
    impl Parts {
        #[inline(always)]
        pub fn load(values: &[u16; 8]) -> Self {
            // SAFETY: see above
            Parts(unsafe { _mm_loadu_si128(values.as_ptr().cast()) })
        }

        #[inline(always)]
        pub fn store(self, output: &mut [u16; 8]) {
            // SAFETY: see above
            unsafe { _mm_storeu_si128(output.as_mut_ptr().cast(), self.0) }
        }

        /// The lower ends of these parts of a range. Only the upper bits of both are used, and the
        /// `rests` are added.
        #[inline(always)]
        pub fn ends(self, range: u32, rests: &[u16; 8]) -> Self {
            let rests = Self::load(rests).0;
            // SAFETY: see above
            Parts(unsafe {
                let parts = _mm_and_si128(_mm_add_epi16(self.0, self.0), _mm_set1_epi16(!127));
                let range = _mm_set1_epi16((range & !255) as i16);
                _mm_add_epi16(_mm_mulhi_epu16(parts, range), rests)
            })
        }

        /// All bits of each of these numbers that is not above `value`, and none of the others.
        #[inline(always)]
        pub fn not_above(self, value: u32) -> Self {
            // SAFETY: see above
            Parts(unsafe {
                let above = _mm_subs_epu16(self.0, _mm_set1_epi16(value as i16));
                _mm_cmpeq_epi16(above, _mm_setzero_si128())
            })
        }

        /// A bit for each number of this vector and the next, if they have all bits or none.
        #[inline(always)]
        pub fn bits(self, next: Self) -> u32 {
            // SAFETY: see above
            unsafe { _mm_movemask_epi8(_mm_packs_epi16(self.0, next.0)) as u32 }
        }

        /// Moves the parts closer to 0 where `mask` has all bits, and the others closer to 32768. A
        /// larger `rate` changes them less.
        #[inline(always)]
        pub fn adapt(self, mask: Self, rate: u16) -> Self {
            // SAFETY: see above
            Parts(unsafe {
                // The distance to the target. The shift rounds down, so that needs to be balanced for
                // negative numbers.
                let target = _mm_set1_epi16(((1 << rate) - 1 - 32768) as i16);
                let distance = _mm_add_epi16(self.0, _mm_andnot_si128(mask.0, target));
                _mm_sub_epi16(self.0, _mm_sra_epi16(distance, _mm_cvtsi32_si128(rate.into())))
            })
        }
    }
}

#[cfg(not(target_arch = "x86_64"))]
use portable as version;

#[cfg(any(test, not(target_arch = "x86_64")))]
mod portable {
    /// Eight numbers with 16 bits.
    #[derive(Clone, Copy)]
    pub(crate) struct Parts([u16; 8]);

    impl Parts {
        #[inline(always)]
        pub fn load(values: &[u16; 8]) -> Self {
            Parts(*values)
        }

        #[inline(always)]
        pub fn store(self, output: &mut [u16; 8]) {
            *output = self.0;
        }

        /// The lower ends of these parts of a range. Only the upper bits of both are used, and the
        /// `rests` are added.
        #[inline(always)]
        pub fn ends(mut self, range: u32, rests: &[u16; 8]) -> Self {
            for (part, rest) in self.0.iter_mut().zip(rests) {
                *part = ((u32::from(*part >> 6) * (range >> 8)) >> 1) as u16 + rest;
            }
            self
        }

        /// All bits of each of these numbers that is not above `value`, and none of the others.
        #[inline(always)]
        pub fn not_above(self, value: u32) -> Self {
            Parts(self.0.map(|number| if number > value as u16 { 0 } else { u16::MAX }))
        }

        /// A bit for each number of this vector and the next, if they have all bits or none.
        #[inline(always)]
        pub fn bits(self, next: Self) -> u32 {
            let bits = |numbers: [u16; 8]| {
                let mut bits = 0;
                for (i, number) in numbers.into_iter().enumerate() {
                    bits |= u32::from(number & 1 << i);
                }
                bits
            };
            bits(self.0) | bits(next.0) << 8
        }

        /// Moves the parts closer to 0 where `mask` has all bits, and the others closer to 32768. A
        /// larger `rate` changes them less.
        #[inline(always)]
        pub fn adapt(mut self, mask: Self, rate: u16) -> Self {
            let target = ((1 << rate) - 1 - 32768) as i16;
            for (part, mask) in self.0.iter_mut().zip(mask.0) {
                let distance = (*part as i16).wrapping_add(!mask as i16 & target);
                *part = part.wrapping_sub((distance >> rate) as u16);
            }
            self
        }
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::{portable, version};
    use crate::encode::tests::Random;

    /// Both versions have to give the same results for everything that can happen.
    #[test]
    fn versions_agree() {
        let mut random = Random::new(1);
        for _ in 0..20_000 {
            let parts = [0; 8].map(|_: u16| random.below(32768) as u16);
            let rests = [0; 8].map(|_: u16| random.below(61) as u16);
            let (range, value) = (32768 + random.below(32768) as u32, random.below(65536) as u32);
            let rate = 4 + random.below(4) as u16;

            let own = version::Parts::load(&parts);
            let other = portable::Parts::load(&parts);
            let same = |own: version::Parts, other: portable::Parts| {
                let (mut a, mut b) = ([0; 8], [0; 8]);
                own.store(&mut a);
                other.store(&mut b);
                assert_eq!(a, b);
            };
            let (own_ends, other_ends) = (own.ends(range, &rests), other.ends(range, &rests));
            same(own_ends, other_ends);
            let (own_mask, other_mask) = (own_ends.not_above(value), other_ends.not_above(value));
            same(own_mask, other_mask);
            let (own_next, other_next) = (own.not_above(value), other.not_above(value));
            assert_eq!(own_mask.bits(own_next), other_mask.bits(other_next));
            same(own.adapt(own_mask, rate), other.adapt(other_mask, rate));
        }
    }
}
