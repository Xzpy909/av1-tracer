//! Making numbers from keys, which tell where to look for results from before.

/// Mixes two numbers. Both halves of a product depend on all bits of its factors.
#[inline]
fn multiply(a: u64, b: u64) -> u64 {
    let product = u128::from(a) * u128::from(b);
    product as u64 ^ (product >> 64) as u64
}

/// Makes a number from a key that depends on all of its bits.
#[inline]
pub(super) fn mix(key: u128) -> u64 {
    let half = multiply(key as u64 ^ 0x9E37_79B9_7F4A_7C15, 0xD6E8_FEB8_6659_FD93);
    multiply(half ^ (key >> 64) as u64, 0xA076_1D64_78BD_642F)
}

/// Makes a number from the differences in the area of a transform. Two areas practically never have
/// the same number if they are not the same.
pub(super) fn mix_differences(differences: &[i16]) -> u64 {
    const FACTORS: [u64; 4] = [
        0xA076_1D64_78BD_642F,
        0xE703_7ED1_A0B4_28DB,
        0x8EBC_6AF0_9C88_C6E3,
        0x5899_65CC_7537_4CC3,
    ];
    let join = |part: [i16; 4]| {
        // The compiler turns this into a single step only if it is written like this.
        let [a, b, c, d] = part;
        u64::from(a as u16)
            | u64::from(b as u16) << 16
            | u64::from(c as u16) << 32
            | u64::from(d as u16) << 48
    };
    // The processor can work on four products at the same time. Each of them starts with two
    // different factors, because their order does not matter.
    let [a, b, c, d] = FACTORS;
    let mut states = [b, c, d, a];
    for group in differences.chunks(32) {
        let (parts, _) = group.as_chunks::<8>();
        for ((state, factor), &[a, b, c, d, e, f, g, h]) in
            states.iter_mut().zip(FACTORS).zip(parts)
        {
            *state = multiply(*state ^ join([a, b, c, d]), factor ^ join([e, f, g, h]));
        }
    }
    let [a, b, c, d] = states;
    multiply(a ^ c.rotate_left(32) ^ FACTORS[0], b ^ d.rotate_left(32) ^ FACTORS[1])
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    /// Areas that differ in one place, or have the same differences in another order
    #[test]
    fn differences_have_their_own_numbers() {
        for count in [16, 32, 64, 128, 1024, 4096] {
            let mut numbers = HashSet::from([mix_differences(&vec![0; count])]);
            for place in 0..count {
                for value in [-300, -1, 1, 2, 256] {
                    let mut differences = vec![0; count];
                    differences[place] = value;
                    assert!(numbers.insert(mix_differences(&differences)), "{place} {value}");
                    differences.iter_mut().for_each(|difference| *difference += 7);
                    assert!(numbers.insert(mix_differences(&differences)), "{place} {value}");
                }
            }
        }
    }
}
