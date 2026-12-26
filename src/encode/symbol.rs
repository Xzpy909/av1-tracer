//! The arithmetic encoder, which writes everything inside tiles.

use crate::symbol::adapt;

/// Something that takes the symbols of a tile one after the other.
pub(super) trait SymbolSink {
    /// Takes a symbol that can have `count` values. The row can have room for more. Its last
    /// number counts how often it has been used.
    fn symbol_of(&mut self, count: usize, value: usize, cdf: &mut [u16]);

    /// Takes a symbol that can have as many values as the row has room for.
    #[inline(always)]
    fn symbol(&mut self, value: usize, cdf: &mut [u16]) {
        self.symbol_of(cdf.len() - 1, value, cdf);
    }

    /// Takes a flag that is true with the probability `part` / 32768, without adapting anything.
    fn flag_with(&mut self, value: bool, part: u32);

    #[inline(always)]
    fn flag(&mut self, value: bool, cdf: &mut [u16; 3]) {
        self.symbol(usize::from(value), cdf);
    }

    /// Takes everything about the difference between a vector to another frame and its candidate,
    /// if this is possible. Otherwise its symbols have to come one after the other.
    #[inline(always)]
    fn vector(&mut self, _difference: [i32; 2]) -> bool {
        false
    }

    /// Takes a bit whose two values are equally likely.
    #[inline]
    fn bit(&mut self, value: bool) {
        self.flag_with(value, 1 << 14);
    }

    /// Takes a number of `count` bits.
    fn bits(&mut self, value: u32, count: u32) {
        for i in (0..count).rev() {
            self.bit(value >> i & 1 == 1);
        }
    }

    /// Takes a number below `limit`, where the smaller numbers may take one bit less.
    fn below(&mut self, value: u32, limit: u32) {
        let width = 32 - limit.leading_zeros();
        let short = (1 << width) - limit;
        if value < short {
            self.bits(value, width - 1);
        } else {
            self.bits(value + short, width);
        }
    }

    /// Takes a number whose length comes first, as that many zeros. It must be below 2^20 - 1.
    fn golomb(&mut self, value: u32) {
        debug_assert!(value < (1 << 20) - 1);
        let length = (value + 1).ilog2();
        self.bits(0, length);
        self.bits(value + 1, length + 1);
    }
}

/// Writes symbols whose probabilities adapt to the values written so far. `SymbolDecoder` reads
/// them again.
pub(super) struct SymbolEncoder {
    bytes: Vec<u8>,
    /// The smallest number that stands for all symbols so far, without the bits that are in
    /// `bytes`. Its lowest 15 bits are compared with the range. The next symbols can only change
    /// the ones above with a carry.
    low: u64,
    /// How many larger numbers stand for the same symbols.
    range: u32,
    /// How many bits of `low` are above the lowest 15.
    held: u32,
}

/// How many bits of `low` are always there.
const OPEN_BITS: u32 = 15;

impl SymbolEncoder {
    pub fn new() -> Self {
        SymbolEncoder { bytes: Vec::new(), low: 0, range: 1 << 15, held: 0 }
    }

    /// Narrows the range to the part from `low` to `high`, and doubles it until it is large again.
    /// The decoder counts these positions from the end of the range.
    #[inline(always)]
    fn narrow(&mut self, low: u32, high: u32) {
        let range = high - low;
        let shift = range.leading_zeros() - 16;
        self.low = (self.low + u64::from(self.range - high)) << shift;
        self.range = range << shift;
        self.held += shift;
        if self.held >= 32 {
            self.move_out();
        }
    }

    /// Moves 32 bits from `low` to the bytes.
    fn move_out(&mut self) {
        self.held -= 32;
        let shift = OPEN_BITS + self.held;
        self.push(self.low >> shift, 4);
        self.low &= (1 << shift) - 1;
    }

    /// Adds a number of `count` bytes. What is too large for them is added to the bytes before.
    fn push(&mut self, value: u64, count: usize) {
        let mut carry = value >> (8 * count);
        for byte in self.bytes.iter_mut().rev() {
            if carry == 0 {
                break;
            }
            carry += u64::from(*byte);
            *byte = carry as u8;
            carry >>= 8;
        }
        self.bytes.extend_from_slice(&value.to_be_bytes()[8 - count..]);
    }

    /// The bytes with all symbols. After the bits that are needed there is a one, and only zeros
    /// follow it.
    pub fn finish(mut self) -> Vec<u8> {
        // The first number in the range that ends like this
        let half = 1 << (OPEN_BITS - 1);
        let bits = (self.low + half - 1) >> OPEN_BITS << 1 | 1;
        let count = self.held + 1;
        self.push(bits << (count.next_multiple_of(8) - count), count.div_ceil(8) as usize);
        self.bytes
    }
}

impl SymbolSink for SymbolEncoder {
    #[inline(always)]
    fn symbol_of(&mut self, count: usize, value: usize, cdf: &mut [u16]) {
        debug_assert!(value < count, "{value} of {count}");
        let scale = self.range >> 8;
        let start = |symbol: usize| {
            let rest = 4 * (count - 1 - symbol) as u32;
            ((scale * (u32::from(cdf[symbol]) >> 6)) >> 1) + rest
        };
        let low = start(value);
        let high = if value > 0 { start(value - 1) } else { self.range };
        self.narrow(low, high);
        adapt(cdf, count, value);
    }

    #[inline]
    fn flag_with(&mut self, value: bool, part: u32) {
        let middle = (((self.range >> 8) * (part >> 6)) >> 1) + 4;
        if value {
            self.narrow(0, middle);
        } else {
            self.narrow(middle, self.range);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::tests::Random;
    use crate::symbol::SymbolDecoder;

    enum Step {
        Symbol(usize),
        FlagWith(bool, u32),
        Bits(u32, u32),
        Golomb(u32),
    }

    /// Writes symbols and reads them again.
    fn check(steps: &[Step], cdf: [u16; 6]) -> Vec<u8> {
        let mut encoder = SymbolEncoder::new();
        let mut row = cdf;
        for step in steps {
            match *step {
                Step::Symbol(value) => encoder.symbol(value, &mut row),
                Step::FlagWith(value, part) => encoder.flag_with(value, part),
                Step::Bits(value, count) => encoder.bits(value, count),
                Step::Golomb(value) => encoder.golomb(value),
            }
        }
        let bytes = encoder.finish();
        let mut decoder = SymbolDecoder::new(&bytes, true);
        let mut row = cdf;
        for (i, step) in steps.iter().enumerate() {
            match *step {
                Step::Symbol(value) => assert_eq!(decoder.symbol(&mut row), value, "step {i}"),
                Step::FlagWith(value, part) => {
                    assert_eq!(decoder.flag_with(part), value, "step {i}");
                }
                Step::Bits(value, count) => assert_eq!(decoder.bits(count), value, "step {i}"),
                Step::Golomb(value) => assert_eq!(decoder.golomb(), value, "step {i}"),
            }
        }
        bytes
    }

    #[test]
    fn everything_can_be_read_again() {
        let mut random = Random::new(1);
        for length in (0..60).chain([1000, 20_000]) {
            let steps: Vec<Step> = (0..length)
                .map(|_| match random.below(4) {
                    0 => Step::Symbol(random.below(5)),
                    1 => Step::FlagWith(random.below(2) == 1, 64 * (1 + random.below(511) as u32)),
                    2 => {
                        let count = 1 + random.below(12) as u32;
                        Step::Bits(random.below(1 << count) as u32, count)
                    }
                    _ => Step::Golomb((random.below((1 << 20) - 1) >> random.below(20)) as u32),
                })
                .collect();
            check(&steps, [26_000, 19_000, 9000, 700, 0, 0]);
        }
    }

    /// Unlikely symbols move the start of the range as far as possible, which gives long carries.
    #[test]
    fn carries() {
        for (first, second) in [(4, 0), (0, 4), (3, 4), (4, 4), (0, 0)] {
            for length in 1..200 {
                let steps: Vec<Step> = (0..length)
                    .map(|i| Step::Symbol(if i % 7 == 6 { second } else { first }))
                    .collect();
                check(&steps, [32_700, 32_600, 32_500, 32_400, 0, 0]);
                check(&steps, [400, 300, 200, 100, 0, 0]);
            }
        }
    }

    /// The bit after the last one that the decoder needs is a one, and only zeros follow.
    #[test]
    fn end_of_the_data() {
        for count in 0..40 {
            let steps: Vec<Step> = (0..count).map(|_| Step::Bits(0, 1)).collect();
            let bytes = check(&steps, [0; 6]);
            let last = *bytes.last().unwrap();
            let used = 8 * bytes.len() as u32 - last.trailing_zeros() - 1;
            // Each bit narrows the range to a bit less or more than the half of it.
            assert!(last != 0 && used.abs_diff(count) <= 1, "{count} bits, {used} used");
        }
    }
}
