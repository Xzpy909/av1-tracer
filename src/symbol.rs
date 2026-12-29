//! The arithmetic decoder, which reads everything inside tiles.

#[cfg(target_arch = "x86_64")]
use crate::simd::split_four;

/// Reads symbols whose probabilities adapt to the values read so far.
#[derive(Clone)]
pub(crate) struct SymbolDecoder<'a> {
    data: &'a [u8],
    position: usize,
    /// The upper 16 bits are the value that is compared with parts of the range. The bits below
    /// have been read ahead.
    window: u64,
    range: u32,
    /// How many bits have been read ahead, or a negative number if there are too few.
    ahead: i32,
    adapt: bool,
}

/// Below the 16 bits in use, the window has room for this many bits minus the last byte.
const REFILL_SHIFT: i32 = 40;

impl<'a> SymbolDecoder<'a> {
    pub fn new(data: &'a [u8], adapt: bool) -> Self {
        let mut decoder = SymbolDecoder {
            data,
            position: 0,
            window: u64::MAX >> 1,
            range: 1 << 15,
            ahead: -15,
            adapt,
        };
        decoder.refill();
        decoder
    }

    /// Fills the window. Behind the end of the data, zeros follow.
    #[inline(always)]
    fn refill(&mut self) {
        let mut shift = REFILL_SHIFT - self.ahead;
        while shift >= 0 {
            // The window holds the complement of the data, and new bits start out as ones.
            if let Some(&byte) = self.data.get(self.position) {
                self.window ^= u64::from(byte) << shift;
                self.position += 1;
            }
            shift -= 8;
            self.ahead += 8;
        }
    }

    /// Narrows the range to the part from `low` to `high`, and doubles it until it is large again.
    #[inline(always)]
    fn narrow(&mut self, low: u32, high: u32) {
        let range = high - low;
        let window = self.window - (u64::from(low) << 48);
        let shift = range.leading_zeros() - 16;
        self.range = range << shift;
        self.window = window << shift | ((1 << shift) - 1);
        self.ahead -= shift as i32;
        if self.ahead < 0 {
            self.refill();
        }
    }

    /// Reads a symbol with `count` possible values. The last number of `cdf` counts its uses.
    #[inline(always)]
    fn read(&mut self, cdf: &mut [u16], count: usize) -> usize {
        let value = (self.window >> 48) as u32;
        let scale = self.range >> 8;
        let mut high = self.range;
        let mut low = high;
        let mut symbol = 0;
        for (i, &part) in cdf[..count].iter().enumerate() {
            let rest = 4 * (count - 1 - i) as u32;
            low = ((scale * (u32::from(part) >> 6)) >> 1) + rest;
            if value >= low {
                symbol = i;
                break;
            }
            high = low;
        }
        self.narrow(low, high);
        if self.adapt {
            adapt(cdf, count, symbol);
        }
        symbol
    }

    /// Does the same as [`read`](Self::read) for four values. If the first one is likely, the
    /// processor can guess it and go on before the result is known. Otherwise a comparison with all
    /// of them at once is faster, because wrong guesses take a lot of time.
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn read_four(&mut self, cdf: &mut [u16; 5]) -> usize {
        /// Below this, the first value has a probability of more than 63 %.
        const LIKELY: u16 = 12000;
        let value = (self.window >> 48) as u16;
        if cdf[0] < LIKELY {
            let low = (((self.range >> 8) * (u32::from(cdf[0]) >> 6)) >> 1) + 12;
            if u32::from(value) >= low {
                self.narrow(low, self.range);
                if self.adapt {
                    adapt(cdf, 4, 0);
                }
                return 0;
            }
        }
        let split = split_four(cdf, self.range, value, self.adapt);
        self.narrow(split.low, split.high);
        split.symbol
    }

    /// Reads a symbol with `N - 1` possible values.
    #[inline(always)]
    pub fn symbol<const N: usize>(&mut self, cdf: &mut [u16; N]) -> usize {
        // Most symbols have four values.
        #[cfg(target_arch = "x86_64")]
        if let Ok(cdf) = <&mut [u16; 5]>::try_from(&mut cdf[..]) {
            return self.read_four(cdf);
        }
        self.read(cdf, N - 1)
    }

    /// Reads a symbol with fewer possible values than the row has room for.
    pub fn symbol_of(&mut self, count: usize, cdf: &mut [u16]) -> usize {
        self.read(cdf, count)
    }

    #[inline(always)]
    pub fn flag(&mut self, cdf: &mut [u16; 3]) -> bool {
        self.symbol(cdf) == 1
    }

    /// Reads a bit whose two values are equally likely.
    #[inline]
    pub fn bit(&mut self) -> bool {
        self.flag_with(1 << 14)
    }

    /// Reads a flag that is true with the probability `part` / 32768, without adapting anything.
    #[inline]
    pub fn flag_with(&mut self, part: u32) -> bool {
        let value = (self.window >> 48) as u32;
        let middle = (((self.range >> 8) * (part >> 6)) >> 1) + 4;
        let result = value < middle;
        if result {
            self.narrow(0, middle);
        } else {
            self.narrow(middle, self.range);
        }
        result
    }

    /// Reads a number of `count` bits.
    pub fn bits(&mut self, count: u32) -> u32 {
        (0..count).fold(0, |value, _| value << 1 | u32::from(self.bit()))
    }

    /// Reads a number whose length comes first, as that many zeros. More than 19 zeros are not
    /// allowed, so reading stops after the next one.
    pub fn golomb(&mut self) -> u32 {
        let mut length = 0;
        while length < 20 && !self.bit() {
            length += 1;
        }
        (1 << length | self.bits(length)) - 1
    }

    /// Reads a number below `limit`, where the smaller numbers may take one bit less.
    pub fn below(&mut self, limit: u32) -> u32 {
        let width = 32 - limit.leading_zeros();
        let short = (1 << width) - limit;
        let value = self.bits(width - 1);
        if value < short {
            return value;
        }
        (value << 1) - short + self.bits(1)
    }
}

/// Makes a symbol more likely after it was used. The first uses of a row change it the most.
#[inline(always)]
pub(crate) fn adapt(cdf: &mut [u16], count: usize, symbol: usize) {
    if let (4, Ok(cdf)) = (count, <&mut [u16; 5]>::try_from(&mut *cdf)) {
        return adapt_four(cdf, symbol);
    }
    let last = cdf.len() - 1;
    let uses = cdf[last];
    let rate = 3 + u32::from(uses > 15) + u32::from(uses > 31) + count.ilog2().min(2);
    for (i, part) in cdf[..count - 1].iter_mut().enumerate() {
        if i < symbol {
            *part += (32768 - *part) >> rate;
        } else {
            *part -= *part >> rate;
        }
    }
    cdf[last] = uses + u16::from(uses < 32);
}

/// Does the same for symbols with four values, which most of them have. All parts fit into one
/// number, so they change at the same time.
#[inline(always)]
fn adapt_four(cdf: &mut [u16; 5], symbol: usize) {
    /// The same number for each part.
    const fn all(part: u16) -> u64 {
        part as u64 * 0x0001_0001_0001_0001
    }

    let [a, b, c, d, uses] = *cdf;
    let parts = u64::from(a) | u64::from(b) << 16 | u64::from(c) << 32 | u64::from(d) << 48;
    let before = (1 << (16 * (symbol % 4))) - 1;
    let rate = 5 + u32::from(uses > 15) + u32::from(uses > 31);
    // A part can lose the bits that belong to the one below it.
    let is_own = all(u16::MAX >> rate);
    let more = (all(1 << 15) - parts) >> rate & is_own & before;
    let less = parts >> rate & is_own & !before;
    let parts = parts + more - less;
    let part = |i: u32| (parts >> (16 * i)) as u16;
    *cdf = [part(0), part(1), part(2), part(3), uses + u16::from(uses < 32)];
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::tests::Random;

    #[test]
    fn rows_of_four_adapt_like_others() {
        let mut random = Random::new(1);
        let mut parts = [32768, 1, 0].to_vec();
        for i in 0..2000 {
            if i > 0 {
                parts = (0..3).map(|_| random.below(32769) as u16).collect();
                parts.sort_by_key(|&part| std::cmp::Reverse(part));
            }
            let uses = random.below(33) as u16;
            for symbol in 0..4 {
                let mut row = [parts[0], parts[1], parts[2], 0, uses];
                // With more room, the counter is further behind.
                let mut other = [parts[0], parts[1], parts[2], 0, 7, uses];
                adapt(&mut row, 4, symbol);
                adapt(&mut other, 4, symbol);
                assert_eq!(row[..4], other[..4]);
                assert_eq!(row[4], other[5]);
            }
        }
    }

    #[test]
    fn vectors_find_the_same_symbols() {
        let mut random = Random::new(1);
        for (adapt, limit) in [(true, 256), (false, 256), (true, 2)] {
            // With small bytes, the first or the last symbols are much more likely.
            let data: Vec<u8> = (0..4000).map(|_| random.below(limit) as u8).collect();
            let mut decoders = [SymbolDecoder::new(&data, adapt), SymbolDecoder::new(&data, adapt)];
            let mut found = [0; 4];
            for i in 0..12000 {
                let mut parts = [0; 3].map(|_: u16| random.below(32768) as u16);
                parts.sort_by_key(|&part| std::cmp::Reverse(part));
                let mut cdf = [parts[0], parts[1], parts[2], 0, random.below(33) as u16];
                let mut other = cdf;
                let symbol = decoders[0].symbol(&mut cdf);
                assert_eq!(symbol, decoders[1].read(&mut other, 4), "symbol {i}");
                assert_eq!(cdf, other, "symbol {i}");
                let [a, b] = [&decoders[0], &decoders[1]].map(|d| (d.window, d.range, d.position));
                assert_eq!(a, b, "symbol {i}");
                found[symbol] += 1;
            }
            assert!(found.iter().all(|&count| count > 100), "{found:?}");
        }
    }
}
