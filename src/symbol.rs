//! The arithmetic decoder, which reads everything inside tiles.

use crate::simd::Parts;
use std::hint::select_unpredictable as select;

/// Reads symbols whose probabilities adapt to the values read so far.
#[derive(Clone)]
pub(crate) struct SymbolDecoder<'a> {
    data: &'a [u8],
    position: usize,
    /// The upper 16 bits are the value that is compared with parts of the range. The bits below
    /// have been read ahead, up to the last bit that is set. That one only marks their end.
    window: u64,
    range: u32,
    /// Each change of a probability keeps only these bits, which are all or none. The changes for
    /// four values are in one number. Uses are always counted, because their number only matters for
    /// such changes.
    kept: u64,
}

impl<'a> SymbolDecoder<'a> {
    /// The probabilities only change if `adapt` is set.
    pub fn new(data: &'a [u8], adapt: bool) -> Self {
        let kept = if adapt { u64::MAX } else { 0 };
        let mut decoder =
            SymbolDecoder { data, position: 0, window: 1 << 62, range: 1 << 15, kept };
        decoder.refill();
        decoder
    }

    /// Fills the window.
    #[inline(always)]
    fn refill(&mut self) {
        // The window holds the complement of the data. The next bit replaces the mark, and as many
        // bytes follow as there is room for before the new mark.
        let next = !next_bytes(self.data, self.position);
        let mark = self.window.trailing_zeros();
        let end = mark % 8;
        let bits = (next >> (63 - mark) >> end | 1) << end;
        self.window = self.window ^ 1 << mark | bits;
        self.position += mark as usize / 8;
    }

    /// Narrows the range to the part from `low` to `high`, and doubles it until it is large again.
    #[inline(always)]
    fn narrow(&mut self, low: u32, high: u32) {
        let range = high - low;
        let window = self.window - (u64::from(low) << 48);
        // This needs one instruction less than with all 32 bits.
        let shift = (range as u16).leading_zeros();
        self.range = range << shift;
        self.window = window << shift;
        // Symbols need up to 15 bits.
        if self.window as u32 == 0 {
            self.refill();
        }
    }

    /// The upper 16 bits of the window
    #[inline(always)]
    fn value(&self) -> u32 {
        (self.window >> 48) as u32
    }

    /// The lower end of the range for a value. `part` is the probability of all values after it,
    /// and `rest` keeps some of the range for each of them.
    #[inline(always)]
    fn low(&self, part: u16, rest: usize) -> u32 {
        (((self.range >> 8) * u32::from(part >> 6)) >> 1) + rest as u32
    }

    /// Reads a symbol with `count` possible values.
    #[inline(always)]
    fn read(&mut self, cdf: &mut [u16], count: usize) -> usize {
        let value = self.value();
        let mut high = self.range;
        let mut low = high;
        let mut symbol = 0;
        for (i, &part) in cdf[..count].iter().enumerate() {
            low = self.low(part, 4 * (count - 1 - i));
            if value >= low {
                symbol = i;
                break;
            }
            high = low;
        }
        self.narrow(low, high);
        if self.kept > 0 {
            adapt(cdf, count, symbol);
        }
        symbol
    }

    /// Reads a symbol with four possible values. Returns 20 times its value, or nothing if it is 3.
    ///
    /// Only for the last value there is an `if`, because the processor can guess it better than the
    /// others. With `CAN_BE_LIKELY`, this is also so for the first value where it is likely.
    #[inline(always)]
    pub fn of_four<const CAN_BE_LIKELY: bool>(&mut self, row: &mut Four) -> Option<u32> {
        /// Below this, the first value is likely enough. This is a probability divided by 64.
        const LIKELY: u16 = 62;
        // Twice the lower ends of the range for the first three values
        let parts = row.0 >> 14 & (1023 * EACH);
        let ends = parts * u64::from(self.range >> 8) + (24 | 16 << 20 | 8 << 40);
        let end = |i: u32| u32::from((ends >> (20 * i + 1)) as u16);
        let value = self.value();
        let first = end(0);
        if CAN_BE_LIKELY && (parts as u16) < LIKELY && value >= first {
            self.narrow(first, self.range);
            row.adapt(0, self.kept);
            return Some(0);
        }
        let third = end(2);
        if value < third {
            self.narrow(0, third);
            row.adapt(60, self.kept);
            return None;
        }
        let second = end(1);
        let (is_first, is_second) = (value >= first, value >= second);
        let low = select(is_first, first, select(is_second, second, third));
        let high = select(is_first, self.range, select(is_second, first, second));
        let symbol = select(is_first, 0, select(is_second, 20, 40));
        self.narrow(low, high);
        row.adapt(symbol, self.kept);
        Some(symbol)
    }

    /// Reads a symbol with `N - 1` possible values.
    #[inline(always)]
    pub fn symbol<const N: usize>(&mut self, cdf: &mut [u16; N]) -> usize {
        // Most symbols have four values.
        if let Ok(cdf) = <&mut [u16; 5]>::try_from(&mut cdf[..]) {
            let mut row = Four::new(cdf);
            let symbol = self.of_four::<true>(&mut row);
            *cdf = row.row();
            return symbol.map_or(3, |symbol| symbol as usize >> 4);
        }
        if let Ok(cdf) = <&mut [u16; 3]>::try_from(&mut cdf[..]) {
            return usize::from(self.flag(cdf));
        }
        if let Ok([first, second, _, uses]) = <&mut [u16; 4]>::try_from(&mut cdf[..]) {
            return self.of_three([first, second], uses);
        }
        if N < 8 {
            return self.read(cdf, N - 1);
        }
        self.of_many(cdf)
    }

    /// Reads a symbol with `N` possible values, from 2 to 8, from a row with room for eight.
    #[inline(always)]
    pub fn of_some<const N: usize>(&mut self, cdf: &mut [u16; 9]) -> usize {
        let [first, second, third, .., uses] = cdf;
        match N {
            2 => usize::from(self.of_two(first, uses)),
            3 => self.of_three([first, second], uses),
            4 => {
                let mut row = Four::new(&[*first, *second, *third, 0, *uses]);
                let symbol = self.of_four::<false>(&mut row);
                [*first, *second, *third, _, *uses] = row.row();
                symbol.map_or(3, |symbol| symbol as usize / 20)
            }
            _ => self.of_up_to_eight::<N>(cdf),
        }
    }

    /// Reads a symbol like [`of_some`](Self::of_some), but only if it has the first value. This is
    /// faster if that is likely, because the processor can guess it.
    #[inline(always)]
    pub fn is_first<const N: usize>(&mut self, cdf: &mut [u16; 9]) -> bool {
        let end = self.low(cdf[0], 4 * (N - 1));
        if self.value() < end {
            return false;
        }
        self.range -= end;
        self.window -= u64::from(end) << 48;
        if self.range < 1 << 15 {
            self.narrow(0, self.range);
        }
        let uses = cdf[8];
        let rate = if N < 4 { 4 } else { 5 } + (uses >> 4);
        for part in &mut cdf[..N - 1] {
            *part -= *part >> rate & self.kept as u16;
        }
        cdf[8] = uses + u16::from(uses < 32);
        true
    }

    /// Reads a symbol with two possible values, which has one probability.
    #[inline(always)]
    fn of_two(&mut self, part: &mut u16, uses: &mut u16) -> bool {
        let result = self.flag_from(self.low(*part, 4));
        *part = self.adapt_part(*part, result, 4 + (*uses >> 4));
        *uses += u16::from(*uses < 32);
        result
    }

    /// Reads a symbol with three possible values.
    #[inline(always)]
    fn of_three(&mut self, parts: [&mut u16; 2], uses: &mut u16) -> usize {
        let ends = [self.low(*parts[0], 8), self.low(*parts[1], 4)];
        let is_below = ends.map(|end| self.value() < end);
        let low = select(is_below[0], select(is_below[1], 0, ends[1]), ends[0]);
        let high = select(is_below[0], select(is_below[1], ends[1], ends[0]), self.range);
        self.narrow(low, high);
        for (part, is_below) in parts.into_iter().zip(is_below) {
            *part = self.adapt_part(*part, is_below, 4 + (*uses >> 4));
        }
        *uses += u16::from(*uses < 32);
        usize::from(is_below[0]) + usize::from(is_below[1])
    }

    /// Reads a symbol with `N` possible values without any decision, like [`of_many`](Self::of_many).
    #[inline(always)]
    fn of_up_to_eight<const N: usize>(&mut self, cdf: &mut [u16; 9]) -> usize {
        let uses = cdf[8];
        let parts: &mut [u16; 8] = (&mut cdf[..8]).try_into().expect("there are 8");
        let row = Parts::load(parts);
        let ends = row.ends(self.range, const { &rests(N, 0) });
        let mut all = [0; 16];
        all[0] = self.range as u16;
        ends.store((&mut all[1..9]).try_into().expect("there are 8"));
        let mask = ends.not_above(self.value());
        let symbol = mask.bits(mask).trailing_zeros() as usize;
        if self.kept > 0 {
            row.adapt(mask, 5 + (uses >> 4)).store(parts);
            cdf[8] = uses + u16::from(uses < 32);
        }
        let (high, low) = (all[symbol % 16], all[(symbol + 1) % 16]);
        self.narrow(low.into(), high.into());
        symbol
    }

    /// Reads a symbol with 7 to 16 possible values. This is done without any decision, because they
    /// would be hard to predict.
    #[inline(never)]
    fn of_many<const N: usize>(&mut self, cdf: &mut [u16; N]) -> usize {
        // Two vectors have room for all parts. They overlap if there are less than 16. If there are
        // only 7, the vector has the number of uses too, which is so small that it does not matter.
        let count = N - 1;
        let start = count.saturating_sub(8);
        let uses = cdf[count];
        let value = self.value();
        let first = Parts::load(cdf[..8].try_into().expect("there are 8"));
        let second = Parts::load(cdf[start..start + 8].try_into().expect("there are 8"));
        let mut ends = [0; 32];
        ends[0] = self.range as u16;
        let first_ends = first.ends(self.range, const { &rests(N - 1, 0) });
        first_ends.store((&mut ends[1..9]).try_into().expect("there are 8"));
        let first_mask = first_ends.not_above(value);
        let rate = 5 + (uses >> 4);
        let symbol;
        if start > 0 {
            let rests = const { &rests(N - 1, (N - 1).saturating_sub(8)) };
            let second_ends = second.ends(self.range, rests);
            second_ends.store((&mut ends[1 + start..9 + start]).try_into().expect("there are 8"));
            let second_mask = second_ends.not_above(value);
            let bits = first_mask.bits(second_mask);
            symbol = (bits & 255 | bits >> 8 << start).trailing_zeros() as usize;
            if self.kept > 0 {
                let second = second.adapt(second_mask, rate);
                second.store((&mut cdf[start..start + 8]).try_into().expect("there are 8"));
            }
        } else {
            symbol = first_mask.bits(first_mask).trailing_zeros() as usize;
        }
        if self.kept > 0 {
            let first = first.adapt(first_mask, rate);
            first.store((&mut cdf[..8]).try_into().expect("there are 8"));
            cdf[count] = uses + u16::from(uses < 32);
        }
        let (high, low) = (ends[symbol % 32], ends[(symbol + 1) % 32]);
        self.narrow(low.into(), high.into());
        symbol
    }

    /// Makes a part of a row larger or smaller.
    #[inline(always)]
    fn adapt_part(&self, part: u16, is_larger: bool, rate: u16) -> u16 {
        let part = i32::from(part);
        let target = select(is_larger, 1 << 15, (1 << rate) - 1);
        (part + ((target - part) >> rate & self.kept as i32)) as u16
    }

    #[inline(always)]
    pub fn flag(&mut self, [part, _, uses]: &mut [u16; 3]) -> bool {
        self.of_two(part, uses)
    }

    /// Reads a flag that is true below a part of the range.
    #[inline(always)]
    fn flag_from(&mut self, low: u32) -> bool {
        let result = self.value() < low;
        self.narrow(select(result, 0, low), select(result, low, self.range));
        result
    }

    /// Reads a bit whose two values are equally likely.
    #[inline]
    pub fn bit(&mut self) -> bool {
        self.flag_with(1 << 14)
    }

    /// Reads a flag that is true with the probability `part` / 32768, without adapting anything.
    #[inline]
    pub fn flag_with(&mut self, part: u32) -> bool {
        self.flag_from(self.low(part as u16, 4))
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

/// What is kept of the range for all values after each one, for eight of them from `start` on.
const fn rests(count: usize, start: usize) -> [u16; 8] {
    let mut rests = [0; 8];
    let mut i = 0;
    while i < 8 && start + i < count {
        rests[i] = 4 * (count - 1 - start - i) as u16;
        i += 1;
    }
    rests
}

/// Makes a symbol more likely after it was used. The first uses of a row change it the most.
#[inline(always)]
pub(crate) fn adapt(cdf: &mut [u16], count: usize, symbol: usize) {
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

/// The probabilities of a symbol with four values in a single number, which is faster to work with
/// than a row. The lower 8 bits count the uses. Three numbers with 16 bits follow, each 20 bits
/// after the one before, so that calculations with all of them at once have some room.
#[derive(Clone, Copy, Default)]
pub(crate) struct Four(u64);

/// The same for each of the three numbers, when multiplied with it
const EACH: u64 = 1 | 1 << 20 | 1 << 40;

impl Four {
    #[inline(always)]
    pub fn new(&[a, b, c, _, uses]: &[u16; 5]) -> Self {
        Four(u64::from(uses) | u64::from(a) << 8 | u64::from(b) << 28 | u64::from(c) << 48)
    }

    #[inline(always)]
    pub fn row(self) -> [u16; 5] {
        let part = |i: u32| (self.0 >> (8 + 20 * i)) as u16;
        [part(0), part(1), part(2), 0, (self.0 & 255) as u16]
    }

    /// Does the same as [`adapt`] with the bits of the changes that should be kept. `symbol` is 20
    /// times the value.
    #[inline(always)]
    fn adapt(&mut self, symbol: u32, kept: u64) {
        // Without the bits that come from the next number, because all are shifted at once
        let kept = kept & (0x7ff * EACH) << 8;
        let uses = self.0 as u8;
        let rate = 5 + (uses >> 4);
        let smaller = self.0 >> rate & kept;
        let larger = ((EACH << 23) + 255 - self.0) >> rate & kept;
        let before = (1 << symbol) - 1;
        self.0 = self.0 - smaller + ((smaller + larger) & before) + u64::from(uses < 32);
    }
}

/// The next eight bytes. Behind the end of the data, zeros follow. This is not needed often, so it
/// should not take registers from the code that is.
#[cold]
#[inline(never)]
fn next_bytes(data: &[u8], position: usize) -> u64 {
    let rest = data.get(position..).unwrap_or_default();
    match rest.first_chunk() {
        Some(&bytes) => u64::from_be_bytes(bytes),
        None => {
            let mut bytes = [0; 8];
            bytes[..rest.len()].copy_from_slice(rest);
            u64::from_be_bytes(bytes)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::tests::Random;

    /// Reads bit after bit, as the specification describes it.
    struct Simple<'a> {
        data: &'a [u8],
        position: usize,
        value: u32,
        range: u32,
        adapts: bool,
    }

    impl<'a> Simple<'a> {
        fn new(data: &'a [u8], adapts: bool) -> Self {
            let mut decoder = Simple { data, position: 0, value: 0, range: 1 << 15, adapts };
            (0..15).for_each(|_| decoder.read_bit());
            decoder
        }

        /// Adds the complement of the next bit to the value. Zeros follow behind the end.
        fn read_bit(&mut self) {
            let byte = self.data.get(self.position / 8).unwrap_or(&0);
            let bit = byte >> (7 - self.position % 8) & 1;
            self.value = self.value << 1 | u32::from(bit ^ 1);
            self.position += 1;
        }

        fn symbol(&mut self, cdf: &mut [u16]) -> usize {
            let count = cdf.len() - 1;
            let (mut symbol, mut high) = (0, self.range);
            let low = loop {
                let part = u32::from(cdf[symbol] >> 6);
                let low = (((self.range >> 8) * part) >> 1) + 4 * (count - 1 - symbol) as u32;
                if self.value >= low {
                    break low;
                }
                (symbol, high) = (symbol + 1, low);
            };
            (self.range, self.value) = (high - low, self.value - low);
            while self.range < 1 << 15 {
                self.range <<= 1;
                self.read_bit();
            }
            if self.adapts {
                adapt(cdf, count, symbol);
            }
            symbol
        }
    }

    #[test]
    fn symbols_match_simple_way() {
        /// Reads a symbol with `N - 1` values in both ways.
        fn check<const N: usize>(
            (decoder, simple): (&mut SymbolDecoder, &mut Simple),
            random: &mut Random,
        ) -> usize {
            let mut cdf = [0; N].map(|_: u16| random.below(32768) as u16);
            cdf[..N - 2].sort_by_key(|&part| std::cmp::Reverse(part));
            (cdf[N - 2], cdf[N - 1]) = (0, random.below(33) as u16);
            let mut other = cdf;
            let symbol = match N {
                3 => usize::from(decoder.flag((&mut cdf[..]).try_into().unwrap())),
                _ => decoder.symbol(&mut cdf),
            };
            assert_eq!(symbol, simple.symbol(&mut other));
            assert_eq!(cdf[..N - 1], other[..N - 1]);
            assert!(!simple.adapts || cdf[N - 1] == other[N - 1], "the number of uses");
            assert_eq!((decoder.value(), decoder.range), (simple.value, simple.range));
            symbol
        }

        /// The same for `N` values in a row with room for eight.
        fn check_some<const N: usize>(
            (decoder, simple): (&mut SymbolDecoder, &mut Simple),
            random: &mut Random,
        ) -> usize {
            let mut cdf = [0; 9];
            cdf[..N - 1].fill_with(|| random.below(32768) as u16);
            cdf[..N - 1].sort_by_key(|&part| std::cmp::Reverse(part));
            cdf[8] = random.below(33) as u16;
            let mut other = [&cdf[..N], &cdf[8..]].concat();
            let symbol = match random.below(2) {
                0 if decoder.is_first::<N>(&mut cdf) => 0,
                _ => decoder.of_some::<N>(&mut cdf),
            };
            assert_eq!(symbol, simple.symbol(&mut other));
            assert_eq!(cdf[..N], other[..N]);
            assert!(cdf[N..8].iter().all(|&part| part == 0), "room that is not used");
            assert!(!simple.adapts || cdf[8] == other[N], "the number of uses");
            assert_eq!((decoder.value(), decoder.range), (simple.value, simple.range));
            symbol
        }

        let mut random = Random::new(1);
        for (adapts, limit) in [(true, 256), (false, 256), (true, 2)] {
            // With small bytes, the first or the last values are much more likely.
            let data: Vec<u8> = (0..4000).map(|_| random.below(limit) as u8).collect();
            let mut decoder = SymbolDecoder::new(&data, adapts);
            let mut simple = Simple::new(&data, adapts);
            let mut found = [0; 4];
            // Some symbols are behind the end of the data.
            while simple.position < 8 * data.len() + 1000 {
                let both = (&mut decoder, &mut simple);
                match random.below(40) {
                    0 => check::<3>(both, &mut random),
                    1 => check::<4>(both, &mut random),
                    2 => check::<6>(both, &mut random),
                    3 => check::<7>(both, &mut random),
                    4 => check::<8>(both, &mut random),
                    5 => check::<9>(both, &mut random),
                    6 => check::<10>(both, &mut random),
                    7 => check::<14>(both, &mut random),
                    8 => check::<17>(both, &mut random),
                    9 => check_some::<2>(both, &mut random),
                    10 => check_some::<3>(both, &mut random),
                    11 => check_some::<4>(both, &mut random),
                    12 => check_some::<5>(both, &mut random),
                    13 => check_some::<6>(both, &mut random),
                    14 => check_some::<7>(both, &mut random),
                    15 => check_some::<8>(both, &mut random),
                    _ => {
                        let symbol = check::<5>(both, &mut random);
                        found[symbol] += 1;
                        symbol
                    }
                };
            }
            assert!(found.iter().all(|&count| count > 100), "{found:?}");
        }
    }

    #[test]
    fn reads_short_data() {
        let mut random = Random::new(2);
        for length in 1..20 {
            let data: Vec<u8> = (0..length).map(|_| random.below(256) as u8).collect();
            let (mut decoder, mut simple) =
                (SymbolDecoder::new(&data, false), Simple::new(&data, false));
            for i in 0..300 {
                let bit = simple.symbol(&mut [1 << 14, 0, 0]);
                assert_eq!(usize::from(decoder.bit()), bit, "{length} bytes, bit {i}");
            }
        }
    }

    #[test]
    fn packed_rows_adapt_like_others() {
        let mut random = Random::new(3);
        for i in 0..2000 {
            // The largest and the smallest numbers are among them.
            let limit = [2, 100, 32769][i % 3];
            let [a, b, c] = [(); 3].map(|_| random.below(limit) as u16);
            let [a, b, c] = if i % 2 > 0 { [a, b, c].map(|part| 32768 - part) } else { [a, b, c] };
            let row = [a, b, c, 0, random.below(33) as u16];
            assert_eq!(Four::new(&row).row(), row);
            for symbol in 0..4 {
                let (mut expected, mut packed) = (row, Four::new(&row));
                adapt(&mut expected, 4, symbol);
                packed.adapt(20 * symbol as u32, u64::MAX);
                assert_eq!(packed.row(), expected, "value {symbol} of {row:?}");
            }
        }
    }
}
