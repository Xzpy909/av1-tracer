//! The arithmetic decoder, which reads everything inside tiles.

use crate::simd::Parts;
use std::hint::select_unpredictable as select;

/// Reads symbols whose probabilities adapt to the values read so far. The code for levels in our own
/// assembly also works with the fields.
#[derive(Clone)]
pub(crate) struct SymbolDecoder<'a> {
    pub data: &'a [u8],
    /// The next byte that is not in the window.
    pub position: usize,
    /// The upper 16 bits are the value that is compared with parts of the range. The bits below
    /// have been read ahead, up to the last bit that is set. That one only marks their end.
    pub window: u64,
    /// The range is in the upper 16 bits too. All others are zero.
    pub range: u64,
    /// Each change of a probability keeps only these bits, which are all or none. The changes for
    /// four values are in one number. Uses are always counted, because their number only matters for
    /// such changes.
    pub kept: u64,
}

/// The upper 16 bits of a number, where the value and the range are
pub(crate) const TOP: u64 = 0xffff << 48;

impl<'a> SymbolDecoder<'a> {
    /// The probabilities only change if `adapt` is set.
    pub fn new(data: &'a [u8], adapt: bool) -> Self {
        let kept = if adapt { u64::MAX } else { 0 };
        let mut decoder =
            SymbolDecoder { data, position: 0, window: 1 << 62, range: 1 << 63, kept };
        decoder.refill();
        decoder
    }

    /// Goes on at the same position with the same data, which can be somewhere else in memory. Without
    /// the data, the position can be kept for later.
    pub fn with_data<'b>(&self, data: &'b [u8]) -> SymbolDecoder<'b> {
        let &SymbolDecoder { position, window, range, kept, .. } = self;
        SymbolDecoder { data, position, window, range, kept }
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

    /// Narrows the range to the part from `low` to `high`.
    #[inline(always)]
    fn narrow(&mut self, low: u64, high: u64) {
        self.grow(high - low, self.window - low);
    }

    /// The same with numbers that are not in the upper bits.
    #[inline(always)]
    fn narrow_to(&mut self, low: u16, high: u16) {
        self.narrow(u64::from(low) << 48, u64::from(high) << 48);
    }

    /// Doubles the new range and window until the range is large again.
    #[inline(always)]
    fn grow(&mut self, range: u64, window: u64) {
        let shift = range.leading_zeros();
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
    fn low(&self, part: u16, rest: usize) -> u64 {
        ((((self.range >> 56) * u64::from(part >> 6)) >> 1) + rest as u64) << 48
    }

    /// Reads a symbol with `count` possible values.
    #[inline(always)]
    fn read(&mut self, cdf: &mut [u16], count: usize) -> usize {
        let mut high = self.range;
        let mut low = high;
        let mut symbol = 0;
        for (i, &part) in cdf[..count].iter().enumerate() {
            low = self.low(part, 4 * (count - 1 - i));
            if self.window >= low {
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

    /// Reads a symbol with four possible values. Returns nothing if it is the last one.
    ///
    /// Only for the last value there is an `if`, because the processor can guess it better than the
    /// others. With `CAN_BE_LIKELY`, this is also so for the first value where it is likely.
    #[inline(always)]
    pub fn of_four<const CAN_BE_LIKELY: bool>(&mut self, row: &mut Four) -> Option<u32> {
        let old = row.0;
        let kept = self.kept & Four::CHANGES;
        let uses = old as u8 % 128;
        let (rate, step) = (5 + (uses >> 4), u64::from(uses < 32));
        if CAN_BE_LIKELY && old % (1 << 24) < Four::LIKELY {
            let first = self.low((old >> 7) as u16, 12);
            if self.window >= first {
                row.0 = old - (old >> rate & kept) + step;
                self.narrow(first, self.range);
                return Some(0);
            }
        }
        // Twice the lower ends of the range for the first three values, one after the other
        let ends = (old & Four::UPPER_BITS) * (self.range >> 56) + Four::RESTS;
        let third = ends & TOP;
        let larger = (Four::MOST - old) >> rate & kept;
        if self.window < third {
            row.0 = old + larger + step;
            self.grow(third, self.window);
            return None;
        }
        let smaller = old >> rate & kept;
        let (first, second) = (ends << 34 & TOP, ends << 17 & TOP);
        let (is_first, is_second) = (self.window >= first, self.window >= second);
        let low = select(is_first, first, select(is_second, second, third));
        let high = select(is_first, self.range, select(is_second, first, second));
        let value = select(is_first, 0, select(is_second, 1, 2));
        row.0 = old - smaller + ((smaller + larger) & Four::BEFORE[value as usize]) + step;
        self.narrow(low, high);
        Some(value)
    }

    /// Reads a symbol with `N - 1` possible values.
    #[inline(always)]
    pub fn symbol<const N: usize>(&mut self, cdf: &mut [u16; N]) -> usize {
        // Most symbols have four values.
        if let Ok(cdf) = <&mut [u16; 5]>::try_from(&mut cdf[..]) {
            let mut row = Four::new(cdf);
            let symbol = self.of_four::<true>(&mut row);
            *cdf = row.row();
            return symbol.map_or(3, |symbol| symbol as usize);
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
                symbol.map_or(3, |symbol| symbol as usize)
            }
            _ => self.of_up_to_eight::<N>(cdf),
        }
    }

    /// Reads a symbol like [`of_some`](Self::of_some), but only if it has the first value. This is
    /// faster if that is likely, because the processor can guess it.
    #[inline(always)]
    pub fn is_first<const N: usize>(&mut self, cdf: &mut [u16; 9]) -> bool {
        let end = self.low(cdf[0], 4 * (N - 1));
        if self.window < end {
            return false;
        }
        self.range -= end;
        self.window -= end;
        if self.range < 1 << 63 {
            self.grow(self.range, self.window);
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
        let result = self.flag_with(u32::from(*part));
        *part = self.adapt_part(*part, result, 4 + (*uses >> 4));
        *uses += u16::from(*uses < 32);
        result
    }

    /// Reads a symbol with three possible values.
    #[inline(always)]
    fn of_three(&mut self, parts: [&mut u16; 2], uses: &mut u16) -> usize {
        let ends = [self.low(*parts[0], 8), self.low(*parts[1], 4)];
        let is_below = ends.map(|end| self.window < end);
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
        let range = (self.range >> 48) as u32;
        let ends = row.ends(range, const { &rests(N, 0) });
        let mut all = [0; 16];
        all[0] = range as u16;
        ends.store((&mut all[1..9]).try_into().expect("there are 8"));
        let mask = ends.not_above(self.value());
        let symbol = mask.bits(mask).trailing_zeros() as usize;
        if self.kept > 0 {
            row.adapt(mask, 5 + (uses >> 4)).store(parts);
            cdf[8] = uses + u16::from(uses < 32);
        }
        self.narrow_to(all[(symbol + 1) % 16], all[symbol % 16]);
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
        let (range, value) = ((self.range >> 48) as u32, self.value());
        let first = Parts::load(cdf[..8].try_into().expect("there are 8"));
        let second = Parts::load(cdf[start..start + 8].try_into().expect("there are 8"));
        let mut ends = [0; 32];
        ends[0] = range as u16;
        let first_ends = first.ends(range, const { &rests(N - 1, 0) });
        first_ends.store((&mut ends[1..9]).try_into().expect("there are 8"));
        let first_mask = first_ends.not_above(value);
        let rate = 5 + (uses >> 4);
        let symbol;
        if start > 0 {
            let rests = const { &rests(N - 1, (N - 1).saturating_sub(8)) };
            let second_ends = second.ends(range, rests);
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
        self.narrow_to(ends[(symbol + 1) % 32], ends[symbol % 32]);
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

    /// Reads a bit whose two values are equally likely.
    #[inline]
    pub fn bit(&mut self) -> bool {
        self.flag_with(1 << 14)
    }

    /// Reads a flag that is true with the probability `part` / 32768, without adapting anything.
    #[inline(always)]
    pub fn flag_with(&mut self, part: u32) -> bool {
        const REST: u64 = 4 << 48;
        // The next symbol waits for all of this. So both results are prepared while the product is
        // compared, in a way that needs few steps. The lower end of the range for `false` is
        // `half + REST`.
        let product = (self.range >> 56) * (u64::from(part & !63) << 41);
        let half = product & TOP;
        let result = (self.window | !TOP) < product + REST;
        let (range, window) = (self.range - REST, self.window.wrapping_sub(REST));
        let range = select(result, half + REST, range - half);
        self.grow(range, select(result, self.window, window.wrapping_sub(half)));
        result
    }

    /// Whether both values of a bit have equal parts of the range. After that, they do for all bits
    /// that follow, and the range stays the same.
    #[inline(always)]
    fn is_even(&self) -> bool {
        (self.range >> 48) as u8 == 8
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

/// Reads many bits at once.
///
/// As soon as both values of a bit have equal parts of the range, all bits that follow are the digits
/// of a single division: that of the window by the range.
pub(crate) struct Bits {
    /// The quotient. The first bit is the highest of its 48 bits.
    quotient: u64,
    /// The bits that were not used yet, from the highest one on
    next: u64,
    /// How many bits were known, and how many of them are left
    known: u32,
    left: u32,
}

impl Bits {
    /// Nothing is known yet.
    pub const NONE: Self = Bits { quotient: 0, next: 0, known: 0, left: 0 };

    /// The inverse of each range from 32776 to 65288 that is 8 more than a multiple of 256, in units
    /// of 2^-77, rounded up.
    const INVERSES: [u64; 128] = {
        let mut inverses = [0; 128];
        let mut i = 0;
        while i < 128 {
            inverses[i] = ((1 << 77) / (((128 + i as u128) << 8) + 8)) as u64 + 1;
            i += 1;
        }
        inverses
    };

    /// Reads a bit.
    #[inline(always)]
    pub fn bit(&mut self, symbols: &mut SymbolDecoder) -> bool {
        if self.left == 0 {
            self.finish(symbols);
            if !symbols.is_even() {
                return symbols.bit();
            }
            self.start(symbols);
        }
        self.left -= 1;
        let bit = self.next >> 63 > 0;
        self.next <<= 1;
        bit
    }

    /// Reads a number like [`SymbolDecoder::golomb`].
    #[inline(always)]
    pub fn golomb(&mut self, symbols: &mut SymbolDecoder) -> u32 {
        let length = self.next.leading_zeros();
        let count = 2 * length + 1;
        if count <= self.left && length < 20 {
            let number = (self.next >> (63 - 2 * length)) as u32 - 1;
            self.next <<= count;
            self.left -= count;
            return number;
        }
        self.finish(symbols);
        // Another function gets a copy, so that the original can stay in registers.
        let mut copy = symbols.clone();
        let number = copy.golomb();
        *symbols = copy;
        number
    }

    /// Divides the window by the range.
    #[inline(always)]
    fn start(&mut self, symbols: &SymbolDecoder) {
        let inverse = Self::INVERSES[(symbols.range >> 56) as usize % 128];
        // This is exact, because the window has only 61 bits without the lowest three.
        let product = u128::from(symbols.window >> 3) * u128::from(inverse);
        self.quotient = (product >> 74) as u64;
        // The window has the complement of the data.
        self.next = !self.quotient << 16;
        self.known = 47 - symbols.window.trailing_zeros();
        self.left = self.known;
    }

    /// Removes the bits that were used from the window.
    #[inline(always)]
    pub fn finish(&mut self, symbols: &mut SymbolDecoder) {
        let used = self.known - self.left;
        let product = (self.quotient & !(u64::MAX >> 16 >> used)) * (symbols.range >> 48);
        symbols.window = (symbols.window - product) << used;
        if symbols.window as u32 == 0 {
            symbols.refill();
        }
        *self = Self::NONE;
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
/// than a row. All are between 0 and 32768.
///
/// The lowest 7 bits count the uses. Three numbers with 16 bits follow, and each has an unused bit
/// above it. So their products with the upper half of the range have some room too, and the last
/// one ends at the highest bit, where the value is in the window.
#[derive(Clone, Copy, Default)]
pub(crate) struct Four(u64);

impl Four {
    /// The bits of the parts that count in products. The others are ignored.
    pub const UPPER_BITS: u64 = Self::each(1023 << 6);
    /// Twice what is kept of the range for the values after each one, where the products are.
    pub const RESTS: u64 = 24 << 13 | 16 << 30 | 8 << 47;
    /// The bits that the change of a part can have.
    pub const CHANGES: u64 = Self::each(1023);
    /// The largest number. The distance to it says how much larger the parts can get.
    pub const MOST: u64 = Self::each(1 << 15) + 127;
    /// If the number without the second and the third part is below this, then the first value is so
    /// likely that the processor should guess it.
    pub const LIKELY: u64 = 40 << 13;
    /// For each value, the bits of all parts before it.
    pub const BEFORE: [u64; 3] = [0, (1 << 24) - 1, (1 << 41) - 1];

    const fn each(number: u64) -> u64 {
        number << 7 | number << 24 | number << 41
    }

    #[inline(always)]
    pub fn new(&[a, b, c, _, uses]: &[u16; 5]) -> Self {
        debug_assert!([a, b, c].iter().all(|part| (1..1 << 15).contains(part)), "{a} {b} {c}");
        Four(u64::from(uses) | u64::from(a) << 7 | u64::from(b) << 24 | u64::from(c) << 41)
    }

    #[inline(always)]
    pub fn row(self) -> [u16; 5] {
        let part = |i: u32| (self.0 >> (7 + 17 * i)) as u16;
        [part(0), part(1), part(2), 0, (self.0 % 128) as u16]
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
        /// Makes the parts of a row. The largest and the smallest numbers are often among them.
        fn fill(parts: &mut [u16], random: &mut Random) {
            parts.fill_with(|| match random.below(8) {
                0 => 1 + random.below(40) as u16,
                1 => 32767 - random.below(40) as u16,
                _ => 1 + random.below(32767) as u16,
            });
            parts.sort_by_key(|&part| std::cmp::Reverse(part));
        }

        /// Reads a symbol with `N - 1` values in both ways.
        fn check<const N: usize>(
            (decoder, simple): (&mut SymbolDecoder, &mut Simple),
            random: &mut Random,
        ) -> usize {
            let mut cdf = [0; N];
            fill(&mut cdf[..N - 2], random);
            cdf[N - 1] = random.below(33) as u16;
            let mut other = cdf;
            let symbol = match N {
                3 => usize::from(decoder.flag((&mut cdf[..]).try_into().unwrap())),
                _ => decoder.symbol(&mut cdf),
            };
            assert_eq!(symbol, simple.symbol(&mut other));
            assert_eq!(cdf[..N - 1], other[..N - 1]);
            assert!(!simple.adapts || cdf[N - 1] == other[N - 1], "the number of uses");
            assert_eq!(decoder.value(), simple.value);
            assert_eq!(decoder.range, u64::from(simple.range) << 48);
            symbol
        }

        /// The same for `N` values in a row with room for eight.
        fn check_some<const N: usize>(
            (decoder, simple): (&mut SymbolDecoder, &mut Simple),
            random: &mut Random,
        ) -> usize {
            let mut cdf = [0; 9];
            fill(&mut cdf[..N - 1], random);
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
            assert_eq!(decoder.value(), simple.value);
            assert_eq!(decoder.range, u64::from(simple.range) << 48);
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

    /// Rows with four values are packed in a way that has no room for parts of 0 and 32768. They never
    /// get there, because each change is less than the distance.
    #[test]
    fn packed_parts_stay_between_the_limits() {
        for symbol in 0..4 {
            let mut row = [3 << 13, 2 << 13, 1 << 13, 0, 0];
            for _ in 0..3000 {
                assert_eq!(Four::new(&row).row(), row);
                adapt(&mut row, 4, symbol);
            }
            let limits = [0, 1, 2].map(|i| if i < symbol { 32640..32768 } else { 1..128 });
            assert!(limits.iter().zip(row).all(|(limits, part)| limits.contains(&part)), "{row:?}");
        }
    }
}
