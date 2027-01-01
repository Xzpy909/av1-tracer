//! The arithmetic encoder, which writes everything inside tiles.

use super::palette::Palette;
use crate::cdf::Cdfs;
use crate::symbol;
use crate::tile::split_probability;
use std::hint::select_unpredictable;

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

    /// Takes whether a square is split at the edge of the frame, where there is no other choice. The
    /// probability comes from those of all ways to split it, which do not adapt to this.
    #[inline]
    fn split_at_edge(&mut self, is_split: bool, cdf: &[u16], has_columns: bool) {
        self.flag_with(is_split, split_probability(cdf, has_columns));
    }

    /// Takes everything about the difference between a vector to another frame and its candidate,
    /// if this is possible. Otherwise its symbols have to come one after the other.
    #[inline(always)]
    fn vector(&mut self, _difference: [i32; 2]) -> bool {
        false
    }

    /// Takes the color of each sample in the part of a palette that is inside of the frame, except
    /// for the first one, if this is possible. Otherwise their symbols have to come one after the
    /// other.
    #[inline(always)]
    fn indices(&mut self, _: &Palette, _visible: (usize, usize), _: &[[u16; 9]; 5]) -> bool {
        false
    }

    /// Takes the place of something that is not known yet.
    #[inline(always)]
    fn leave_gap(&mut self, _: Gap) {}

    /// Takes a bit whose two values are equally likely.
    #[inline]
    fn bit(&mut self, value: bool) {
        self.flag_with(value, 1 << 14);
    }

    /// Takes the signs of all levels that are not zero.
    #[inline]
    fn signs(&mut self, levels: &[i32]) {
        for &level in levels.iter().filter(|&&level| level != 0) {
            self.bit(level < 0);
        }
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

/// Symbols that will be written when everything between them is known. The probabilities have
/// already adapted to them, so that there is little left to do.
#[derive(Default)]
pub(super) struct SymbolList {
    /// The parts of the range from the last value to this one with 9 bits, and to the one before with
    /// 10 bits, in units of 1 / `WHOLE`. The number of values after this one with 4 bits. There can
    /// also be a `Gap`.
    entries: Vec<u32>,
    /// The entries of all recordings, which have to come before those above. Each keeps its memory,
    /// because it takes long to get so much new one.
    recorded: Vec<Vec<u32>>,
}

/// The first value has no other one before it, so its part goes up to the whole range.
const WHOLE: u32 = 512;

/// Symbols with the places of their probabilities. When a superblock is decided, the ones that are
/// really used for it are not known yet, because they adapt to all superblocks before it.
#[derive(Default)]
pub(super) struct Recording {
    /// Where the probabilities start in memory.
    address: usize,
    /// The place of the row with 16 bits, the value with 4 bits, how many values follow the first
    /// one with 4, and how many more the row has room for with 4. There can also be an entry with
    /// one of the marks below, or a `Gap`.
    entries: Vec<u32>,
}

/// Marks what `split_at_edge` takes: the place of the row with 16 bits, its length with 4 bits, and
/// a bit for each of the others.
const SPLIT_AT_EDGE: u32 = 1 << 28;
/// Marks entries for `SymbolList`, which do not depend on probabilities that adapt.
const FINISHED: u32 = 1 << 29;

impl Recording {
    /// Gives everything that was recorded, and starts again. The next one will need about as much
    /// room.
    pub fn take(&mut self) -> Self {
        let entries = Vec::with_capacity(self.entries.len());
        std::mem::replace(self, Recording { address: 0, entries })
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn truncate(&mut self, length: usize) {
        self.entries.truncate(length);
    }

    /// Goes on with a superblock, whose symbols will come with these probabilities.
    pub fn start_superblock(&mut self, cdfs: &Cdfs) {
        self.address = cdfs.address();
        self.entries.push(Gap::Superblock.entry());
    }
}

impl SymbolSink for Recording {
    /// The probabilities adapt here too, so that the costs of the next superblock fit.
    #[inline(always)]
    fn symbol_of(&mut self, count: usize, value: usize, cdf: &mut [u16]) {
        let (place, unused) = (Cdfs::place(cdf, self.address), cdf.len() - 1 - count);
        debug_assert!(place < 1 << 16 && value < count && count <= 16 && unused < 16);
        self.entries.push((place | value << 16 | (count - 1) << 20 | unused << 24) as u32);
        adapt(cdf, count, value);
    }

    #[inline]
    fn flag_with(&mut self, value: bool, part: u32) {
        self.entries.push(SymbolList::flag_entry(value, part) | FINISHED);
    }

    #[inline]
    fn signs(&mut self, levels: &[i32]) {
        add_signs(&mut self.entries, levels, FINISHED);
    }

    fn split_at_edge(&mut self, is_split: bool, cdf: &[u16], has_columns: bool) {
        let place = Cdfs::place(cdf, self.address) as u32;
        let flags = u32::from(is_split) | u32::from(has_columns) << 1;
        self.entries.push(place | (cdf.len() as u32) << 16 | flags << 20 | SPLIT_AT_EDGE);
    }

    fn leave_gap(&mut self, gap: Gap) {
        self.entries.push(gap.entry());
    }
}

/// Adds entries for `SymbolList` with the signs of all levels that are not zero, and with a mark.
/// Processors cannot guess which ones these are, so this works without a branch.
#[inline(always)]
fn add_signs(entries: &mut Vec<u32>, levels: &[i32], mark: u32) {
    let [positive, negative] =
        [false, true].map(|value| SymbolList::flag_entry(value, 1 << 14) | mark);
    let mut end = entries.len();
    entries.resize(end + levels.len(), 0);
    for &level in levels {
        entries[end] = select_unpredictable(level < 0, negative, positive);
        end += usize::from(level != 0);
    }
    entries.truncate(end);
}

/// Something that is missing in a list of symbols.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Gap {
    /// What belongs to the start of a superblock.
    Superblock,
    /// The changes of the deblocking levels for a superblock.
    LevelChanges,
    /// The directional filter of a part of a superblock with 64x64 samples, which has this number.
    DirectionalFilter(u8),
}

impl Gap {
    /// The entries for gaps are the largest ones.
    const FIRST: u32 = 1 << 30;

    fn entry(self) -> u32 {
        Self::FIRST
            + match self {
                Gap::Superblock => 0,
                Gap::LevelChanges => 1,
                Gap::DirectionalFilter(part) => 2 + u32::from(part),
            }
    }

    fn from_entry(entry: u32) -> Option<Self> {
        Some(match entry.checked_sub(Self::FIRST)? {
            0 => Gap::Superblock,
            1 => Gap::LevelChanges,
            part => Gap::DirectionalFilter((part - 2) as u8),
        })
    }
}

impl SymbolList {
    /// Adds everything that was recorded. `cdfs` has all probabilities in the order of
    /// `Cdfs::to_list`.
    pub fn add_recording(&mut self, recording: Recording, cdfs: &mut [u16]) {
        assert!(self.entries.is_empty(), "nothing is listed in the other way");
        let mut entries = recording.entries;
        for place in &mut entries {
            let entry = *place;
            if entry >= FINISHED {
                *place = entry & !FINISHED;
                continue;
            }
            let part = |shift: u32, bits: u32| entry as usize >> shift & ((1 << bits) - 1);
            if entry >= SPLIT_AT_EDGE {
                let cdf = &cdfs[part(0, 16)..][..part(16, 4)];
                let probability = split_probability(cdf, part(21, 1) == 1);
                *place = Self::flag_entry(part(20, 1) == 1, probability);
                continue;
            }
            let (value, count) = (part(16, 4), part(20, 4) + 1);
            let cdf = &mut cdfs[part(0, 16)..][..count + part(24, 4) + 1];
            // The compiler makes faster code if it knows the number of values. These are most of
            // them.
            *place = match count {
                2 => Self::symbol_entry(2, value, cdf),
                3 => Self::symbol_entry(3, value, cdf),
                4 => Self::symbol_entry(4, value, cdf),
                _ => Self::symbol_entry(count, value, cdf),
            };
        }
        self.recorded.push(entries);
    }

    /// The entry for a symbol, to which the probabilities adapt.
    #[inline(always)]
    fn symbol_entry(count: usize, value: usize, cdf: &mut [u16]) -> u32 {
        debug_assert!(value < count, "{value} of {count}");
        let part = |value: usize| u32::from(cdf[value]) >> 6;
        // Processors cannot guess the value, so this has to work without a branch.
        let above = select_unpredictable(value == 0, WHOLE, part(value.saturating_sub(1)));
        let entry = Self::entry(part(value), above, count - 1 - value);
        adapt(cdf, count, value);
        entry
    }

    #[inline(always)]
    fn entry(low: u32, high: u32, rest: usize) -> u32 {
        debug_assert!(low < WHOLE && high <= WHOLE && rest < 16);
        low | high << 9 | (rest as u32) << 19
    }

    #[inline(always)]
    fn flag_entry(value: bool, part: u32) -> u32 {
        if value {
            Self::entry(0, part >> 6, 0)
        } else {
            Self::entry(part >> 6, WHOLE, 1)
        }
    }
}

impl SymbolSink for SymbolList {
    #[inline(always)]
    fn symbol_of(&mut self, count: usize, value: usize, cdf: &mut [u16]) {
        self.entries.push(Self::symbol_entry(count, value, cdf));
    }

    #[inline]
    fn flag_with(&mut self, value: bool, part: u32) {
        self.entries.push(Self::flag_entry(value, part));
    }

    #[inline]
    fn signs(&mut self, levels: &[i32]) {
        add_signs(&mut self.entries, levels, 0);
    }

    fn leave_gap(&mut self, gap: Gap) {
        self.entries.push(gap.entry());
    }
}

impl SymbolEncoder {
    /// Writes all symbols of a list. `fill` writes what belongs to the gaps.
    pub fn list(&mut self, list: &SymbolList, mut fill: impl FnMut(&mut Self, Gap)) {
        for entries in list.recorded.iter().chain([&list.entries]) {
            for &entry in entries {
                if let Some(gap) = Gap::from_entry(entry) {
                    fill(self, gap);
                    continue;
                }
                let (low, high) = (entry % WHOLE, entry >> 9 & 1023);
                let part = |part: u32| ((self.range >> 8) * part) >> 1;
                let rest = 4 * (entry >> 19);
                let high = select_unpredictable(high == WHOLE, self.range, part(high) + rest + 4);
                self.narrow(part(low) + rest, high);
            }
        }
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

/// Makes a symbol more likely after it was used, like the decoder does. That one is slower with
/// `adapt_four`, because it can often guess the symbol.
#[inline(always)]
fn adapt(cdf: &mut [u16], count: usize, value: usize) {
    if let (4, Ok(cdf)) = (count, <&mut [u16; 5]>::try_from(&mut *cdf)) {
        return adapt_four(cdf, value);
    }
    symbol::adapt(cdf, count, value);
}

/// Does the same for symbols with four values, which most of them have. All parts fit into one
/// number, so they change at the same time.
#[inline(always)]
fn adapt_four(cdf: &mut [u16; 5], value: usize) {
    /// The same number for each part.
    const fn all(part: u16) -> u64 {
        part as u64 * 0x0001_0001_0001_0001
    }

    let [a, b, c, d, uses] = *cdf;
    let parts = u64::from(a) | u64::from(b) << 16 | u64::from(c) << 32 | u64::from(d) << 48;
    let before = (1 << (16 * (value % 4))) - 1;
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
    use crate::symbol::SymbolDecoder;

    enum Step {
        Symbol(usize),
        SplitAtEdge(bool, bool),
        FlagWith(bool, u32),
        Signs([i32; 4]),
        Bits(u32, u32),
        Golomb(u32),
    }

    fn write(steps: &[Step], row: &mut [u16; 6], symbols: &mut impl SymbolSink) {
        for step in steps {
            match *step {
                Step::Symbol(value) => symbols.symbol(value, row),
                Step::SplitAtEdge(is_split, has_columns) => {
                    symbols.split_at_edge(is_split, row, has_columns);
                }
                Step::FlagWith(value, part) => symbols.flag_with(value, part),
                Step::Signs(levels) => symbols.signs(&levels),
                Step::Bits(value, count) => symbols.bits(value, count),
                Step::Golomb(value) => symbols.golomb(value),
            }
        }
    }

    /// Writes symbols and reads them again.
    fn check(steps: &[Step], cdf: [u16; 6]) -> Vec<u8> {
        let mut encoder = SymbolEncoder::new();
        write(steps, &mut cdf.clone(), &mut encoder);
        let bytes = encoder.finish();

        let mut list = SymbolList::default();
        write(steps, &mut cdf.clone(), &mut list);
        let mut encoder = SymbolEncoder::new();
        encoder.list(&list, |_, gap| panic!("there is no {gap:?}"));
        assert!(
            encoder.finish() == bytes,
            "it makes no difference if the symbols are listed first"
        );
        let recorded = record(|cdfs, recording| {
            cdfs.modes.filter_intra_mode = cdf;
            recording.start_superblock(cdfs);
            let start = cdfs.to_list();
            write(steps, &mut cdfs.modes.filter_intra_mode, recording);
            start
        });
        assert!(recorded[1..] == list.entries, "it can also be recorded before that");

        let mut decoder = SymbolDecoder::new(&bytes, true);
        let mut row = cdf;
        for (i, step) in steps.iter().enumerate() {
            match *step {
                Step::Symbol(value) => assert_eq!(decoder.symbol(&mut row), value, "step {i}"),
                Step::SplitAtEdge(is_split, has_columns) => {
                    let part = split_probability(&row, has_columns);
                    assert_eq!(decoder.flag_with(part), is_split, "step {i}");
                }
                Step::FlagWith(value, part) => {
                    assert_eq!(decoder.flag_with(part), value, "step {i}");
                }
                Step::Signs(levels) => {
                    for level in levels.into_iter().filter(|&level| level != 0) {
                        assert_eq!(decoder.bit(), level < 0, "step {i}");
                    }
                }
                Step::Bits(value, count) => assert_eq!(decoder.bits(count), value, "step {i}"),
                Step::Golomb(value) => assert_eq!(decoder.golomb(), value, "step {i}"),
            }
        }
        bytes
    }

    /// Lists symbols that get recorded first. The closure returns the probabilities before them.
    fn record(write: impl FnOnce(&mut Cdfs, &mut Recording) -> Vec<u16>) -> Vec<u32> {
        let (mut cdfs, mut recording) = (Cdfs::new(0), Recording::default());
        let mut start = write(&mut cdfs, &mut recording);
        let mut list = SymbolList::default();
        list.add_recording(recording.take(), &mut start);
        assert!(start == cdfs.to_list(), "the probabilities adapt in the same way");
        list.recorded.concat()
    }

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

    /// The rows for the colors of a palette have room for eight of them.
    #[test]
    fn rows_can_be_used_in_part() {
        let mut random = Random::new(2);
        let symbols: Vec<_> = (0..500)
            .map(|i| 2 + i % 7)
            .map(|count| (count, random.below(count), random.below(5)))
            .collect();
        let write = |cdfs: &mut Cdfs, sink: &mut dyn FnMut(usize, usize, &mut [u16])| {
            for &(count, value, context) in &symbols {
                sink(count, value, &mut cdfs.modes.palette_y_color[count - 2][context]);
            }
        };
        let mut list = SymbolList::default();
        write(&mut Cdfs::new(0), &mut |count, value, row| list.symbol_of(count, value, row));
        let recorded = record(|cdfs, recording| {
            recording.start_superblock(cdfs);
            let start = cdfs.to_list();
            write(cdfs, &mut |count, value, row| recording.symbol_of(count, value, row));
            start
        });
        assert!(recorded[1..] == list.entries);
    }

    #[test]
    fn everything_can_be_read_again() {
        let mut random = Random::new(1);
        for length in (0..60).chain([1000, 20_000]) {
            let steps: Vec<Step> = (0..length)
                .map(|_| match random.below(6) {
                    0 => Step::Symbol(random.below(5)),
                    4 => Step::SplitAtEdge(random.below(2) == 1, random.below(2) == 1),
                    1 => Step::FlagWith(random.below(2) == 1, 64 * (1 + random.below(511) as u32)),
                    5 => Step::Signs([0; 4].map(|_| random.below(5) as i32 - 2)),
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

    /// The first gap gets a symbol whose probabilities are only known when the list is complete.
    #[test]
    fn gaps_in_a_list() {
        let cdf = [26_000, 19_000, 9000, 700, 0, 0];
        let mut list = SymbolList::default();
        list.leave_gap(Gap::Superblock);
        list.symbol(2, &mut cdf.clone());
        list.leave_gap(Gap::DirectionalFilter(3));
        list.leave_gap(Gap::LevelChanges);
        list.symbol(3, &mut cdf.clone());

        let mut encoder = SymbolEncoder::new();
        encoder.list(&list, |encoder, gap| match gap {
            Gap::Superblock => encoder.symbol(4, &mut cdf.clone()),
            Gap::DirectionalFilter(_) => encoder.bits(5, 3),
            Gap::LevelChanges => encoder.bits(1, 2),
        });
        let bytes = encoder.finish();
        let mut decoder = SymbolDecoder::new(&bytes, true);
        assert_eq!(decoder.symbol(&mut cdf.clone()), 4);
        assert_eq!(decoder.symbol(&mut cdf.clone()), 2);
        assert_eq!(decoder.bits(3), 5);
        assert_eq!(decoder.bits(2), 1);
        assert_eq!(decoder.symbol(&mut cdf.clone()), 3);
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
