//! Reading the levels of transform coefficients, which are their sizes without the signs. In images
//! and videos of high quality, nothing else takes as much time.

#[cfg(target_arch = "x86_64")]
mod x86;

use super::coefficients::{scan, Class};
use crate::block::TxSize;
use crate::cdf::CoeffCdfs;
use crate::symbol::{Four, SymbolDecoder};

/// The place of a coefficient, for transforms in both directions.
#[derive(Clone, Copy)]
#[repr(C)]
pub(super) struct Place {
    /// Where it is in [`Levels`].
    position: u16,
    /// This is how near it is to the first coefficient. The levels around it are added to this, and
    /// then the upper byte is an index for [`BASE_ROWS`], and the lower byte one for
    /// [`ABOVE_ROWS`].
    sum: u16,
}

impl Place {
    /// The column and the row
    #[inline(always)]
    pub fn split(self) -> (usize, usize) {
        let position = usize::from(self.position) % 2048;
        (position / STRIDE, position % STRIDE)
    }
}

/// The places of a transform, in the order in which coefficients are counted. They are read in the
/// opposite order.
const fn places<const N: usize>(width: usize, height: usize, shape: i32) -> [Place; N] {
    let order: [u16; N] = scan(width, height, shape);
    let mut places = [Place { position: 0, sum: 0 }; N];
    let mut i = 0;
    while i < N {
        let entry = order[i] as usize;
        let (x, y) = (entry % 1024 / height, entry % 1024 % height);
        let base = (entry >> 10) % 32;
        let above = if i == 0 { 0 } else { 1 + (x > 1 || y > 1) as usize };
        let position = (x * STRIDE + y) as u16;
        places[i] = Place { position, sum: (base.div_ceil(5) << 12 | above << 6) as u16 };
        i += 1;
    }
    places
}

static PLACES_4X4: [Place; 16] = places(4, 4, 0);
static PLACES_4X8: [Place; 32] = places(4, 8, -1);
static PLACES_8X4: [Place; 32] = places(8, 4, 1);
static PLACES_8X8: [Place; 64] = places(8, 8, 0);
static PLACES_4X16: [Place; 64] = places(4, 16, -1);
static PLACES_16X4: [Place; 64] = places(16, 4, 1);
static PLACES_8X16: [Place; 128] = places(8, 16, -1);
static PLACES_16X8: [Place; 128] = places(16, 8, 1);
static PLACES_16X16: [Place; 256] = places(16, 16, 0);
static PLACES_8X32: [Place; 256] = places(8, 32, -1);
static PLACES_32X8: [Place; 256] = places(32, 8, 1);
static PLACES_16X32: [Place; 512] = places(16, 32, -1);
static PLACES_32X16: [Place; 512] = places(32, 16, 1);
static PLACES_32X32: [Place; 1024] = places(32, 32, 0);
static PLACES_32X64: [Place; 1024] = places(32, 32, -1);
static PLACES_64X32: [Place; 1024] = places(32, 32, 1);

pub(super) fn places_for(size: TxSize) -> &'static [Place] {
    match size {
        TxSize::T4x4 => &PLACES_4X4,
        TxSize::T4x8 => &PLACES_4X8,
        TxSize::T8x4 => &PLACES_8X4,
        TxSize::T8x8 => &PLACES_8X8,
        TxSize::T4x16 => &PLACES_4X16,
        TxSize::T16x4 => &PLACES_16X4,
        TxSize::T8x16 => &PLACES_8X16,
        TxSize::T16x8 => &PLACES_16X8,
        TxSize::T16x16 => &PLACES_16X16,
        TxSize::T8x32 => &PLACES_8X32,
        TxSize::T32x8 => &PLACES_32X8,
        TxSize::T16x32 | TxSize::T16x64 => &PLACES_16X32,
        TxSize::T32x16 | TxSize::T64x16 => &PLACES_32X16,
        TxSize::T32x32 | TxSize::T64x64 => &PLACES_32X32,
        TxSize::T32x64 => &PLACES_32X64,
        TxSize::T64x32 => &PLACES_64X32,
    }
}

/// The row of probabilities for the part of a level up to 3, see [`Place`]. The lower 4 bits of the
/// index are the sum of five levels up to 3.
static BASE_ROWS: [u8; 128] = {
    let mut rows = [0; 128];
    let mut i = 0;
    // The first coefficient always has the first row.
    while i < 5 * 16 {
        let half = (i % 16_usize).div_ceil(2);
        rows[16 + i] = (1 + 5 * (i / 16) + if half < 4 { half } else { 4 }) as u8;
        i += 1;
    }
    rows
};

/// The row for the part above 3. The lower 6 bits of the index are the sum of three levels up to 15.
static ABOVE_ROWS: [u8; 256] = {
    let mut rows = [0; 256];
    let mut i = 0;
    while i < 3 * 64 {
        let half = (i % 64_usize).div_ceil(2);
        rows[i] = (ABOVE + 7 * (i / 64) + if half < 6 { half } else { 6 }) as u8;
        i += 1;
    }
    rows
};

/// Columns are this far apart in [`Levels`]. This is more than needed, but a power of two makes it
/// easy to tell the column and the row of a position.
pub(super) const STRIDE: usize = 64;

/// Room for the levels of 32x32 coefficients, with a border so that neighbors can be looked up
/// without checks.
#[repr(C)]
pub(super) struct Levels {
    /// The lower byte of an entry is the level, up to 15. The upper byte is the level up to 3.
    pub levels: [u16; 36 * STRIDE],
    /// The positions of those that are not zero, beginning with the last one.
    pub found: [u16; 1024],
    /// The same levels with their signs, see [`Scaling::pack`](super::scaling::Scaling::pack), but
    /// beginning with the first one.
    pub signed: [u32; 1024],
    /// The factors for their steps.
    pub factors: [u8; 1024],
}

impl Default for Levels {
    fn default() -> Self {
        Levels { levels: [0; 36 * STRIDE], found: [0; 1024], signed: [0; 1024], factors: [0; 1024] }
    }
}

/// The probabilities of the levels of a transform. The first 42 rows are for the part of a level up
/// to 3, and the next 21 for the part above it.
pub(super) type LevelRows = [Four; 64];

/// Where the rows for the part of a level above 3 start.
pub(super) const ABOVE: usize = 42;

/// The probabilities of all levels, by the size of the transform and for luma and chroma. Those for
/// the part above 3 are the same for the two largest sizes. They are in the place for the size
/// that was used last.
pub(super) struct AllLevelRows {
    rows: [[LevelRows; 2]; 5],
    /// For luma and chroma, which of the two sizes has them.
    last: [usize; 2],
}

impl AllLevelRows {
    pub fn new(cdfs: &CoeffCdfs) -> Self {
        let mut rows = [[[Four::default(); 64]; 2]; 5];
        for (size, rows) in rows.iter_mut().enumerate() {
            for (plane, rows) in rows.iter_mut().enumerate() {
                let (base, above) = rows.split_at_mut(ABOVE);
                let from = &cdfs.coeff_base[size][plane];
                base.iter_mut().zip(from).for_each(|(row, from)| *row = Four::new(from));
                let from = &cdfs.coeff_br[size.min(3)][plane];
                above.iter_mut().zip(from).for_each(|(row, from)| *row = Four::new(from));
            }
        }
        AllLevelRows { rows, last: [3; 2] }
    }

    /// Copies the probabilities to where the others are.
    pub fn store(&mut self, cdfs: &mut CoeffCdfs) {
        for plane in 0..2 {
            self.get(3, plane);
        }
        for (size, rows) in self.rows.iter().enumerate() {
            for (plane, rows) in rows.iter().enumerate() {
                let (base, above) = rows.split_at(ABOVE);
                let to = &mut cdfs.coeff_base[size][plane];
                to.iter_mut().zip(base).for_each(|(to, row)| *to = row.row());
                let to = &mut cdfs.coeff_br[size][plane];
                to.iter_mut().zip(above).for_each(|(to, row)| *to = row.row());
            }
        }
    }

    #[inline(always)]
    pub fn get(&mut self, size: usize, plane: usize) -> &mut LevelRows {
        if size >= 3 && size != self.last[plane] {
            let (all, last) = self.rows.split_at_mut(4);
            let (a, b) = (&mut all[3][plane][ABOVE..], &mut last[0][plane][ABOVE..]);
            let (from, to) = if size == 3 { (b, a) } else { (a, b) };
            to.copy_from_slice(from);
            self.last[plane] = size;
        }
        &mut self.rows[size][plane]
    }
}

/// What has to be known to read the levels of a block.
pub(super) struct LevelReader<'a, 'b> {
    pub symbols: &'a mut SymbolDecoder<'b>,
    pub rows: &'a mut LevelRows,
    pub levels: &'a mut Levels,
    /// How many levels were found that are not zero.
    pub count: usize,
}

impl LevelReader<'_, '_> {
    /// Reads the levels of all coefficients before the last one. `places` are the positions of
    /// these coefficients for transforms in both directions. For others only their number is used.
    #[inline]
    pub fn read(&mut self, class: Class, places: &[Place], log2: (usize, usize)) {
        if class != Class::Both {
            return self.read_lines(class, places.len(), log2);
        }
        #[cfg(target_arch = "x86_64")]
        if x86::read(self, places) {
            return;
        }
        self.read_diagonals(places);
    }

    /// Reads the levels of a transform in both directions.
    #[inline(never)]
    fn read_diagonals(&mut self, places: &[Place]) {
        // The compiler keeps this copy in registers.
        let mut symbols = self.symbols.clone();
        let mut count = self.count;
        let Levels { levels, found, .. } = &mut *self.levels;
        for &Place { position, sum } in places.iter().rev() {
            let place = usize::from(position) % 2048;
            let level = |down: usize, right: usize| levels[place + right * STRIDE + down];
            let near = sum + level(0, 1) + level(1, 0) + level(1, 1);
            let all = near + level(0, 2) + level(2, 0);
            let row = BASE_ROWS[usize::from(all >> 8) % 128];
            let value = symbols.of_four::<true>(&mut self.rows[usize::from(row % 64)]);
            // If the level is zero, the next one replaces it, which is faster than an `if`.
            found[count % 1024] = place as u16;
            levels[place] = match value {
                Some(value) => {
                    count += usize::from(value > 0);
                    0x101 * value as u16
                }
                None => {
                    count += 1;
                    let row = ABOVE_ROWS[usize::from(near % 256)];
                    0x303 + read_above(&mut symbols, &mut self.rows[usize::from(row % 64)])
                }
            };
        }
        (*self.symbols, self.count) = (symbols, count);
    }

    /// Reads the `count` levels of a transform that has only rows or only columns. They are in lines:
    /// one for each frequency, from the lowest to the highest one.
    #[inline(never)]
    fn read_lines(
        &mut self,
        class: Class,
        count: usize,
        (width_log2, height_log2): (usize, usize),
    ) {
        let mut symbols = self.symbols.clone();
        let levels = &mut *self.levels;
        for i in (0..count).rev() {
            // The distances from a level to the next one in its line, and to the next line
            let (log2, next, far) = match class {
                Class::Columns => (width_log2, STRIDE, 1),
                _ => (height_log2, 1, STRIDE),
            };
            let (line, index) = (i >> log2, i & ((1 << log2) - 1));
            let place = (line * far + index * next) % 2048;
            let level = |distance: usize| levels.levels[place + distance];
            let near = level(next) + level(far) + level(2 * far);
            let all = near + level(3 * far) + level(4 * far);
            let row = 26 + 5 * line.min(2) + usize::from(all >> 8).div_ceil(2).min(4);
            let level = match symbols.of_four::<true>(&mut self.rows[row % 64]) {
                Some(value) => 0x101 * value as u16,
                None => {
                    let first = match (i, line) {
                        (0, _) => 0,
                        (_, 0) => 7,
                        _ => 14,
                    };
                    let row = ABOVE + first + usize::from(near % 256).div_ceil(2).min(6);
                    0x303 + read_above(&mut symbols, &mut self.rows[row])
                }
            };
            levels.levels[place] = level;
            levels.found[self.count % 1024] = place as u16;
            self.count += usize::from(level > 0);
        }
        *self.symbols = symbols;
    }
}

/// Reads by how much a level is above 3, up to 12.
#[inline(always)]
pub(super) fn read_above(symbols: &mut SymbolDecoder, row: &mut Four) -> u16 {
    let mut total = 0;
    for _ in 0..4 {
        match symbols.of_four::<false>(row) {
            Some(value) => return total + value as u16,
            None => total += 3,
        }
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::tests::Random;
    use crate::simd::with_each_level;

    /// What is known after reading: the levels, where they are not zero, the probabilities, and the
    /// bits that follow.
    struct Result {
        levels: Vec<(usize, usize, u16)>,
        rows: Vec<[u16; 5]>,
        range: u64,
        next: u32,
    }

    /// Reads one level after the other, as the specification describes it. `last` is the last one.
    fn read_simply(
        symbols: &mut SymbolDecoder,
        mut rows: Vec<[u16; 5]>,
        class: Class,
        (width, height): (usize, usize),
        places: &[(usize, usize)],
        last: (usize, usize, u16),
    ) -> Result {
        // The levels around one that count for both parts, and those that only count for the first
        let (near, far) = match class {
            Class::Both => ([(0, 1), (1, 0), (1, 1)], [(0, 2), (2, 0)]),
            Class::Rows => ([(0, 1), (1, 0), (2, 0)], [(3, 0), (4, 0)]),
            Class::Columns => ([(1, 0), (0, 1), (0, 2)], [(0, 3), (0, 4)]),
        };
        let mut levels = vec![last];
        let mut all = vec![[0; 40]; 40];
        all[last.0][last.1] = last.2;
        for &(x, y) in places.iter().rev() {
            let sum = |places: &[(usize, usize)], most: u16| -> usize {
                places.iter().map(|&(a, b)| usize::from(all[x + a][y + b].min(most))).sum()
            };
            let all_near = (sum(&near, 3) + sum(&far, 3)).div_ceil(2).min(4);
            let row = match class {
                Class::Rows => 26 + 5 * x.min(2) + all_near,
                Class::Columns => 26 + 5 * y.min(2) + all_near,
                Class::Both if x + y == 0 => 0,
                Class::Both if width == height && x + y < 2 => 1 + all_near,
                Class::Both if width < height && y < 2 => 11 + all_near,
                Class::Both if width > height && x < 2 => 16 + all_near,
                Class::Both => all_near + if x + y < 4 { 6 } else { 21 },
            };
            let mut level = symbols.symbol(&mut rows[row]) as u16;
            if level == 3 {
                let is_near = match class {
                    Class::Both => x < 2 && y < 2,
                    Class::Rows => x == 0,
                    Class::Columns => y == 0,
                };
                let first = if x + y == 0 {
                    0
                } else if is_near {
                    7
                } else {
                    14
                };
                let row = ABOVE + first + sum(&near, 15).div_ceil(2).min(6);
                for _ in 0..4 {
                    let more = symbols.symbol(&mut rows[row]) as u16;
                    level += more;
                    if more < 3 {
                        break;
                    }
                }
            }
            all[x][y] = level;
            if level > 0 {
                levels.push((x, y, level));
            }
        }
        Result { levels, rows, range: symbols.range, next: symbols.clone().bits(20) }
    }

    /// Every way to read levels gives the same as the simple one.
    #[test]
    fn levels_match_simple_way() {
        let mut random = Random::new(3);
        let sizes = [
            TxSize::T4x4,
            TxSize::T8x8,
            TxSize::T16x16,
            TxSize::T32x32,
            TxSize::T64x64,
            TxSize::T4x8,
            TxSize::T8x4,
            TxSize::T8x16,
            TxSize::T16x8,
            TxSize::T16x32,
            TxSize::T32x16,
            TxSize::T32x64,
            TxSize::T64x32,
            TxSize::T4x16,
            TxSize::T16x4,
            TxSize::T8x32,
            TxSize::T32x8,
            TxSize::T16x64,
            TxSize::T64x16,
        ];
        let mut found = [0; 16];
        for i in 0..3000 {
            let size = sizes[i % sizes.len()];
            let (width, height) = (size.width().min(32), size.height().min(32));
            let class = match random.below(4) {
                0 if width.max(height) < 32 => Class::Rows,
                1 if width.max(height) < 32 => Class::Columns,
                _ => Class::Both,
            };
            let limit = 1 << random.below(11);
            let count = 1 + random.below((width * height - 1).min(limit));
            let place = |i: usize| match class {
                Class::Both => places_for(size)[i].split(),
                Class::Rows => (i / height, i % height),
                Class::Columns => (i % width, i / width),
            };
            let places: Vec<_> = (0..count).map(place).collect();
            let (x, y) = place(count);
            let last = (x, y, 1 + random.below(15) as u16);

            // With small bytes, zeros or large levels are much more likely. Some symbols are behind
            // the end of the data.
            let limit = [256, 256, 20, 2][random.below(4)];
            let length = [0, 1, 7, 8, 9, 20, 300, 2000][random.below(8)];
            let data: Vec<u8> = (0..length).map(|_| random.below(limit) as u8).collect();
            let adapts = random.below(4) > 0;
            let mut row = || {
                let mut parts = [(); 3].map(|_| match random.below(6) {
                    0 => 1 + random.below(40) as u16,
                    1 => 32767 - random.below(40) as u16,
                    _ => 1 + random.below(32767) as u16,
                });
                parts.sort_by_key(|&part| std::cmp::Reverse(part));
                [parts[0], parts[1], parts[2], 0, random.below(33) as u16]
            };
            let rows: Vec<[u16; 5]> = (0..64).map(|_| row()).collect();

            let mut symbols = SymbolDecoder::new(&data, adapts);
            // Only the lowest 32 frequencies of larger sizes have coefficients, but the shape counts.
            let area = (size.width(), size.height());
            let expected = read_simply(&mut symbols, rows.clone(), class, area, &places, last);
            expected.levels.iter().for_each(|&(_, _, level)| found[usize::from(level)] += 1);

            let mut levels = Box::<Levels>::default();
            let mut check = |name: &str, read: &dyn Fn(&mut LevelReader)| {
                let mut symbols = SymbolDecoder::new(&data, adapts);
                let mut packed = [Four::default(); 64];
                packed.iter_mut().zip(&rows).for_each(|(packed, row)| *packed = Four::new(row));
                levels.levels[x * STRIDE + y] = last.2.min(3) << 8 | last.2;
                levels.found[0] = (x * STRIDE + y) as u16;
                let (symbols_now, rows, levels) = (&mut symbols, &mut packed, &mut *levels);
                let mut reader = LevelReader { symbols: symbols_now, rows, levels, count: 1 };
                read(&mut reader);
                let count = reader.count;
                let found = levels.found[..count].iter().map(|&place| {
                    let level = std::mem::take(&mut levels.levels[usize::from(place)]);
                    assert_eq!(level >> 8, (level & 255).min(3));
                    (usize::from(place) / STRIDE, usize::from(place) % STRIDE, level & 255)
                });
                let result = Result {
                    levels: found.collect(),
                    rows: packed.iter().map(|row| row.row()).collect(),
                    range: symbols.range,
                    next: symbols.bits(20),
                };
                assert!(levels.levels.iter().all(|&level| level == 0), "no other levels");
                let text = format!("{name}, {class:?}, {size:?}, {length} bytes");
                assert_eq!(result.levels, expected.levels, "{text}");
                assert_eq!(result.rows, expected.rows, "{text}");
                assert_eq!((result.range, result.next), (expected.range, expected.next), "{text}");
            };
            let places = &places_for(size)[..count];
            let log2 = (size.width_log2().min(5), size.height_log2().min(5));
            with_each_level(|| check("the best way", &|reader| reader.read(class, places, log2)));
            if class == Class::Both {
                check("the way without assembly", &|reader| reader.read_diagonals(places));
            }
        }
        assert!(found[1..].iter().all(|&count| count > 100), "{found:?}");
    }
}
