//! The places of the levels of a transform, and what selects their costs.

use super::costs::count_kind;
use crate::block::TxSize;
use crate::tile::coefficients::{scan, Class};

/// The place of a level in the order of the scan.
#[derive(Clone, Copy)]
pub(super) struct Spot {
    /// The index of the coefficient. They are stored column after column.
    pub index: u16,
    /// Where the costs of its group of places start in `LevelTables::base`.
    pub base: u8,
    /// The same for `LevelTables::ranges`.
    pub range: u8,
    /// Which part of `LevelTables::last` is for the last level if it is here.
    pub last: u8,
    /// In this case, the number of levels is of this kind, see `count_kind`.
    pub count_kind: u8,
    /// Where the levels around the place are added up. These numbers grow towards the first
    /// coefficient: by 1 from one row to the one above, and by the height from one column to the one
    /// before. If only rows or columns are transformed, then there are lines of places with the same
    /// frequency. The numbers grow by 1 inside of a line, and by its length and one more from one
    /// line to the one before.
    pub sum: u16,
}

impl Spot {
    /// The context for the part of a level up to 3. `around` is what the levels around it add to
    /// that, which makes no difference for the first one of most transforms.
    #[inline(always)]
    pub fn context(&self, around: usize) -> usize {
        match usize::from(self.base / 16) {
            0 => 0,
            group => 5 * group - 4 + around,
        }
    }
}

/// The places of a transform.
#[derive(Clone, Copy)]
pub(super) struct Places {
    /// In the order of the scan.
    pub spots: &'static [Spot],
    /// For each coefficient, how many places there are up to the one of its level.
    pub counts: &'static [u16],
}

impl Places {
    #[inline(always)]
    pub fn new(size: TxSize, class: Class) -> Self {
        macro_rules! places {
            ($width:literal, $height:literal, $shape:literal) => {{
                // Larger transforms are always for both rows and columns.
                const CLASSES: usize = if $width > 16 || $height > 16 { 1 } else { 3 };
                static LISTS: [Lists<{ $width * $height }>; CLASSES] =
                    Lists::for_classes($width, $height, $shape);
                let Lists { spots, counts } = &LISTS[class as usize];
                Places { spots, counts }
            }};
        }
        match size {
            TxSize::T4x4 => places!(4, 4, 0),
            TxSize::T4x8 => places!(4, 8, -1),
            TxSize::T8x4 => places!(8, 4, 1),
            TxSize::T8x8 => places!(8, 8, 0),
            TxSize::T4x16 => places!(4, 16, -1),
            TxSize::T16x4 => places!(16, 4, 1),
            TxSize::T8x16 => places!(8, 16, -1),
            TxSize::T16x8 => places!(16, 8, 1),
            TxSize::T16x16 => places!(16, 16, 0),
            TxSize::T8x32 => places!(8, 32, -1),
            TxSize::T32x8 => places!(32, 8, 1),
            TxSize::T16x32 | TxSize::T16x64 => places!(16, 32, -1),
            TxSize::T32x16 | TxSize::T64x16 => places!(32, 16, 1),
            TxSize::T32x32 | TxSize::T64x64 => places!(32, 32, 0),
            TxSize::T32x64 => places!(32, 32, -1),
            TxSize::T64x32 => places!(32, 32, 1),
        }
    }
}

/// What `Places` refers to.
#[derive(Clone, Copy)]
struct Lists<const N: usize> {
    spots: [Spot; N],
    counts: [u16; N],
}

impl<const N: usize> Lists<N> {
    /// Makes the lists for the first classes. `shape` is for `scan`.
    const fn for_classes<const CLASSES: usize>(
        width: usize,
        height: usize,
        shape: i32,
    ) -> [Self; CLASSES] {
        let mut lists = [Self::new(width, height, shape, Class::Both); CLASSES];
        if CLASSES > 1 {
            lists[Class::Rows as usize] = Self::new(width, height, shape, Class::Rows);
            lists[Class::Columns as usize] = Self::new(width, height, shape, Class::Columns);
        }
        lists
    }

    const fn new(width: usize, height: usize, shape: i32, class: Class) -> Self {
        let scan: [u16; N] = scan(width, height, shape);
        let empty = Spot { index: 0, base: 0, range: 0, last: 0, count_kind: 0, sum: 0 };
        let mut lists = Lists { spots: [empty; N], counts: [0; N] };
        let mut i = 0;
        while i < N {
            let (index, sum, group, is_low);
            match class {
                Class::Both => {
                    let entry = scan[i] as usize;
                    index = entry & 1023;
                    sum = N - 1 - index;
                    // The contexts of the groups are 0, 1 to 5, 6 to 10 and so on.
                    group = (entry >> 10 & 31).div_ceil(5);
                    is_low = entry >> 15 == 0;
                }
                Class::Rows | Class::Columns => {
                    let is_rows = matches!(class, Class::Rows);
                    let (length, lines) = if is_rows { (height, width) } else { (width, height) };
                    let (line, place) = (i / length, i % length);
                    index = if is_rows { i } else { place * height + line };
                    sum = (lines - 1 - line) * (length + 1) + length - 1 - place;
                    group = 6 + if line < 2 { line } else { 2 };
                    is_low = line == 0;
                }
            }
            let is_first = i == 0;
            lists.spots[i] = Spot {
                index: index as u16,
                base: 16 * group as u8,
                range: if is_first { 0 } else { 7 * (2 - is_low as u8) },
                last: if is_first { 0 } else { 1 + (i > N / 8) as u8 + (i > N / 4) as u8 },
                count_kind: count_kind(i + 1) as u8,
                sum: sum as u16,
            };
            lists.counts[index] = i as u16 + 1;
            i += 1;
        }
        lists
    }
}
