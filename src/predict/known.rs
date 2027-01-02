//! Which samples around an area can be used to predict it.

use crate::block::TxSize;
use crate::header::FrameSize;
use std::ops::Range;

/// The parts of a superblock that are there already, so that others can be predicted from them.
///
/// Places are in units of 4 samples of a plane, unless a comment says something else.
#[derive(Clone)]
pub(crate) struct KnownParts {
    /// Where the superblock is, in units of 4 luma samples.
    pub superblock: (usize, usize),
    /// How much smaller the color planes are, as powers of two.
    shifts: (usize, usize),
    planes: [KnownPlane; 3],
}

/// The parts of a superblock that are there in one plane.
#[derive(Clone)]
pub(crate) struct KnownPlane {
    /// The first row and column of the superblock.
    superblock: (usize, usize),
    /// The first row and column of the tile.
    tile: (usize, usize),
    /// The last row and column of the frame plus one.
    end: (usize, usize),
    /// Whether all blocks of the superblock have others of the same tile above them and to their
    /// left, and the frame goes on for twice their size.
    is_inside: bool,
    /// How many rows of each column are known. They start with the one above the superblock. A part
    /// always comes after the ones above it, so there are no gaps. `FIRST` is the first column of
    /// the superblock.
    counts: [u8; COLUMNS],
}

/// There is one column to the left of the superblock. With some more, groups of 8 columns start at
/// a multiple of 8.
const FIRST: usize = 8;
/// A superblock has up to 32 columns. Any number is an index if only its lowest bits count.
const COLUMNS: usize = 64;

impl KnownParts {
    pub fn new(shifts: (usize, usize), size: &FrameSize) -> Self {
        let planes = [(0, 0), shifts, shifts].map(|(shift_x, shift_y)| KnownPlane {
            superblock: (0, 0),
            tile: (0, 0),
            end: (size.mi_rows >> shift_y, size.mi_cols >> shift_x),
            is_inside: false,
            counts: [0; COLUMNS],
        });
        KnownParts { superblock: (0, 0), shifts, planes }
    }

    /// Goes on with another superblock. The parts above and to the left of it are known if they
    /// are in the same tile. The ones below on the left are not. The size of the superblock and
    /// the place of the tile are in units of 4 luma samples.
    pub fn start(
        &mut self,
        superblock: (usize, usize),
        size: usize,
        (rows, columns): (&Range<usize>, &Range<usize>),
    ) {
        self.superblock = superblock;
        for (plane, known) in self.planes.iter_mut().enumerate() {
            let (shift_x, shift_y) = if plane > 0 { self.shifts } else { (0, 0) };
            known.superblock = (superblock.0 >> shift_y, superblock.1 >> shift_x);
            known.tile = (rows.start >> shift_y, columns.start >> shift_x);
            let height = ((rows.end - superblock.0) >> shift_y).min(size >> shift_y);
            // Blocks look at the first column behind the superblock too.
            let width = ((columns.end - superblock.1) >> shift_x).min((size >> shift_x) + 1);
            known.counts = [0; COLUMNS];
            known.counts[FIRST - 1] = 1 + height as u8;
            known.counts[FIRST..][..width].fill(1);
            let around = known.around(known.superblock, (size >> shift_x, size >> shift_y));
            known.is_inside = false;
            known.is_inside = known.surrounds(&around);
        }
    }

    #[inline(always)]
    pub fn plane(&self, plane: usize) -> &KnownPlane {
        &self.planes[plane]
    }

    /// The last row and column of a plane plus one, in samples.
    pub fn plane_end(&self, plane: usize) -> (usize, usize) {
        let (row, column) = self.planes[plane].end;
        (row * 4, column * 4)
    }

    /// Allows predicting others from an area. Its width is a power of two, and it lies at a multiple
    /// of that.
    #[inline(always)]
    pub fn mark(&mut self, plane: usize, place: (usize, usize), size: (usize, usize)) {
        self.planes[plane].set_count(place, size.0, size.1);
    }

    /// Takes back `mark`.
    pub fn unmark(&mut self, plane: usize, place: (usize, usize), (width, _): (usize, usize)) {
        self.planes[plane].set_count(place, width, 0);
    }

    /// Counts the samples that can be used above and to the left of an area. They start at its
    /// corner, and can go on up to twice its width and height, but not behind the frame. There are
    /// none if the areas next to it are not in the same tile.
    pub fn samples_around(
        &self,
        plane: usize,
        place: (usize, usize),
        size: TxSize,
    ) -> (usize, usize) {
        let known = &self.planes[plane];
        let around = known.around(place, (size.width4(), size.height4()));
        known.count_samples(place, size, around.goes_on(place, size))
    }
}

impl KnownPlane {
    /// What is known around a part of a block.
    #[inline(always)]
    pub fn around(&self, (row, column): (usize, usize), (width, height): (usize, usize)) -> Around {
        let first = FIRST + column - self.superblock.1;
        let count = |column: usize| usize::from(self.counts[column % COLUMNS]);
        Around {
            rows: row..row + height,
            columns: column..column + width,
            goes_on_above: count(first + width) > row - self.superblock.0,
            left_end: count(first - 1) + self.superblock.0 - 1,
        }
    }

    /// Sets how many rows are known in some columns: those above an area, and a part of the area.
    #[inline(always)]
    fn set_count(&mut self, (row, column): (usize, usize), width: usize, height: usize) {
        let first = (FIRST + column - self.superblock.1) % COLUMNS;
        let count = (1 + row - self.superblock.0 + height) as u8;
        // There are branches only for large areas, because processors cannot guess the width.
        let groups = self.counts.as_chunks_mut::<8>().0;
        if width >= 8 {
            groups[first / 8..][..width / 8].fill([count; 8]);
            return;
        }
        let inside = (u64::MAX >> (64 - 8 * width)) << (first % 8 * 8);
        let (group, new) = (&mut groups[first / 8], u64::from_le_bytes([count; 8]));
        *group = (u64::from_le_bytes(*group) & !inside | new & inside).to_le_bytes();
    }

    /// Counts the samples above and to the left of an area, as `KnownParts::samples_around` does.
    pub fn count_samples(
        &self,
        (row, column): (usize, usize),
        size: TxSize,
        (goes_on_above, goes_on_left): (bool, bool),
    ) -> (usize, usize) {
        let count = |is_there: bool, goes_on: bool, length: usize, rest: usize| {
            (length * usize::from(is_there) * (1 + usize::from(goes_on))).min(rest * 4)
        };
        (
            count(row > self.tile.0, goes_on_above, size.width(), self.end.1 - column),
            count(column > self.tile.1, goes_on_left, size.height(), self.end.0 - row),
        )
    }

    /// Whether the areas above and to the left of a part of a block can be used, and the frame goes
    /// on for twice its size.
    #[inline(always)]
    pub fn surrounds(&self, around: &Around) -> bool {
        self.is_inside || {
            let Around { rows, columns, .. } = around;
            let is_first = rows.start == self.tile.0 || columns.start == self.tile.1;
            let (height, width) = (rows.end - rows.start, columns.end - columns.start);
            !is_first && rows.end + height <= self.end.0 && columns.end + width <= self.end.1
        }
    }

    /// Whether the samples above an area belong to another row of superblocks.
    #[inline(always)]
    pub fn is_first_row(&self, row: usize) -> bool {
        row == self.superblock.0
    }
}

/// What is known around a part of a block that has up to 64x64 luma samples. The transforms in it
/// come row after row.
pub(crate) struct Around {
    pub rows: Range<usize>,
    pub columns: Range<usize>,
    /// Whether the samples above it go on to its right.
    goes_on_above: bool,
    /// Where the samples to the left of it end. This is the last row plus one.
    left_end: usize,
}

impl Around {
    /// Whether the samples above an area of it go on to the right of the area.
    #[inline(always)]
    pub fn goes_on_above(&self, (row, column): (usize, usize), size: TxSize) -> bool {
        let is_inside = column + size.width4() < self.columns.end;
        is_inside || self.goes_on_above && row == self.rows.start
    }

    /// Whether the samples to the left of an area of it go on below the area.
    #[inline(always)]
    pub fn goes_on_left(&self, (row, column): (usize, usize), size: TxSize) -> bool {
        column == self.columns.start && row + size.height4() < self.left_end
    }

    #[inline(always)]
    pub fn goes_on(&self, place: (usize, usize), size: TxSize) -> (bool, bool) {
        (self.goes_on_above(place, size), self.goes_on_left(place, size))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::tests::Random;

    /// The places of a superblock that are known, one by one.
    struct Places([[bool; 48]; 48]);

    impl Places {
        fn set(&mut self, (row, column): (usize, usize), (width, height): (usize, usize)) {
            self.0[row..row + height].iter_mut().for_each(|r| r[column..column + width].fill(true));
        }

        /// Whether the parts above an area go on to its right, and those on the left below it.
        fn around(
            &self,
            (row, column): (usize, usize),
            (width, height): (usize, usize),
        ) -> (bool, bool) {
            let goes_on_left = match column {
                0 => row + height < 16,
                _ => self.0[row + height][column - 1],
            };
            (row == 0 || self.0[row - 1][column + width], goes_on_left)
        }
    }

    /// Divides a square into parts in the order of blocks, and compares what is known for each.
    fn divide(
        known: &mut KnownParts,
        places: &mut Places,
        (row, column): (usize, usize),
        size: usize,
        random: &mut Random,
    ) {
        if size > 1 && random.below(3) > 0 {
            let half = size / 2;
            for (y, x) in [(0, 0), (0, half), (half, 0), (half, half)] {
                divide(known, places, (row + y, column + x), half, random);
            }
            return;
        }
        let parts: &[(usize, usize)] = match random.below(3) {
            0 if size > 1 => &[(0, 0), (size / 2, 0)],
            _ => &[(0, 0)],
        };
        for (y, _) in parts {
            let (place, area) = ((row + y, column), (size, size / parts.len()));
            let in_frame = |place: (usize, usize)| (place.0 + 16, place.1 + 32);
            let log2 = |length: usize| length.ilog2() as usize + 2;
            let transform = TxSize::from_log2(log2(area.0), log2(area.1));
            for again in [true, false] {
                let (right, below) = places.around(place, area);
                let (above, left) = known.samples_around(0, in_frame(place), transform);
                assert_eq!(above, area.0 * 4 * (1 + usize::from(right)), "{place:?} {area:?}");
                assert_eq!(left, area.1 * 4 * (1 + usize::from(below)), "{place:?} {area:?}");
                let around = known.plane(0).around(in_frame(place), area);
                assert!(known.plane(0).surrounds(&around));
                known.mark(0, in_frame(place), area);
                if again {
                    known.unmark(0, in_frame(place), area);
                    continue;
                }
                // The transforms in a block
                let (width, height) = (area.0.div_ceil(4), area.1.div_ceil(2));
                let size = TxSize::from_log2(log2(width), log2(height));
                for i in 0..area.0 / width * (area.1 / height) {
                    let (y, x) = (i / (area.0 / width) * height, i % (area.0 / width) * width);
                    let place = (place.0 + y, place.1 + x);
                    let goes_on = around.goes_on(in_frame(place), size);
                    assert_eq!(goes_on, places.around(place, (width, height)), "{place:?}");
                    places.set(place, (width, height));
                }
            }
        }
    }

    #[test]
    fn parts_become_known() {
        let random = &mut Random::new(1);
        for _ in 0..50 {
            let mut known = KnownParts::new((1, 1), &FrameSize::new(1000, 1000));
            known.start((16, 32), 16, (&(0..200), &(0..200)));
            divide(&mut known, &mut Places([[false; 48]; 48]), (0, 0), 16, random);
        }
    }
}
