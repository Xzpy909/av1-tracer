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
#[derive(Clone, Default)]
pub(crate) struct KnownPlane {
    /// The first row and column of the superblock.
    superblock: (usize, usize),
    /// The first row and column of the tile.
    tile: (usize, usize),
    /// The last row and column of the frame plus one.
    end: (usize, usize),
    /// How many rows of each column are known. They start with the one above the superblock. A part
    /// always comes after the ones above it, so there are no gaps. `FIRST` is the first column of
    /// the superblock. A number has the counts of 8 columns, and the first one takes its lowest
    /// bits.
    counts: [u64; COLUMNS / 8],
}

/// There is one column to the left of the superblock. With some more, groups of 8 columns start at
/// a multiple of 8.
const FIRST: usize = 8;
const COLUMNS: usize = FIRST + 32 + 8;

impl KnownParts {
    pub fn new(shifts: (usize, usize), size: &FrameSize) -> Self {
        let mut planes: [KnownPlane; 3] = Default::default();
        for (plane, known) in planes.iter_mut().enumerate() {
            let (shift_x, shift_y) = if plane > 0 { shifts } else { (0, 0) };
            known.end = (size.mi_rows >> shift_y, size.mi_cols >> shift_x);
        }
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
            let height = (rows.end - superblock.0) >> shift_y;
            let width = (columns.end - superblock.1) >> shift_x;
            let mut counts = [0u8; COLUMNS];
            counts[FIRST - 1] = 1 + height.min(size >> shift_y) as u8;
            counts[FIRST..].iter_mut().take(width).for_each(|count| *count = 1);
            for (group, counts) in known.counts.iter_mut().zip(counts.as_chunks().0) {
                *group = u64::from_le_bytes(*counts);
            }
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
        (have_above, have_left): (bool, bool),
    ) -> (usize, usize) {
        let known = &self.planes[plane];
        let count = |is_there: bool, is_longer: bool, length: usize, rest: usize| {
            (length * usize::from(is_there) * (1 + usize::from(is_longer))).min(rest)
        };
        let (end_y, end_x) = self.plane_end(plane);
        (
            count(have_above, known.goes_on_above(place, size), size.width(), end_x - place.1 * 4),
            count(have_left, known.goes_on_left(place, size), size.height(), end_y - place.0 * 4),
        )
    }
}

impl KnownPlane {
    /// Sets how many rows are known in some columns: those above an area, and a part of the area.
    #[inline(always)]
    fn set_count(&mut self, (row, column): (usize, usize), width: usize, height: usize) {
        let first = FIRST + column - self.superblock.1;
        let count = 1 + row - self.superblock.0 + height;
        let new = count as u64 * u64::from_ne_bytes([1; 8]);
        if width >= 8 {
            self.counts[first / 8..][..width / 8].fill(new);
            return;
        }
        let inside = (u64::MAX >> (64 - 8 * width)) << (first % 8 * 8);
        let counts = &mut self.counts[first / 8];
        *counts = *counts & !inside | new & inside;
    }

    #[inline(always)]
    fn count(&self, column: usize) -> usize {
        usize::from((self.counts[column / 8] >> (column % 8 * 8)) as u8)
    }

    /// Whether the samples above an area go on to its right.
    #[inline(always)]
    pub fn goes_on_above(&self, (row, column): (usize, usize), size: TxSize) -> bool {
        self.count(FIRST + column - self.superblock.1 + size.width4()) > row - self.superblock.0
    }

    /// Whether the samples to the left of an area go on below it.
    #[inline(always)]
    pub fn goes_on_left(&self, (row, column): (usize, usize), size: TxSize) -> bool {
        let end = row - self.superblock.0 + size.height4();
        self.count(FIRST + column - self.superblock.1 - 1) > end + 1
    }

    /// Whether the areas above and to the left of an area can be used, and the frame goes on for
    /// twice its size.
    #[inline(always)]
    pub fn surrounds(&self, (row, column): (usize, usize), size: TxSize) -> bool {
        let is_first = row == self.tile.0 || column == self.tile.1;
        let (end_y, end_x) = (row + 2 * size.height4(), column + 2 * size.width4());
        !is_first && end_y <= self.end.0 && end_x <= self.end.1
    }

    /// Whether an area is in the first row of the superblock.
    #[inline(always)]
    pub fn is_first_row(&self, row: usize) -> bool {
        row == self.superblock.0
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
            let log2 = |length: usize| length.ilog2() as usize + 2;
            let transform = TxSize::from_log2(log2(area.0), log2(area.1));
            for again in [true, false] {
                let (above, left) = known.samples_around(0, place, transform, (true, true));
                let right = place.0 == 0 || places.0[place.0 - 1][place.1 + area.0];
                let below = match place.1 {
                    0 => place.0 + area.1 < 16,
                    _ => places.0[place.0 + area.1][place.1 - 1],
                };
                assert_eq!(above, area.0 * 4 * (1 + usize::from(right)), "{place:?} {area:?}");
                assert_eq!(left, area.1 * 4 * (1 + usize::from(below)), "{place:?} {area:?}");
                known.mark(0, place, area);
                if again {
                    known.unmark(0, place, area);
                }
            }
            places.set(place, area);
        }
    }

    #[test]
    fn parts_become_known() {
        let random = &mut Random::new(1);
        for _ in 0..50 {
            let mut known = KnownParts::new((1, 1), &FrameSize::new(1000, 1000));
            known.start((0, 0), 16, (&(0..200), &(0..200)));
            divide(&mut known, &mut Places([[false; 48]; 48]), (0, 0), 16, random);
        }
    }
}
