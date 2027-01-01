//! Which samples around an area can be used to predict it.

use crate::block::TxSize;
use crate::header::FrameSize;

/// The parts of a superblock that are there already, so that others can be predicted from them.
///
/// Places are in units of 4 samples of a plane, unless a comment says something else.
#[derive(Clone)]
pub(crate) struct KnownParts {
    /// Where the superblock is, in units of 4 luma samples.
    pub superblock: (usize, usize),
    /// How much smaller the color planes are, as powers of two.
    shifts: (usize, usize),
    /// The last row and column of the frame plus one, in units of 4 luma samples.
    frame_end: (usize, usize),
    /// For each plane, how many rows of each column are known. They start with the one above the
    /// superblock. A part always comes after the ones above it, so there are no gaps. `FIRST` is
    /// the first column of the superblock.
    counts: [[u8; FIRST + 32 + 8]; 3],
}

/// There is one column to the left of the superblock. With some more, groups of 8 columns start at
/// a multiple of 8.
const FIRST: usize = 8;

impl KnownParts {
    pub fn new(shifts: (usize, usize), size: &FrameSize) -> Self {
        let frame_end = (size.mi_rows, size.mi_cols);
        KnownParts { superblock: (0, 0), shifts, frame_end, counts: [[0; FIRST + 32 + 8]; 3] }
    }

    /// Goes on with another superblock. The parts above and to the left of it are known if they
    /// are in the same tile. The ones below on the left are not. The size of the superblock and
    /// the end of the tile are in units of 4 luma samples.
    pub fn start(&mut self, superblock: (usize, usize), size: usize, tile_end: (usize, usize)) {
        self.superblock = superblock;
        for plane in 0..3 {
            let (shift_x, shift_y) = self.plane_shifts(plane);
            let height = (tile_end.0 - superblock.0) >> shift_y;
            let width = (tile_end.1 - superblock.1) >> shift_x;
            let (left, others) = self.counts[plane].split_at_mut(FIRST);
            left[FIRST - 1] = 1 + height.min(size >> shift_y) as u8;
            let (inside, outside) = others.split_at_mut(width.min(others.len()));
            inside.fill(1);
            outside.fill(0);
        }
    }

    fn plane_shifts(&self, plane: usize) -> (usize, usize) {
        if plane > 0 {
            self.shifts
        } else {
            (0, 0)
        }
    }

    /// The last row and column of a plane plus one, in samples.
    pub fn plane_end(&self, plane: usize) -> (usize, usize) {
        let (shift_x, shift_y) = self.plane_shifts(plane);
        ((self.frame_end.0 * 4) >> shift_y, (self.frame_end.1 * 4) >> shift_x)
    }

    /// The row and column of an area in the superblock.
    fn place_inside(&self, plane: usize, (row, column): (usize, usize)) -> (usize, usize) {
        let (shift_x, shift_y) = self.plane_shifts(plane);
        (row - (self.superblock.0 >> shift_y), column - (self.superblock.1 >> shift_x))
    }

    /// Allows predicting others from an area. Its width is a power of two, and it lies at a multiple
    /// of that.
    pub fn mark(&mut self, plane: usize, place: (usize, usize), (width, height): (usize, usize)) {
        let (y, x) = self.place_inside(plane, place);
        let end = (1 + y + height) as u8;
        for (counts, inside) in groups(&mut self.counts[plane], x, width) {
            // This is zero everywhere else.
            let new = (u64::from_le_bytes([end; 8]) & inside).to_le_bytes();
            for i in 0..8 {
                counts[i] = counts[i].max(new[i]);
            }
        }
    }

    /// Takes back `mark`.
    pub fn unmark(&mut self, plane: usize, place: (usize, usize), (width, _): (usize, usize)) {
        let (y, x) = self.place_inside(plane, place);
        let start = (1 + y) as u8;
        for (counts, inside) in groups(&mut self.counts[plane], x, width) {
            // This is as large as possible everywhere else.
            let new = (u64::from_le_bytes([start; 8]) | !inside).to_le_bytes();
            for i in 0..8 {
                counts[i] = counts[i].min(new[i]);
            }
        }
    }

    /// Counts the samples that can be used above and to the left of an area. They start at its
    /// corner, and can go on up to twice its width and height, but not behind the frame. There are
    /// none if the areas next to it are not in the same tile.
    pub fn samples_around(
        &self,
        plane: usize,
        (row, column): (usize, usize),
        size: TxSize,
        (have_above, have_left): (bool, bool),
    ) -> (usize, usize) {
        let (y, x) = self.place_inside(plane, (row, column));
        let known = |column: usize| usize::from(self.counts[plane][column]);
        let have_above_right = known(FIRST + x + size.width4()) > y;
        let have_below_left = known(FIRST + x - 1) > y + size.height4() + 1;
        let count = |is_there: bool, is_longer: bool, length: usize, rest: usize| {
            (length * usize::from(is_there) * (1 + usize::from(is_longer))).min(rest)
        };
        let (end_y, end_x) = self.plane_end(plane);
        (
            count(have_above, have_above_right, size.width(), end_x - column * 4),
            count(have_left, have_below_left, size.height(), end_y - row * 4),
        )
    }
}

/// Groups of 8 columns that contain others, and numbers with all bits set for those.
#[inline(always)]
fn groups(
    counts: &mut [u8],
    column: usize,
    width: usize,
) -> impl Iterator<Item = (&mut [u8; 8], u64)> {
    let inside = (u64::MAX >> (64 - 8 * width.min(8))) << (column % 8 * 8);
    let (groups, _) = counts[FIRST + column / 8 * 8..].as_chunks_mut();
    groups.iter_mut().take(width.div_ceil(8)).map(move |group| (group, inside))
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
            known.start((16, 32), 16, (200, 200));
            known.superblock = (0, 0);
            divide(&mut known, &mut Places([[false; 48]; 48]), (0, 0), 16, random);
        }
    }
}
