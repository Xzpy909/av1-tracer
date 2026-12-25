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
    /// For each plane, one bit for 4x4 samples. The first bit and the first row are for the samples
    /// around the superblock.
    parts: [[u64; 34]; 3],
}

impl KnownParts {
    pub fn new(shifts: (usize, usize), size: &FrameSize) -> Self {
        let frame_end = (size.mi_rows, size.mi_cols);
        KnownParts { superblock: (0, 0), shifts, frame_end, parts: [[0; 34]; 3] }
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
            let parts = &mut self.parts[plane];
            parts.fill(0);
            // The bit for the corner, and `width` bits after it
            parts[0] = (1 << (width.min((size >> shift_x) + 1) + 1)) - 1;
            parts[1..=height.min(size >> shift_y)].fill(1);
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

    /// The rows and the bits of an area.
    fn find(
        &mut self,
        plane: usize,
        (row, column): (usize, usize),
        (width, height): (usize, usize),
    ) -> (&mut [u64], u64) {
        let (shift_x, shift_y) = self.plane_shifts(plane);
        let y = row - (self.superblock.0 >> shift_y);
        let x = column - (self.superblock.1 >> shift_x);
        (&mut self.parts[plane][y + 1..][..height], ((1 << width) - 1) << (x + 1))
    }

    /// Allows predicting others from an area.
    pub fn mark(&mut self, plane: usize, place: (usize, usize), size: (usize, usize)) {
        let (rows, bits) = self.find(plane, place, size);
        rows.iter_mut().for_each(|row| *row |= bits);
    }

    /// Takes back `mark`.
    pub fn unmark(&mut self, plane: usize, place: (usize, usize), size: (usize, usize)) {
        let (rows, bits) = self.find(plane, place, size);
        rows.iter_mut().for_each(|row| *row &= !bits);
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
        let (shift_x, shift_y) = self.plane_shifts(plane);
        let part_row = row - (self.superblock.0 >> shift_y);
        let part_column = column - (self.superblock.1 >> shift_x);
        let is_known = |row: usize, column: usize| self.parts[plane][row] >> column & 1 == 1;
        let have_above_right = is_known(part_row, part_column + size.width4() + 1);
        let have_below_left = is_known(part_row + size.height4() + 1, part_column);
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
