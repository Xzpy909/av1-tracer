//! Copying blocks from other places in the same image.

use super::repeats::Repeats;
use crate::grid::Grid;
use std::ops::Range;
use std::sync::OnceLock;

/// The size of superblocks in luma samples, or of each part of a large one.
const SUPERBLOCK: usize = 64;

/// What is needed to copy blocks.
pub(super) struct Copies {
    /// The places that are of interest.
    pub repeats: Repeats,
    pub finished: Finished,
}

/// The samples that the decoder gets, as far as they are known.
pub(super) struct Finished {
    /// The number of superblocks in a row.
    columns: usize,
    /// The planes of each superblock.
    superblocks: Vec<OnceLock<Vec<Grid<u16>>>>,
    /// How much smaller the color planes are than luma, as powers of two.
    shifts: (usize, usize),
}

impl Finished {
    /// Takes the number of superblocks, and how much smaller the color planes are than luma.
    pub fn new((rows, columns): (usize, usize), shifts: (usize, usize)) -> Self {
        Finished { columns, superblocks: vec![OnceLock::new(); rows * columns], shifts }
    }

    /// Adds a superblock. The position is in units of superblocks.
    pub fn add(&self, (row, column): (usize, usize), planes: Vec<Grid<u16>>) {
        let is_new = self.superblocks[row * self.columns + column].set(planes).is_ok();
        debug_assert!(is_new);
    }

    /// Reads a part of a line. All of it has to be finished.
    pub fn read(&self, plane: usize, row: usize, columns: Range<usize>, output: &mut [u16]) {
        let (shift_x, shift_y) = if plane > 0 { self.shifts } else { (0, 0) };
        let (width, height) = (SUPERBLOCK >> shift_x, SUPERBLOCK >> shift_y);
        let mut column = columns.start;
        while column < columns.end {
            let end = ((column / width + 1) * width).min(columns.end);
            let superblock = &self.superblocks[row / height * self.columns + column / width];
            let planes = superblock.get().expect("only finished superblocks are read");
            let part = planes[plane].row(row, column..end);
            output[column - columns.start..end - columns.start].copy_from_slice(part);
            column = end;
        }
    }
}

/// The end of the parts of an image in a row that a block can be copied from. All positions are in
/// units of 64 luma samples: `row` and `column` are those of the part with the block, and `per_row`
/// is how many there are in a row. `superblock` is the size of superblocks.
///
/// The specification wants copies to come from at least 4 parts before, in the order in which
/// superblocks with 64x64 samples are decoded, and not from the upper right. Also, each row of
/// superblocks is encoded only at least one of them ahead of the one below.
pub(super) fn end_of_known(
    (row, column): (usize, usize),
    source_row: usize,
    per_row: usize,
    superblock: usize,
) -> usize {
    let Some(distance) = (row / superblock).checked_sub(source_row / superblock) else { return 0 };
    let early = (distance * per_row + column).saturating_sub(4);
    let left = (column + (4 + superblock) * distance).saturating_sub(4);
    let ahead = if distance > 0 { distance + 1 } else { 0 };
    early.min(left).min((column / superblock + ahead) * superblock)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Compares with the rules of the specification for all places.
    #[test]
    fn only_known_superblocks_are_copied() {
        let is_known = |place: (i32, i32), source: (i32, i32), per_row: i32, size: i32| {
            let distance = place.0 / size - source.0 / size;
            let is_early = source.1 < distance * per_row + place.1 - 4;
            let is_left = source.1 < place.1 - 4 + (4 + size) * distance;
            // When a superblock is encoded, one more is finished in the row above, and so on.
            let (own, other) = (place.1 / size, source.1 / size);
            let is_finished = other < own || distance > 0 && other <= own + distance;
            distance >= 0 && is_early && is_left && is_finished
        };
        for (per_row, size) in (1..15).flat_map(|per_row| [(per_row, 1), (per_row, 2)]) {
            for (row, column) in (0..9).flat_map(|row| (0..per_row).map(move |c| (row, c))) {
                for source_row in 0..10 {
                    let known = |&source: &i32| {
                        is_known((row, column), (source_row, source), per_row, size)
                    };
                    let expected = (0..per_row).filter(known).count();
                    let place = (row as usize, column as usize);
                    let [source_row, per_row, size] =
                        [source_row, per_row, size].map(|i| i as usize);
                    let end = end_of_known(place, source_row, per_row, size);
                    assert_eq!(end.min(per_row), expected, "{place:?} of {per_row}");
                }
            }
        }
    }

    #[test]
    fn lines_can_go_through_several_superblocks() {
        let finished = Finished::new((2, 3), (1, 0));
        let sample = |plane: usize, row: usize, column: usize| (plane * row + 2 * column) as u16;
        for (row, column) in (0..2).flat_map(|row| (0..3).map(move |column| (row, column))) {
            let planes = (0..3).map(|plane| {
                let width = if plane > 0 { 32 } else { 64 };
                let (rows, columns) =
                    (row * 64..(row + 1) * 64, column * width..(column + 1) * width);
                let places = rows.clone().flat_map(|y| columns.clone().map(move |x| (y, x)));
                let data = places.map(|(y, x)| sample(plane, y, x)).collect();
                Grid::from_data(rows, columns, data)
            });
            finished.add((row, column), planes.collect());
        }
        for (plane, row, columns) in [(0, 5, 60..192), (1, 64, 0..32), (2, 127, 31..65)] {
            let mut line = vec![0; columns.len()];
            finished.read(plane, row, columns.clone(), &mut line);
            assert_eq!(line, columns.map(|x| sample(plane, row, x)).collect::<Vec<_>>());
        }
    }
}
