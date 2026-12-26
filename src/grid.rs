//! Two-dimensional arrays that may cover only a part of the frame.

use std::ops::{Index, IndexMut, Range};
use std::slice::ChunksExactMut;

/// A rectangular part of a frame. Positions are always those within the frame, so the code for
/// tiles can ignore where the tile is.
#[derive(Clone, Debug, Default)]
pub(crate) struct Grid<T> {
    data: Vec<T>,
    stride: usize,
    /// Where the array starts. With a border around the frame this can be a wrapped negative number.
    first_row: usize,
    first_column: usize,
}

impl<T: Copy> Grid<T> {
    pub fn new(rows: Range<usize>, columns: Range<usize>, value: T) -> Self {
        Grid {
            data: vec![value; rows.len() * columns.len()],
            stride: columns.len(),
            first_row: rows.start,
            first_column: columns.start,
        }
    }

    /// The same for the columns of a frame with a border on both sides. The rows are not known yet:
    /// `move_to` sets the first one.
    pub fn with_border(rows: usize, columns: usize, border: usize, value: T) -> Self {
        let stride = columns + 2 * border;
        let first_column = 0usize.wrapping_sub(border);
        Grid { data: vec![value; rows * stride], stride, first_row: 0, first_column }
    }

    /// Uses the array for other rows, which start `border` rows before `row`.
    pub fn move_to(&mut self, row: usize, border: usize) {
        self.first_row = row.wrapping_sub(border);
    }

    /// The place of a value in `data`. The position may lie in the border.
    #[inline]
    pub fn index(&self, row: usize, column: usize) -> usize {
        let row = row.wrapping_sub(self.first_row);
        row.wrapping_mul(self.stride).wrapping_add(column.wrapping_sub(self.first_column))
    }

    /// All values, row after row.
    pub fn data(&self) -> &[T] {
        &self.data
    }

    pub fn data_mut(&mut self) -> &mut [T] {
        &mut self.data
    }

    /// Makes an array from its values.
    pub fn from_data(rows: Range<usize>, columns: Range<usize>, data: Vec<T>) -> Self {
        debug_assert_eq!(data.len(), rows.len() * columns.len());
        Grid { data, stride: columns.len(), first_row: rows.start, first_column: columns.start }
    }

    pub fn into_data(self) -> Vec<T> {
        self.data
    }

    pub fn columns(&self) -> Range<usize> {
        self.first_column..self.first_column + self.stride
    }

    pub fn rows(&self) -> Range<usize> {
        self.first_row..self.first_row + self.data.len() / self.stride.max(1)
    }

    /// The distance between a value and the one below it in `tail` and `tail_mut`.
    pub fn stride(&self) -> usize {
        self.stride
    }

    /// Everything from a position to the end of the array, row after row.
    #[inline]
    pub fn tail(&self, row: usize, column: usize) -> &[T] {
        &self.data[self.index(row, column)..]
    }

    #[inline]
    pub fn tail_mut(&mut self, row: usize, column: usize) -> &mut [T] {
        let index = self.index(row, column);
        &mut self.data[index..]
    }

    /// Part of a row.
    #[inline]
    pub fn row(&self, row: usize, columns: Range<usize>) -> &[T] {
        let index = self.index(row, columns.start);
        &self.data[index..index + columns.len()]
    }

    #[inline]
    pub fn row_mut(&mut self, row: usize, columns: Range<usize>) -> &mut [T] {
        let index = self.index(row, columns.start);
        &mut self.data[index..index + columns.len()]
    }

    pub fn fill(&mut self, rows: Range<usize>, columns: Range<usize>, value: T) {
        for row in rows {
            self.row_mut(row, columns.clone()).fill(value);
        }
    }
}

impl<T: Copy> Index<(usize, usize)> for Grid<T> {
    type Output = T;

    /// The value at a row and column.
    #[inline]
    fn index(&self, (row, column): (usize, usize)) -> &T {
        &self.data[self.index(row, column)]
    }
}

impl<T: Copy> IndexMut<(usize, usize)> for Grid<T> {
    #[inline]
    fn index_mut(&mut self, (row, column): (usize, usize)) -> &mut T {
        let index = self.index(row, column);
        &mut self.data[index]
    }
}

/// Divides planes into bands, so that several threads can change them at the same time. `rows` are
/// in luma samples like the `height` of the bands, and `shift` tells how much smaller a plane is, as
/// a power of two. Gives the rows of each plane for each band. They start at the first column.
pub(crate) fn split_into_bands<T: Copy>(
    planes: &mut [Grid<T>],
    rows: Range<usize>,
    height: usize,
    shift: impl Fn(usize) -> usize,
) -> Vec<Vec<ChunksExactMut<'_, T>>> {
    let mut bands: Vec<Vec<_>> = rows.clone().step_by(height).map(|_| Vec::new()).collect();
    for (plane, grid) in planes.iter_mut().enumerate() {
        let (shift, stride) = (shift(plane), grid.stride);
        let parts = grid.tail_mut(rows.start >> shift, 0).chunks_mut((height >> shift) * stride);
        for (band, part) in bands.iter_mut().zip(parts) {
            band.push(part.chunks_exact_mut(stride));
        }
    }
    bands
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn positions() {
        let mut part = Grid::new(2..4, 3..6, 1);
        part[(3, 5)] = 7;
        part.fill(2..3, 3..5, 9);
        assert_eq!(part.row(2, 3..6), [9, 9, 1]);
        assert_eq!(part.tail(3, 4), [1, 7]);
    }

    #[test]
    fn bands_have_rows_of_all_planes() {
        // The second plane has half the height.
        let mut planes = [Grid::new(0..11, 0..4, 0), Grid::new(0..6, 0..2, 0)];
        for (i, band) in
            split_into_bands(&mut planes, 2..11, 4, |plane| plane).into_iter().enumerate()
        {
            let count = band.into_iter().map(|rows| rows.map(|row| row.fill(i + 1)).count());
            assert!(count.eq([[4, 2], [4, 2], [1, 1]][i]));
        }
        let first = |plane: usize| planes[plane].data().iter().step_by(4 >> plane);
        assert!(first(0).eq(&[0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3]));
        assert!(first(1).eq(&[0, 1, 1, 2, 2, 3]));
    }

    #[test]
    fn border() {
        let mut grid = Grid::with_border(4, 3, 2, 0);
        grid.move_to(0, 1);
        grid[(0, 0)] = 5;
        assert_eq!(grid.index(0, 0), 7 + 2);
        assert_eq!(grid.index(0usize.wrapping_sub(1), 0usize.wrapping_sub(2)), 0);
        grid.move_to(64, 1);
        assert_eq!(grid[(64, 0)], 5);
    }
}
