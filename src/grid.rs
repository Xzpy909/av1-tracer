//! Two-dimensional arrays that may cover only a part of the frame.

use std::ops::{Index, IndexMut, Range};

/// A rectangular part of a frame. Positions are always those within the frame, so the code for
/// tiles can ignore where the tile is.
#[derive(Clone, Debug, Default)]
pub(crate) struct Grid<T> {
    data: Vec<T>,
    stride: usize,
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

    #[inline]
    fn index(&self, row: usize, column: usize) -> usize {
        (row - self.first_row) * self.stride + (column - self.first_column)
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

    /// Copies all values of a smaller array to the same positions here.
    pub fn copy_from(&mut self, part: &Grid<T>) {
        for row in part.rows() {
            self.row_mut(row, part.columns()).copy_from_slice(part.row(row, part.columns()));
        }
    }
}

impl<T: Copy> Index<(usize, usize)> for Grid<T> {
    type Output = T;

    /// The value at a row and column.
    #[inline]
    fn index(&self, (row, column): (usize, usize)) -> &T {
        &self.data[Grid::index(self, row, column)]
    }
}

impl<T: Copy> IndexMut<(usize, usize)> for Grid<T> {
    #[inline]
    fn index_mut(&mut self, (row, column): (usize, usize)) -> &mut T {
        let index = Grid::index(self, row, column);
        &mut self.data[index]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parts() {
        let mut whole = Grid::new(0..4, 0..6, 0);
        let mut part = Grid::new(2..4, 3..6, 1);
        part[(3, 5)] = 7;
        part.fill(2..3, 3..5, 9);
        whole.copy_from(&part);
        assert_eq!(whole.row(1, 0..6), [0, 0, 0, 0, 0, 0]);
        assert_eq!(whole.row(2, 0..6), [0, 0, 0, 9, 9, 1]);
        assert_eq!(whole.tail(3, 2), [0, 1, 1, 7]);
    }
}
