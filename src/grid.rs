//! Two-dimensional arrays that may cover only a part of the frame.

use std::marker::PhantomData;
use std::ops::{Deref, DerefMut, Index, IndexMut, Range};
use std::slice::ChunksExactMut;

/// A rectangular part of a frame. Positions are always those within the frame, so the code for
/// tiles can ignore where the tile is. `D` has the values.
#[derive(Clone, Debug, Default)]
pub(crate) struct Grid<T, D = Vec<T>> {
    data: D,
    stride: usize,
    /// Where the array starts. With a border around the frame this can be a wrapped negative number.
    first_row: usize,
    first_column: usize,
    values: PhantomData<T>,
}

/// Some rows of an array. Several threads can change different ones at the same time.
pub(crate) type GridMut<'a, T> = Grid<T, &'a mut [T]>;

impl<T: Copy> Grid<T> {
    pub fn new(rows: Range<usize>, columns: Range<usize>, value: T) -> Self {
        let data = vec![value; rows.len() * columns.len()];
        Self::from_data(rows, columns, data)
    }

    /// The same for the columns of a frame with a border on both sides. The rows are not known yet:
    /// `move_to` sets the first one.
    pub fn with_border(rows: usize, columns: usize, border: usize, value: T) -> Self {
        let stride = columns + 2 * border;
        let first_column = 0usize.wrapping_sub(border);
        let data = vec![value; rows * stride];
        Grid { data, stride, first_row: 0, first_column, values: PhantomData }
    }

    /// The same for an array with a border on all sides. The first row behind it is `row`.
    pub fn from_data_with_border(data: Vec<T>, stride: usize, row: usize, border: usize) -> Self {
        let [first_row, first_column] = [row, 0].map(|first| first.wrapping_sub(border));
        Grid { data, stride, first_row, first_column, values: PhantomData }
    }

    pub fn into_data(self) -> Vec<T> {
        self.data
    }

    /// Uses the memory for other rows and columns. The values can still be those from before.
    pub fn reuse(&mut self, rows: Range<usize>, columns: Range<usize>, value: T) {
        let mut data = std::mem::take(&mut self.data);
        data.resize(rows.len() * columns.len(), value);
        *self = Self::from_data(rows, columns, data);
    }
}

impl<T: Copy, D: Deref<Target = [T]>> Grid<T, D> {
    /// Makes an array from its values.
    #[inline]
    pub fn from_data(rows: Range<usize>, columns: Range<usize>, data: D) -> Self {
        debug_assert_eq!(data.len(), rows.len() * columns.len());
        let (first_row, first_column) = (rows.start, columns.start);
        Grid { data, stride: columns.len(), first_row, first_column, values: PhantomData }
    }

    /// Uses the array for other rows, which start `border` rows before `row`.
    pub fn move_to(&mut self, row: usize, border: usize) {
        self.first_row = row.wrapping_sub(border);
    }

    /// The whole array, without a copy.
    #[inline]
    pub fn view(&self) -> Grid<T, &[T]> {
        let Grid { ref data, stride, first_row, first_column, values } = *self;
        Grid { data, stride, first_row, first_column, values }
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

    pub fn columns(&self) -> Range<usize> {
        self.first_column..self.first_column + self.stride
    }

    pub fn rows(&self) -> Range<usize> {
        self.first_row..self.first_row + self.data.len() / self.stride.max(1)
    }

    /// How many rows of the array are above this one, together with the border.
    #[inline]
    pub fn rows_above(&self, row: usize) -> usize {
        row.wrapping_sub(self.first_row)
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

    /// Part of a row.
    #[inline]
    pub fn row(&self, row: usize, columns: Range<usize>) -> &[T] {
        let index = self.index(row, columns.start);
        &self.data[index..index + columns.len()]
    }
}

impl<'a, T: Copy> Grid<T, &'a [T]> {
    /// Everything from a position to the end of the array, for as long as the values are there.
    #[inline]
    pub fn into_tail(self, row: usize, column: usize) -> &'a [T] {
        &self.data[self.index(row, column)..]
    }

    /// The same for a part of a row.
    #[inline]
    pub fn into_row(self, row: usize, columns: Range<usize>) -> &'a [T] {
        &self.into_tail(row, columns.start)[..columns.len()]
    }
}

impl<T: Copy, D: DerefMut<Target = [T]>> Grid<T, D> {
    pub fn data_mut(&mut self) -> &mut [T] {
        &mut self.data
    }

    /// The whole array, for functions that also change parts of others.
    pub fn view_mut(&mut self) -> GridMut<'_, T> {
        let Grid { ref mut data, stride, first_row, first_column, values } = *self;
        Grid { data, stride, first_row, first_column, values }
    }

    #[inline]
    pub fn tail_mut(&mut self, row: usize, column: usize) -> &mut [T] {
        let index = self.index(row, column);
        &mut self.data[index..]
    }

    #[inline]
    pub fn row_mut(&mut self, row: usize, columns: Range<usize>) -> &mut [T] {
        let index = self.index(row, columns.start);
        &mut self.data[index..index + columns.len()]
    }

    /// The rows one after the other, together with the border.
    pub fn lines_mut(&mut self) -> ChunksExactMut<'_, T> {
        self.data.chunks_exact_mut(self.stride)
    }

    /// Copies a part of a row from another array, where it is at the same position.
    pub fn copy_row(&mut self, other: &Grid<T>, row: usize, columns: Range<usize>) {
        self.row_mut(row, columns.clone()).copy_from_slice(other.row(row, columns));
    }

    /// Sets a rectangle to one value.
    #[inline]
    pub fn fill(&mut self, rows: Range<usize>, columns: Range<usize>, value: T) {
        // Most rectangles are small. If the number of columns is fixed, each row needs only one or
        // two instructions.
        match columns.len() {
            1 => self.fill_columns::<1>(rows, columns.start, value),
            2 => self.fill_columns::<2>(rows, columns.start, value),
            4 => self.fill_columns::<4>(rows, columns.start, value),
            8 => self.fill_columns::<8>(rows, columns.start, value),
            16 => self.fill_columns::<16>(rows, columns.start, value),
            _ => rows.for_each(|row| self.row_mut(row, columns.clone()).fill(value)),
        }
    }

    #[inline(always)]
    fn fill_columns<const N: usize>(&mut self, rows: Range<usize>, column: usize, value: T) {
        let mut start = self.index(rows.start, column);
        for _ in rows {
            let row = &mut self.data[start..start + N];
            if N >= 4 {
                // This way the compiler does not call a function to copy a row.
                row.as_chunks_mut().0.iter_mut().for_each(|part| *part = [value; 4]);
            } else {
                row.copy_from_slice(&[value; N]);
            }
            start += self.stride;
        }
    }
}

impl<T: Copy, D: Deref<Target = [T]>> Index<(usize, usize)> for Grid<T, D> {
    type Output = T;

    /// The value at a row and column.
    #[inline]
    fn index(&self, (row, column): (usize, usize)) -> &T {
        &self.data[self.index(row, column)]
    }
}

impl<T: Copy, D: DerefMut<Target = [T]>> IndexMut<(usize, usize)> for Grid<T, D> {
    #[inline]
    fn index_mut(&mut self, (row, column): (usize, usize)) -> &mut T {
        let index = self.index(row, column);
        &mut self.data[index]
    }
}

/// Divides planes into bands, so that several threads can change them at the same time. `rows` are
/// in luma samples like the `height` of the bands, and `shift` tells how much smaller a plane is, as
/// a power of two. Gives the rows of each plane for each band.
pub(crate) fn split_into_bands<T: Copy>(
    planes: &mut [Grid<T>],
    rows: Range<usize>,
    height: usize,
    shift: impl Fn(usize) -> usize,
) -> Vec<Vec<GridMut<'_, T>>> {
    let mut bands: Vec<Vec<_>> = rows.clone().step_by(height).map(|_| Vec::new()).collect();
    for (plane, grid) in planes.iter_mut().enumerate() {
        let (shift, stride, first_column) = (shift(plane), grid.stride, grid.first_column);
        let (mut first_row, height) = (rows.start >> shift, height >> shift);
        let parts = grid.tail_mut(first_row, first_column).chunks_mut(height * stride);
        for (band, data) in bands.iter_mut().zip(parts) {
            band.push(Grid { data, stride, first_row, first_column, values: PhantomData });
            first_row += height;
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
    fn fills_rectangles_of_all_widths() {
        for width in 1..20 {
            let mut grid = Grid::new(3..9, 5..30, 0);
            grid.fill(4..7, 8..8 + width, 1);
            for (row, column) in (3..9).flat_map(|row| (5..30).map(move |column| (row, column))) {
                let is_inside = (4..7).contains(&row) && (8..8 + width).contains(&column);
                assert_eq!(grid[(row, column)], u8::from(is_inside), "{width}: {row}, {column}");
            }
        }
    }

    #[test]
    fn bands_have_rows_of_all_planes() {
        // The second plane has half the height.
        let mut planes = [Grid::new(0..11, 0..4, 0), Grid::new(0..6, 0..2, 0)];
        let bands = split_into_bands(&mut planes, 2..11, 4, |plane| plane);
        for (i, mut band) in bands.into_iter().enumerate() {
            let rows = [[2..6, 1..3], [6..10, 3..5], [10..11, 5..6]];
            assert!(band.iter().map(GridMut::rows).eq(rows[i].clone()));
            band.iter_mut().for_each(|rows| rows.fill(rows.rows(), rows.columns(), i + 1));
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
