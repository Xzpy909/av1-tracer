//! Blocks in larger arrays, whose size is checked only once.

use std::marker::PhantomData;
use std::ptr::{null, null_mut};
use std::slice;

/// The rows of a block. Each has `W` values. If there are two blocks, the rows of the second one come
/// after those of the first one.
#[derive(Clone, Copy)]
pub(crate) struct Rows<'a, T, const W: usize, const BLOCKS: usize = 1> {
    starts: [*const T; BLOCKS],
    stride: usize,
    height: usize,
    values: PhantomData<&'a [T]>,
}

/// The same for a block that can change.
pub(crate) struct RowsMut<'a, T, const W: usize, const BLOCKS: usize = 1> {
    starts: [*mut T; BLOCKS],
    stride: usize,
    height: usize,
    values: PhantomData<&'a mut [T]>,
}

/// Which block a row belongs to, and its number there. All blocks have the same height.
macro_rules! find_row {
    ($rows:ident, $y:ident) => {{
        assert!(BLOCKS <= 2 && $y < BLOCKS * $rows.height);
        // The compiler only keeps `starts` out of memory if all indices are constant.
        if BLOCKS == 2 && $y >= $rows.height {
            $rows.starts[BLOCKS - 1].add(($y - $rows.height) * $rows.stride)
        } else {
            $rows.starts[0].add($y * $rows.stride)
        }
    }};
}

/// Whether an array is large enough for a block. `stride` is the distance between its rows.
#[inline(always)]
fn is_large_enough(length: usize, stride: usize, width: usize, height: usize) -> bool {
    height == 0
        || (height - 1)
            .checked_mul(stride)
            .is_some_and(|start| start.checked_add(width).is_some_and(|end| end <= length))
}

#[allow(unsafe_code)]
impl<'a, T, const W: usize> Rows<'a, T, W> {
    /// Takes the block at the start of an array, and the distance between its rows.
    #[inline(always)]
    pub fn new((values, stride): (&'a [T], usize), height: usize) -> Self {
        assert!(is_large_enough(values.len(), stride, W, height));
        Rows { starts: [values.as_ptr()], stride, height, values: PhantomData }
    }

    /// Some columns of the block.
    #[inline(always)]
    pub fn columns<const C: usize>(self, start: usize) -> Rows<'a, T, C> {
        assert!(C <= W && start <= W - C);
        let Rows { starts: [first], stride, height, .. } = self;
        Rows { starts: [first.wrapping_add(start)], stride, height, values: PhantomData }
    }

    /// Every `N`th row, starting with one of the first ones.
    #[inline(always)]
    pub fn every<const N: usize>(&self, first: usize) -> Self {
        assert!(first < N && first <= self.height);
        // These are some of the same rows, so they are in the array too.
        let start = self.starts[0].wrapping_add(first * self.stride);
        let height = (self.height - first).div_ceil(N);
        Rows { starts: [start], stride: self.stride.wrapping_mul(N), height, values: PhantomData }
    }

    /// The first row of each pair, and the second one.
    #[cfg(any(test, target_arch = "x86_64", target_arch = "aarch64"))]
    #[inline(always)]
    pub fn pairs(self) -> [Self; 2] {
        [self.every::<2>(0), self.every::<2>(1)]
    }
}

#[allow(unsafe_code)]
impl<'a, T, const W: usize, const BLOCKS: usize> Rows<'a, T, W, BLOCKS> {
    #[inline(always)]
    pub fn row(&self, y: usize) -> &'a [T; W] {
        // SAFETY: `new` checked that all rows are in the array, which lives long enough.
        unsafe { &*find_row!(self, y).cast() }
    }
}

impl<'a, T, const W: usize> RowsMut<'a, T, W> {
    #[inline(always)]
    pub fn new((values, stride): (&'a mut [T], usize), height: usize) -> Self {
        assert!(is_large_enough(values.len(), stride, W, height));
        RowsMut { starts: [values.as_mut_ptr()], stride, height, values: PhantomData }
    }

    /// The block for reading.
    #[inline(always)]
    pub fn as_rows(&self) -> Rows<'_, T, W> {
        let RowsMut { starts: [start], stride, height, .. } = *self;
        Rows { starts: [start], stride, height, values: PhantomData }
    }

    /// Every `N`th row, starting with one of the first ones.
    #[inline(always)]
    pub fn every<const N: usize>(&mut self, first: usize) -> RowsMut<'_, T, W> {
        assert!(first < N && first <= self.height);
        // These are some of the same rows, so they are in the array too.
        let start = self.starts[0].wrapping_add(first * self.stride);
        let height = (self.height - first).div_ceil(N);
        RowsMut {
            starts: [start],
            stride: self.stride.wrapping_mul(N),
            height,
            values: PhantomData,
        }
    }
}

impl<'a, T, const W: usize> RowsMut<'a, T, W, 2> {
    /// Takes two blocks from the same array. The second one starts `distance` rows after the first.
    #[inline(always)]
    pub fn pair((values, stride): (&'a mut [T], usize), height: usize, distance: usize) -> Self {
        let rows = distance.checked_add(height).filter(|_| height <= distance);
        assert!(rows.is_some_and(|rows| is_large_enough(values.len(), stride, W, rows)));
        let start = values.as_mut_ptr();
        let starts = [start, start.wrapping_add(distance * stride)];
        RowsMut { starts, stride, height, values: PhantomData }
    }
}

#[allow(unsafe_code)]
impl<T, const W: usize, const BLOCKS: usize> RowsMut<'_, T, W, BLOCKS> {
    #[inline(always)]
    pub fn row(&mut self, y: usize) -> &mut [T; W] {
        // SAFETY: `new` checked that all rows are in their array. There cannot be a reference
        // to another row, because that would still borrow `self`.
        unsafe { &mut *find_row!(self, y).cast() }
    }
}

#[allow(unsafe_code)]
impl<T, const W: usize> RowsMut<'_, T, W> {
    /// Several rows as one, if there is no gap between them.
    #[inline(always)]
    pub fn joined<const L: usize>(&mut self, y: usize) -> Option<&mut [T; L]> {
        if self.stride != W {
            return None;
        }
        assert!(L % W == 0 && y < self.height && L / W <= self.height - y);
        // SAFETY: `new` checked that all rows are in the array, and there is nothing else between
        // them. There cannot be a reference to any of them, because that would still borrow `self`.
        Some(unsafe { &mut *self.starts[0].add(y * W).cast() })
    }
}

/// Some columns of a block that can change, and the values to the left of the block.
pub(crate) struct RowsAndSide<'a, T, const W: usize> {
    /// The value to the left of the first row
    start: *mut T,
    /// How far behind it the columns begin
    first: usize,
    stride: usize,
    height: usize,
    values: PhantomData<&'a mut [T]>,
}

#[allow(unsafe_code)]
impl<'a, T: Copy, const W: usize> RowsAndSide<'a, T, W> {
    /// The array starts with the value to the left of the first row. `x` is the first column.
    #[inline(always)]
    pub fn new((values, stride): (&'a mut [T], usize), height: usize, x: usize) -> Self {
        assert!(x < usize::MAX - W);
        assert!(is_large_enough(values.len(), stride, 1 + x + W, height));
        let (start, first) = (values.as_mut_ptr(), 1 + x);
        RowsAndSide { start, first, stride, height, values: PhantomData }
    }

    /// The value to the left of a row.
    #[inline(always)]
    pub fn side(&self, y: usize) -> T {
        assert!(y < self.height);
        // SAFETY: `new` checked that all rows are in the array.
        unsafe { *self.start.add(y * self.stride) }
    }

    #[inline(always)]
    pub fn row(&mut self, y: usize) -> &mut [T; W] {
        assert!(y < self.height);
        // SAFETY: `new` checked that all rows are in the array. There cannot be a reference to another
        // one, because that would still borrow `self`.
        unsafe { &mut *self.start.add(y * self.stride + self.first).cast() }
    }
}

/// A block with the 2 rows and columns around it on each side.
pub(crate) struct Surroundings<'a, T, const W: usize, const BLOCKS: usize = 1> {
    block: Rows<'a, T, W, BLOCKS>,
}

/// Whether an array has a block at a place, and 2 rows and columns around it.
#[inline(always)]
fn has_surroundings(
    length: usize,
    stride: usize,
    place: usize,
    width: usize,
    height: usize,
) -> bool {
    (stride.checked_mul(2))
        .and_then(|rows| Some((rows.checked_add(2)?, rows.checked_add(width)?.checked_add(2)?)))
        .is_some_and(|(before, behind)| {
            place >= before
                && place <= length
                && is_large_enough(length - place, stride, behind, height)
        })
}

/// A distance of up to 2 rows and 2 columns.
#[derive(Clone, Copy)]
pub(crate) struct Offset {
    y: isize,
    x: isize,
}

impl Offset {
    pub const fn new(y: isize, x: isize) -> Self {
        assert!(-2 <= y && y <= 2 && -2 <= x && x <= 2);
        Offset { y, x }
    }

    /// The same distance in the opposite direction.
    pub const fn turned(self) -> Self {
        Offset { y: -self.y, x: -self.x }
    }

    /// How far this is in an array.
    #[inline(always)]
    fn in_rows(self, stride: usize) -> isize {
        (self.y * stride as isize).wrapping_add(self.x)
    }

    #[inline(always)]
    pub const fn position(self) -> (isize, isize) {
        (self.y, self.x)
    }
}

/// How far some offsets are in arrays with the same distance between rows. This saves a
/// multiplication each time.
pub(crate) struct Distances<const N: usize, const M: usize> {
    stride: usize,
    distances: [[isize; M]; N],
}

impl<const N: usize, const M: usize> Distances<N, M> {
    #[inline(always)]
    pub fn new(stride: usize, offsets: &[[Offset; M]; N]) -> Self {
        let mut distances = [[0; M]; N];
        for (distances, offsets) in distances.iter_mut().zip(offsets) {
            for (distance, offset) in distances.iter_mut().zip(offsets) {
                *distance = offset.in_rows(stride);
            }
        }
        Distances { stride, distances }
    }
}

impl<'a, T: Copy, const W: usize> Surroundings<'a, T, W> {
    /// `place` is where the block starts in the array.
    #[inline(always)]
    pub fn new(values: (&'a [T], usize), place: usize, height: usize) -> Self {
        Strip::new([values], place, W, height).block(0)
    }
}

impl<'a, T: Copy, const W: usize, const BLOCKS: usize> Surroundings<'a, T, W, BLOCKS> {
    /// The block itself.
    #[inline(always)]
    pub fn block(&self) -> Rows<'a, T, W, BLOCKS> {
        self.block
    }

    /// The samples at a distance from those of the block.
    #[inline(always)]
    pub fn at(&self, offset: Offset) -> Rows<'a, T, W, BLOCKS> {
        self.moved(offset.in_rows(self.block.stride))
    }

    /// The samples at one of the distances from those of the block, and those as far away on the
    /// other side.
    #[inline(always)]
    pub fn on_both_sides<const N: usize, const M: usize>(
        &self,
        distances: &Distances<N, M>,
        (row, column): (usize, usize),
    ) -> [Rows<'a, T, W, BLOCKS>; 2] {
        assert!(distances.stride == self.block.stride);
        let distance = distances.distances[row][column];
        [self.moved(distance), self.moved(distance.wrapping_neg())]
    }

    /// The rows at the distance that an offset has here.
    #[inline(always)]
    fn moved(&self, distance: isize) -> Rows<'a, T, W, BLOCKS> {
        // `Strip::new` checked that these rows are in the arrays too, for all offsets there are.
        let mut rows = self.block;
        for start in &mut rows.starts {
            *start = start.wrapping_offset(distance);
        }
        rows
    }
}

/// Some rows of one or two arrays, and what is up to 2 rows and columns around them. Blocks that are
/// next to each other in the rows can be taken without another look at the size of the arrays.
pub(crate) struct Strip<'a, T, const ARRAYS: usize> {
    starts: [*const T; ARRAYS],
    stride: usize,
    width: usize,
    height: usize,
    values: PhantomData<&'a [T]>,
}

/// The same for rows that can change, without anything around them.
pub(crate) struct StripMut<'a, T, const ARRAYS: usize> {
    starts: [*mut T; ARRAYS],
    stride: usize,
    width: usize,
    height: usize,
    values: PhantomData<&'a mut [T]>,
}

impl<'a, T, const ARRAYS: usize> Strip<'a, T, ARRAYS> {
    /// Takes the rows at the same place in each array. The distance between rows is the same too.
    #[inline(always)]
    pub fn new(
        arrays: [(&'a [T], usize); ARRAYS],
        place: usize,
        width: usize,
        height: usize,
    ) -> Self {
        let stride = arrays[0].1;
        let mut starts = [null(); ARRAYS];
        for (start, (values, distance)) in starts.iter_mut().zip(arrays) {
            let is_inside = has_surroundings(values.len(), stride, place, width, height);
            assert!(distance == stride && is_inside);
            *start = values[place..].as_ptr();
        }
        Strip { starts, stride, width, height, values: PhantomData }
    }

    /// The block that starts at a column.
    #[inline(always)]
    pub fn block<const W: usize>(&self, column: usize) -> Surroundings<'a, T, W, ARRAYS> {
        assert!(column < self.width && self.width - column >= W);
        let Strip { mut starts, stride, height, values, .. } = *self;
        for start in &mut starts {
            *start = start.wrapping_add(column);
        }
        Surroundings { block: Rows { starts, stride, height, values } }
    }
}

impl<'a, T, const ARRAYS: usize> StripMut<'a, T, ARRAYS> {
    /// Takes the rows at the start of each array. The distance between rows is the same.
    #[inline(always)]
    pub fn new(arrays: [(&'a mut [T], usize); ARRAYS], width: usize, height: usize) -> Self {
        let stride = arrays[0].1;
        let mut starts = [null_mut(); ARRAYS];
        for (start, (values, distance)) in starts.iter_mut().zip(arrays) {
            assert!(distance == stride && is_large_enough(values.len(), stride, width, height));
            *start = values.as_mut_ptr();
        }
        StripMut { starts, stride, width, height, values: PhantomData }
    }

    /// The block that starts at a column.
    #[inline(always)]
    pub fn block<const W: usize>(&mut self, column: usize) -> RowsMut<'_, T, W, ARRAYS> {
        assert!(column < self.width && self.width - column >= W);
        let StripMut { mut starts, stride, height, .. } = *self;
        for start in &mut starts {
            *start = start.wrapping_add(column);
        }
        RowsMut { starts, stride, height, values: PhantomData }
    }

    /// Some columns of an array.
    #[inline(always)]
    pub fn lines(&mut self, array: usize, column: usize, length: usize) -> LinesMut<'_, T> {
        assert!(column <= self.width && self.width - column >= length);
        let (start, count) = (self.starts[array].wrapping_add(column), self.height);
        LinesMut { start, stride: self.stride, length, count, values: PhantomData }
    }
}

/// Lines of values at even distances in an array. Their length does not have to be a constant like
/// that of [`Rows`]. If it is one, the compiler knows this too.
#[derive(Clone, Copy)]
pub(crate) struct Lines<'a, T> {
    start: *const T,
    stride: usize,
    length: usize,
    count: usize,
    values: PhantomData<&'a [T]>,
}

/// The same for lines that can change.
pub(crate) struct LinesMut<'a, T> {
    start: *mut T,
    stride: usize,
    length: usize,
    count: usize,
    values: PhantomData<&'a mut [T]>,
}

#[allow(unsafe_code)]
impl<'a, T> Lines<'a, T> {
    /// The first line is at the start of the array. `stride` is the distance to the next one.
    #[inline(always)]
    pub fn new((values, stride): (&'a [T], usize), length: usize, count: usize) -> Self {
        assert!(is_large_enough(values.len(), stride, length, count));
        Lines { start: values.as_ptr(), stride, length, count, values: PhantomData }
    }

    #[inline(always)]
    pub fn line(&self, number: usize) -> &'a [T] {
        assert!(number < self.count);
        // SAFETY: `new` checked that all lines are in the array, which lives long enough.
        unsafe { slice::from_raw_parts(self.start.add(number * self.stride), self.length) }
    }
}

/// Lines of values with the 2 lines above and below them, and the 2 values on both sides.
pub(crate) struct LinesAround<'a, T> {
    lines: Lines<'a, T>,
}

impl<'a, T> LinesAround<'a, T> {
    /// `place` is where the first line starts in the array.
    #[inline(always)]
    pub fn new(
        (values, stride): (&'a [T], usize),
        place: usize,
        length: usize,
        count: usize,
    ) -> Self {
        assert!(has_surroundings(values.len(), stride, place, length, count));
        LinesAround { lines: Lines::new((&values[place..], stride), length, count) }
    }

    /// The values at a distance from those of the lines.
    #[inline(always)]
    pub fn at(&self, offset: Offset) -> Lines<'a, T> {
        let Lines { start, stride, length, count, values } = self.lines;
        // `new` checked that these lines are in the array too, for all distances there are.
        Lines {
            start: start.wrapping_offset(offset.in_rows(stride)),
            stride,
            length,
            count,
            values,
        }
    }
}

#[allow(unsafe_code)]
impl<'a, T> LinesMut<'a, T> {
    #[inline(always)]
    pub fn new((values, stride): (&'a mut [T], usize), length: usize, count: usize) -> Self {
        assert!(is_large_enough(values.len(), stride, length, count));
        LinesMut { start: values.as_mut_ptr(), stride, length, count, values: PhantomData }
    }

    #[inline(always)]
    pub fn line(&mut self, number: usize) -> &mut [T] {
        assert!(number < self.count);
        // SAFETY: `new` checked that all lines are in the array. There cannot be a reference to
        // another line, because that would still borrow `self`.
        unsafe { slice::from_raw_parts_mut(self.start.add(number * self.stride), self.length) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_are_found() {
        let mut values: Vec<usize> = (0..23).collect();
        let rows = Rows::<_, 3>::new((&values, 10), 3);
        assert_eq!([rows.row(0), rows.row(2)], [&[0, 1, 2], &[20, 21, 22]]);
        let [first, second] = rows.pairs();
        assert_eq!([first.row(0), second.row(0)], [&[0, 1, 2], &[10, 11, 12]]);
        assert_eq!(first.row(1), &[20, 21, 22]);
        let mut rows = RowsMut::<_, 3>::new((&mut values, 10), 3);
        rows.row(1)[2] = 7;
        rows.every::<2>(0).row(1)[0] = 8;
        assert_eq!([values[12], values[20]], [7, 8]);
    }

    #[test]
    fn two_blocks_are_in_one_array() {
        let mut values: Vec<usize> = (0..52).collect();
        let mut rows = RowsMut::<_, 2, 2>::pair((&mut values, 10), 2, 3);
        assert_eq!([0, 1, 2, 3].map(|y| *rows.row(y)), [[0, 1], [10, 11], [30, 31], [40, 41]]);
        rows.row(3)[1] = 0;
        assert_eq!(values[41], 0);
    }

    #[test]
    #[should_panic]
    fn both_blocks_must_be_there() {
        RowsMut::<_, 3, 2>::pair((&mut [0; 42], 10), 2, 3);
    }

    #[test]
    fn lines_are_found() {
        let mut values: Vec<usize> = (0..23).collect();
        let lines = Lines::new((&values, 10), 3, 3);
        assert_eq!([lines.line(0), lines.line(2)], [[0, 1, 2], [20, 21, 22]]);
        let mut lines = LinesMut::new((&mut values, 10), 3, 3);
        lines.line(1)[2] = 7;
        assert_eq!(values[10..14], [10, 11, 7, 13]);
    }

    /// The arrays have rows of 10 values. The second one is 100 higher.
    fn arrays() -> [Vec<usize>; 2] {
        [0, 100].map(|start| (start..start + 60).collect())
    }

    #[test]
    fn blocks_are_found_in_strips() {
        const OFFSETS: [[Offset; 2]; 1] = [[Offset::new(0, 1), Offset::new(-1, 2)]];
        let arrays = arrays();
        let strip = Strip::new(arrays.each_ref().map(|array| (&array[..], 10)), 22, 6, 2);
        let input = strip.block::<3>(3);
        // The rows of the first array come first.
        let first = |rows: Rows<usize, 3, 2>| [0, 1, 2, 3].map(|y| rows.row(y)[0]);
        assert_eq!(first(input.block()), [25, 35, 125, 135]);
        assert_eq!(first(input.at(Offset::new(2, -2))), [43, 53, 143, 153]);
        let sides = input.on_both_sides(&Distances::new(10, &OFFSETS), (0, 1));
        assert_eq!(sides.map(first), [[17, 27, 117, 127], [33, 43, 133, 143]]);
    }

    #[test]
    fn strips_can_change() {
        let mut arrays = arrays();
        let mut strip = StripMut::new(arrays.each_mut().map(|array| (&mut array[..], 10)), 6, 2);
        strip.block::<3>(3).row(1)[2] = 1;
        strip.block::<3>(3).row(2)[0] = 2;
        strip.lines(1, 4, 2).line(1)[1] = 3;
        assert_eq!([arrays[0][15], arrays[1][3], arrays[1][15]], [1, 2, 3]);
    }

    #[test]
    fn lines_have_surroundings() {
        let [values, _] = arrays();
        let lines = LinesAround::new((&values, 10), 22, 5, 2);
        assert_eq!(lines.at(Offset::new(0, 0)).line(1), [32, 33, 34, 35, 36]);
        assert_eq!(lines.at(Offset::new(2, -1)).line(1), [51, 52, 53, 54, 55]);
    }

    #[test]
    #[should_panic]
    fn there_must_be_columns_before_a_strip() {
        Strip::new([(&[0; 60], 10)], 21, 6, 2);
    }

    #[test]
    #[should_panic]
    fn there_must_be_rows_behind_a_strip() {
        Strip::new([(&[0; 60], 10)], 22, 6, 3);
    }

    #[test]
    #[should_panic]
    fn all_arrays_must_have_room_for_a_strip() {
        StripMut::new([(&mut [0; 60], 10), (&mut [0; 15], 10)], 6, 2);
    }

    #[test]
    #[should_panic]
    fn blocks_must_be_in_the_strip() {
        Strip::new([(&[0; 60], 10)], 22, 6, 2).block::<3>(4);
    }

    #[test]
    #[should_panic]
    fn changed_blocks_must_be_in_the_strip() {
        StripMut::new([(&mut [0; 60], 10)], 6, 2).block::<3>(4);
    }

    #[test]
    #[should_panic]
    fn changed_lines_must_be_in_the_strip() {
        StripMut::new([(&mut [0; 60], 10)], 6, 2).lines(0, 4, 3);
    }

    #[test]
    #[should_panic]
    fn lines_need_room_for_their_surroundings() {
        LinesAround::new((&[0; 60], 10), 22, 7, 2);
    }

    #[test]
    #[should_panic]
    fn the_last_line_must_fit() {
        Lines::new((&[0; 22], 10), 3, 3);
    }

    #[test]
    #[should_panic]
    fn there_is_no_line_after_the_last_one() {
        LinesMut::new((&mut [0; 100], 10), 3, 3).line(3);
    }

    #[test]
    #[should_panic]
    fn the_last_row_must_fit() {
        Rows::<_, 3>::new((&[0; 22], 10), 3);
    }

    #[test]
    #[should_panic]
    fn large_numbers_do_not_wrap() {
        Rows::<_, 1>::new((&[0; 22], usize::MAX), 3);
    }

    #[test]
    #[should_panic]
    fn there_is_no_row_after_the_last_one() {
        Rows::<_, 3>::new((&[0; 100], 10), 3).row(3);
    }

    #[test]
    #[should_panic]
    fn there_is_no_pair_after_the_last_one() {
        Rows::<_, 3>::new((&[0; 100], 10), 5).pairs()[1].row(2);
    }
}
