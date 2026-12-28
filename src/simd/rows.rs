//! Blocks in larger arrays, whose size is checked only once.

use std::marker::PhantomData;
use std::slice;

/// The rows of a block. Each has `W` values.
#[derive(Clone, Copy)]
pub(crate) struct Rows<'a, T, const W: usize> {
    start: *const T,
    stride: usize,
    height: usize,
    values: PhantomData<&'a [T]>,
}

/// The same for a block that can change.
pub(crate) struct RowsMut<'a, T, const W: usize> {
    start: *mut T,
    stride: usize,
    height: usize,
    values: PhantomData<&'a mut [T]>,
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
        Rows { start: values.as_ptr(), stride, height, values: PhantomData }
    }

    #[inline(always)]
    pub fn row(&self, y: usize) -> &'a [T; W] {
        assert!(y < self.height);
        // SAFETY: `new` checked that all rows are in the array, which lives long enough.
        unsafe { &*self.start.add(y * self.stride).cast() }
    }

    /// The first row of each pair, and the second one. A last row that is alone is left out.
    #[inline(always)]
    pub fn pairs(self) -> [Self; 2] {
        // These are some of the same rows, so they are in the array too.
        let starts = [self.start, self.start.wrapping_add(self.stride)];
        let (stride, height) = (self.stride.wrapping_mul(2), self.height / 2);
        starts.map(|start| Rows { start, stride, height, ..self })
    }
}

#[allow(unsafe_code)]
impl<'a, T, const W: usize> RowsMut<'a, T, W> {
    #[inline(always)]
    pub fn new((values, stride): (&'a mut [T], usize), height: usize) -> Self {
        assert!(is_large_enough(values.len(), stride, W, height));
        RowsMut { start: values.as_mut_ptr(), stride, height, values: PhantomData }
    }

    #[inline(always)]
    pub fn row(&mut self, y: usize) -> &mut [T; W] {
        assert!(y < self.height);
        // SAFETY: `new` checked that all rows are in the array. There cannot be a reference to
        // another row, because that would still borrow `self`.
        unsafe { &mut *self.start.add(y * self.stride).cast() }
    }

    /// The block for reading.
    #[inline(always)]
    pub fn as_rows(&self) -> Rows<'_, T, W> {
        Rows { start: self.start, stride: self.stride, height: self.height, values: PhantomData }
    }
}

/// A block with the 2 rows and columns around it on each side.
pub(crate) struct Surroundings<'a, T, const W: usize> {
    block: Rows<'a, T, W>,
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

    #[cfg(test)]
    pub fn position(self) -> (isize, isize) {
        (self.y, self.x)
    }
}

impl<'a, T: Copy, const W: usize> Surroundings<'a, T, W> {
    /// `place` is where the block starts in the array.
    #[inline(always)]
    pub fn new((values, stride): (&'a [T], usize), place: usize, height: usize) -> Self {
        let is_inside = (stride.checked_mul(2))
            .and_then(|rows| Some((rows.checked_add(2)?, rows.checked_add(W + 2)?)))
            .is_some_and(|(before, behind)| {
                place >= before
                    && place <= values.len()
                    && is_large_enough(values.len() - place, stride, behind, height)
            });
        assert!(is_inside);
        Surroundings { block: Rows::new((&values[place..], stride), height) }
    }

    /// The block itself.
    #[inline(always)]
    pub fn block(&self) -> Rows<'a, T, W> {
        self.block
    }

    /// The samples at a distance from those of the block.
    #[inline(always)]
    pub fn at(&self, offset: Offset) -> Rows<'a, T, W> {
        let distance = (offset.y * self.block.stride as isize).wrapping_add(offset.x);
        // `new` checked that these rows are in the array too, for all distances there are.
        Rows { start: self.block.start.wrapping_offset(distance), ..self.block }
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
        let mut rows = RowsMut::<_, 3>::new((&mut values, 10), 3);
        rows.row(1)[2] = 7;
        assert_eq!(values[10..14], [10, 11, 7, 13]);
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
        Rows::<_, 3>::new((&[0; 100], 10), 5).pairs()[0].row(2);
    }
}
