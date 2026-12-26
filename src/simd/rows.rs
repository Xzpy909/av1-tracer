//! Blocks in larger arrays, whose size is checked only once.

use std::marker::PhantomData;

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
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_are_found() {
        let mut values: Vec<usize> = (0..23).collect();
        let rows = Rows::<_, 3>::new((&values, 10), 3);
        assert_eq!([rows.row(0), rows.row(2)], [&[0, 1, 2], &[20, 21, 22]]);
        let mut rows = RowsMut::<_, 3>::new((&mut values, 10), 3);
        rows.row(1)[2] = 7;
        assert_eq!(values[10..14], [10, 11, 7, 13]);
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
}
