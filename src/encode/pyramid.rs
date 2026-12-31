//! Copies of the luma plane with 8 bits per sample in several sizes, for finding motion quickly.

use crate::grid::Grid;
use crate::header::FrameSize;
use crate::simd::{dispatch, Rows, Simd};
use crate::threads::Threads;

/// How far the samples at the edges are repeated outside of a plane.
pub(super) const BORDER: usize = 96;

/// Each thread makes so many rows at once.
const ROWS: usize = 64;

/// A plane with a border around it.
pub(super) struct SmallPlane {
    data: Vec<u8>,
    pub stride: usize,
    pub width: usize,
    pub height: usize,
}

/// The luma plane of a frame, and copies that are 2, 4, 8 and 16 times smaller.
pub(super) struct Pyramid {
    pub planes: [SmallPlane; 5],
}

impl SmallPlane {
    /// Makes a plane. `fill` writes the samples of a row.
    fn new(
        (width, height): (usize, usize),
        threads: &Threads,
        fill: impl Fn(usize, &mut [u8]) + Sync,
    ) -> Self {
        let stride = width + 2 * BORDER;
        let mut data = vec![0; stride * (height + 2 * BORDER)];
        let (above, inside) = data.split_at_mut(BORDER * stride);
        let (inside, below) = inside.split_at_mut(height * stride);
        threads.fill_rows(inside, stride, ROWS, |y, row| {
            fill(y, &mut row[BORDER..BORDER + width]);
            let (first, last) = (row[BORDER], row[BORDER + width - 1]);
            row[..BORDER].fill(first);
            row[BORDER + width..].fill(last);
        });
        let (first, last) = (&inside[..stride], &inside[(height - 1) * stride..]);
        above.chunks_exact_mut(stride).for_each(|row| row.copy_from_slice(first));
        below.chunks_exact_mut(stride).for_each(|row| row.copy_from_slice(last));
        SmallPlane { data, stride, width, height }
    }

    /// The samples from a position on, which may lie in the border.
    #[inline]
    pub fn tail(&self, row: isize, column: isize) -> &[u8] {
        let border = BORDER as isize;
        &self.data[((row + border) * self.stride as isize + column + border) as usize..]
    }

    /// Whether a block is inside of the plane and its border. The block has a position and a size,
    /// and needs some more samples on each side.
    #[inline]
    pub fn has_block(
        &self,
        (row, column): (isize, isize),
        (width, height): (usize, usize),
        more: usize,
    ) -> bool {
        let is_inside = |start: isize, length: usize, end: usize| {
            start >= more as isize - BORDER as isize
                && start + (length + more) as isize <= (end + BORDER) as isize
        };
        is_inside(row, height, self.height) && is_inside(column, width, self.width)
    }

    /// The same plane in half of the size. Each sample is the average of four.
    fn half(&self, threads: &Threads) -> Self {
        let size = (self.width.div_ceil(2), self.height.div_ceil(2));
        SmallPlane::new(size, threads, |y, output| {
            let [above, below] = [0, 1].map(|i| self.tail((2 * y + i) as isize, 0));
            average(above, below, output);
        })
    }
}

impl Pyramid {
    /// Takes the luma plane of a frame, which can be larger than the frame itself.
    pub fn new(luma: &Grid<u16>, size: &FrameSize, bit_depth: u8, threads: &Threads) -> Self {
        let shift = bit_depth - 8;
        let full = SmallPlane::new((size.width, size.height), threads, |y, output| {
            to_bytes(luma.row(y, 0..size.width), shift.into(), output);
        });
        let half = full.half(threads);
        let quarter = half.half(threads);
        let eighth = quarter.half(threads);
        let sixteenth = eighth.half(threads);
        Pyramid { planes: [full, half, quarter, eighth, sixteenth] }
    }
}

/// Samples, and the distance between their rows.
pub(super) type Samples<'a> = (&'a [u8], usize);

dispatch! {
    /// Drops the lowest bits of samples.
    fn to_bytes(samples: &[u16], shift: u32, output: &mut [u8]) = to_bytes_with;

    /// Makes one sample from each two in two rows.
    fn average(above: &[u8], below: &[u8], output: &mut [u8]) = average_with;

    /// The sum of the absolute differences between two blocks. The width is 4, 8, 16, 32 or 64, and
    /// the height is even.
    pub(super) fn difference(
        a: Samples,
        b: Samples,
        size: (usize, usize),
    ) -> u32 = difference_of_any_width;

    /// The same for a block with 16x16 samples and the average of two others.
    pub(super) fn difference_from_average(
        samples: Samples,
        others: [Samples; 2],
    ) -> u32 = difference_from_average_with;
}

/// The compiler turns this into vector instructions.
#[inline(always)]
fn to_bytes_with(_: impl Simd, samples: &[u16], shift: u32, output: &mut [u8]) {
    for (output, &sample) in output.iter_mut().zip(samples) {
        *output = (sample >> shift) as u8;
    }
}

/// The same here
#[inline(always)]
fn average_with(_: impl Simd, above: &[u8], below: &[u8], output: &mut [u8]) {
    let pairs = above.as_chunks::<2>().0.iter().zip(below.as_chunks::<2>().0);
    for (output, (above, below)) in output.iter_mut().zip(pairs) {
        let sum = u16::from(above[0]) + u16::from(above[1]);
        *output = ((sum + u16::from(below[0]) + u16::from(below[1]) + 2) >> 2) as u8;
    }
}

#[inline(always)]
pub(super) fn difference_of_any_width<S: Simd>(
    simd: S,
    a: Samples,
    b: Samples,
    (width, height): (usize, usize),
) -> u32 {
    match width {
        4 => add_up::<S, 4>(simd, a, b, height),
        8 => add_up::<S, 8>(simd, a, b, height),
        16 => add_up::<S, 16>(simd, a, b, height),
        32 => add_up::<S, 32>(simd, a, b, height),
        _ => add_up::<S, 64>(simd, a, b, height),
    }
}

/// The same for a block and four others.
#[inline(always)]
pub(super) fn differences_of_any_width<S: Simd>(
    simd: S,
    block: Samples,
    others: [Samples; 4],
    (width, height): (usize, usize),
) -> [u32; 4] {
    match width {
        4 => add_up_four::<S, 4>(simd, block, others, height),
        8 => add_up_four::<S, 8>(simd, block, others, height),
        16 => add_up_four::<S, 16>(simd, block, others, height),
        32 => add_up_four::<S, 32>(simd, block, others, height),
        _ => add_up_four::<S, 64>(simd, block, others, height),
    }
}

#[inline(always)]
fn add_up_four<S: Simd, const W: usize>(
    simd: S,
    block: Samples,
    others: [Samples; 4],
    height: usize,
) -> [u32; 4] {
    let others = others.map(|other| Rows::new(other, height));
    simd.add_up_four_differences(Rows::<_, W>::new(block, height), others, height)
}

#[inline(always)]
fn add_up<S: Simd, const W: usize>(simd: S, a: Samples, b: Samples, height: usize) -> u32 {
    simd.add_up_differences(Rows::<_, W>::new(a, height), Rows::new(b, height), height)
}

#[inline(always)]
fn difference_from_average_with<S: Simd>(simd: S, samples: Samples, [a, b]: [Samples; 2]) -> u32 {
    let (a, b) = (Rows::<_, 16>::new(a, 16), Rows::<_, 16>::new(b, 16));
    let mut average = [[0; 16]; 16];
    // The compiler finds the instructions for this.
    for (y, output) in average.iter_mut().enumerate() {
        for ((output, &a), &b) in output.iter_mut().zip(a.row(y)).zip(b.row(y)) {
            *output = ((u16::from(a) + u16::from(b) + 1) >> 1) as u8;
        }
    }
    add_up::<S, 16>(simd, samples, (average.as_flattened(), 16), 16)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::tests::Random;

    #[test]
    fn edges_are_repeated() {
        let mut samples = Grid::new(0..16, 0..24, 0);
        for y in 0..16 {
            for x in 0..24 {
                samples[(y, x)] = 4 * (10 * y + x) as u16;
            }
        }
        let pyramid = Pyramid::new(&samples, &FrameSize::new(21, 13), 10, &Threads::new(1));
        let plane = &pyramid.planes[0];
        assert_eq!((plane.width, plane.height), (21, 13));
        assert_eq!(plane.tail(3, 5)[..2], [35, 36]);
        assert_eq!(plane.tail(-7, -9)[0], 0);
        assert_eq!(plane.tail(5, 20)[..3], [70; 3]);
        assert_eq!(plane.tail(12 + BORDER as isize, 2)[0], 122);
        // Blocks with 16x8 samples in the corners, and those that are one sample further outside
        let (last, border) =
            ((13 + BORDER as isize - 8, 21 + BORDER as isize - 16), BORDER as isize);
        for (place, is_inside) in [
            ((-border, -border), true),
            ((-border - 1, 0), false),
            ((0, -border - 1), false),
            (last, true),
            ((last.0 + 1, 0), false),
            ((0, last.1 + 1), false),
        ] {
            assert_eq!(plane.has_block(place, (16, 8), 0), is_inside, "{place:?}");
        }
        assert!(!plane.has_block(last, (16, 8), 1) && plane.has_block((0, 0), (16, 8), 1));
        let half = &pyramid.planes[1];
        assert_eq!((half.width, half.height), (11, 7));
        // The averages of 0, 1, 10, 11 and of 120, 121 and the row below, which repeats them
        assert_eq!((half.tail(0, 0)[0], half.tail(6, 0)[0]), (6, 121));
    }

    #[test]
    fn differences_are_exact() {
        let mut random = Random::new(1);
        let mut samples = || (0..70 * 64).map(|_| random.below(256) as u8).collect::<Vec<_>>();
        let (a, b) = (samples(), samples());
        for (width, height) in [(4, 8), (8, 4), (16, 16), (32, 8), (64, 64)] {
            let mut expected = 0;
            for (y, x) in (0..height).flat_map(|y| (0..width).map(move |x| (y, x))) {
                expected += u32::from(a[y * 70 + x].abs_diff(b[y * 64 + x]));
            }
            assert_eq!(difference((&a, 70), (&b, 64), (width, height)), expected);
        }
        let mut expected = 0;
        for (y, x) in (0..16).flat_map(|y| (0..16).map(move |x| (y, x))) {
            let [first, second] = [&a, &b].map(|other| u16::from(other[y * 65 + x + 1]));
            expected += u32::from(u16::from(a[y * 70 + x]).abs_diff((first + second).div_ceil(2)));
        }
        let others = [(&a[1..], 65), (&b[1..], 65)];
        assert_eq!(difference_from_average((&a, 70), others), expected);
    }
}
