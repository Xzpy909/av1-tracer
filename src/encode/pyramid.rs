//! Copies of the luma plane with 8 bits per sample in several sizes, for finding motion quickly.

use crate::grid::Grid;
use crate::header::FrameSize;

/// How far the samples at the edges are repeated outside of a plane.
pub(super) const BORDER: usize = 96;

/// A plane with a border around it.
pub(super) struct SmallPlane {
    data: Vec<u8>,
    pub stride: usize,
    pub width: usize,
    pub height: usize,
}

/// The luma plane of a frame, and copies that are 2, 4 and 8 times smaller.
pub(super) struct Pyramid {
    pub planes: [SmallPlane; 4],
}

impl SmallPlane {
    /// Makes a plane. `fill` writes the samples of a row.
    fn new(width: usize, height: usize, mut fill: impl FnMut(usize, &mut [u8])) -> Self {
        let stride = width + 2 * BORDER;
        let mut data = vec![0; stride * (height + 2 * BORDER)];
        for (y, row) in data.chunks_exact_mut(stride).skip(BORDER).take(height).enumerate() {
            fill(y, &mut row[BORDER..BORDER + width]);
            let (first, last) = (row[BORDER], row[BORDER + width - 1]);
            row[..BORDER].fill(first);
            row[BORDER + width..].fill(last);
        }
        let last = BORDER + height - 1;
        for y in 0..BORDER {
            data.copy_within(BORDER * stride..(BORDER + 1) * stride, y * stride);
            data.copy_within(last * stride..(last + 1) * stride, (last + 1 + y) * stride);
        }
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
    fn half(&self) -> Self {
        SmallPlane::new(self.width.div_ceil(2), self.height.div_ceil(2), |y, output| {
            let above = self.tail(2 * y as isize, 0)[..2 * output.len()].chunks_exact(2);
            let below = self.tail(2 * y as isize + 1, 0)[..2 * output.len()].chunks_exact(2);
            for (output, (above, below)) in output.iter_mut().zip(above.zip(below)) {
                let sum = u16::from(above[0]) + u16::from(above[1]);
                *output = ((sum + u16::from(below[0]) + u16::from(below[1]) + 2) >> 2) as u8;
            }
        })
    }
}

impl Pyramid {
    /// Takes the luma plane of a frame, which can be larger than the frame itself.
    pub fn new(luma: &Grid<u16>, size: &FrameSize, bit_depth: u8) -> Self {
        let shift = bit_depth - 8;
        let full = SmallPlane::new(size.width, size.height, |y, output| {
            for (output, &sample) in output.iter_mut().zip(luma.row(y, 0..size.width)) {
                *output = (sample >> shift) as u8;
            }
        });
        let half = full.half();
        let quarter = half.half();
        let eighth = quarter.half();
        Pyramid { planes: [full, half, quarter, eighth] }
    }
}

/// The sum of the absolute differences between two blocks. The width must be 4, 8, or a multiple of
/// 16.
pub(super) fn difference(
    (a, a_stride): (&[u8], usize),
    (b, b_stride): (&[u8], usize),
    (width, height): (usize, usize),
) -> u32 {
    match width {
        4 => rows::<4>((a, a_stride), (b, b_stride), width, height),
        8 => rows::<8>((a, a_stride), (b, b_stride), width, height),
        _ => rows::<16>((a, a_stride), (b, b_stride), width, height),
    }
}

/// Compares `N` samples at a time.
#[inline(never)]
fn rows<const N: usize>(
    (a, a_stride): (&[u8], usize),
    (b, b_stride): (&[u8], usize),
    width: usize,
    height: usize,
) -> u32 {
    let mut total = 0;
    for y in 0..height {
        let a = &a[y * a_stride..][..width];
        let b = &b[y * b_stride..][..width];
        for (a, b) in a.chunks_exact(N).zip(b.chunks_exact(N)) {
            // The compiler has a fast instruction for this sum.
            total += (0..N).map(|i| u32::from(a[i].abs_diff(b[i]))).sum::<u32>();
        }
    }
    total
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
        let pyramid = Pyramid::new(&samples, &FrameSize::new(21, 13), 10);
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
    }
}
