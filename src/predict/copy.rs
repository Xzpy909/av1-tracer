//! Copying a block from another place in the same frame.

use crate::block::Mv;
use crate::sample::Sample;
use std::ops::Range;

/// Where the samples of a block in one plane come from.
#[derive(Clone, Copy)]
pub(crate) struct CopySource {
    row: usize,
    column: usize,
    width: usize,
    height: usize,
    /// Color planes can be copied from places between two rows or columns: 1 if so, and 0
    /// otherwise.
    half_y: usize,
    half_x: usize,
}

impl CopySource {
    /// Takes the position and the size of a block in samples of its plane, and how much smaller
    /// the plane is than luma, as powers of two.
    pub fn new(
        (row, column): (usize, usize),
        (width, height): (usize, usize),
        mv: Mv,
        (shift_x, shift_y): (usize, usize),
    ) -> Self {
        // In units of 1/16 sample
        let (y, x) = ((2 * i32::from(mv.row)) >> shift_y, (2 * i32::from(mv.col)) >> shift_x);
        CopySource {
            row: row.wrapping_add_signed((y >> 4) as isize),
            column: column.wrapping_add_signed((x >> 4) as isize),
            width,
            height,
            half_y: usize::from(y & 8 != 0),
            half_x: usize::from(x & 8 != 0),
        }
    }

    /// The rows that are needed.
    pub fn rows(&self) -> Range<usize> {
        self.row..self.row + self.height + self.half_y
    }

    /// The columns that are needed.
    pub fn columns(&self) -> Range<usize> {
        self.column..self.column + self.width + self.half_x
    }

    /// Whether samples have to be calculated, because the place lies between two rows or columns.
    pub fn is_between(&self) -> bool {
        self.half_y + self.half_x > 0
    }

    /// Gives the samples of the block. `samples` are those of all rows and columns that are
    /// needed.
    pub fn draw<T: Sample>(&self, samples: &[T], output: &mut [T], stride: usize) {
        let stride_in = self.width + self.half_x;
        for (y, output) in output.chunks_mut(stride).take(self.height).enumerate() {
            let above = &samples[y * stride_in..][..stride_in];
            if !self.is_between() {
                output[..self.width].copy_from_slice(above);
                continue;
            }
            let below = &samples[(y + self.half_y) * stride_in..][..stride_in];
            for (x, output) in output[..self.width].iter_mut().enumerate() {
                let right = x + self.half_x;
                let corners = [above[x], above[right], below[x], below[right]];
                *output = T::new((corners.map(T::to_i32).iter().sum::<i32>() + 2) >> 2);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Copies a block with 2x2 samples whose vector is `mv`, from a plane with half of the size.
    fn copy(mv: Mv) -> [u16; 4] {
        let source = CopySource::new((8, 8), (2, 2), mv, (1, 1));
        let sample = |row: usize, column: usize| (100 * row + 10 * column) as u16;
        let samples: Vec<u16> = source
            .rows()
            .flat_map(|row| source.columns().map(move |column| sample(row, column)))
            .collect();
        let mut output = [0; 4];
        source.draw(&samples, &mut output, 2);
        output
    }

    #[test]
    fn color_can_lie_between_samples() {
        assert_eq!(copy(Mv::new(-4 * 8, -2 * 8)), [670, 680, 770, 780]);
        assert_eq!(copy(Mv::new(-4 * 8, -3 * 8)), [665, 675, 765, 775]);
        assert_eq!(copy(Mv::new(-5 * 8, 2 * 8)), [640, 650, 740, 750]);
        assert_eq!(copy(Mv::new(-5 * 8, -3 * 8)), [615, 625, 715, 725]);
    }
}
