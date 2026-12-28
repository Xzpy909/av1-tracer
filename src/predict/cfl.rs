//! Predicting color samples from the luma samples at the same place.

use crate::block::{BlockSize, TxSize};
use crate::grid::Grid;
use crate::header::FrameSize;
use crate::sample::Sample;

/// By how much luma samples differ from their average, for the area of a color transform.
pub(crate) struct LumaChanges {
    /// Row after row, in units of 1/8.
    values: [i16; 32 * 32],
    width: usize,
    height: usize,
}

impl Default for LumaChanges {
    fn default() -> Self {
        LumaChanges { values: [0; 32 * 32], width: 4, height: 4 }
    }
}

/// Where the luma samples of a block end. Behind the last transform that starts inside the frame,
/// there are none. The place of the block is in units of 4 luma samples.
pub(crate) fn luma_end(
    (row, column): (usize, usize),
    size: BlockSize,
    tx_size: TxSize,
    frame_size: &FrameSize,
) -> (usize, usize) {
    let end = |start: usize, count: usize, step: usize, limit: usize| {
        (start + (limit - start).div_ceil(step) * step).min(start + count) * 4
    };
    (
        end(row, size.height4(), tx_size.height4(), frame_size.mi_rows),
        end(column, size.width4(), tx_size.width4(), frame_size.mi_cols),
    )
}

impl LumaChanges {
    /// Looks at the luma samples for an area of a color plane, whose place is in units of 4
    /// samples of that plane. `end` is where the luma samples end.
    pub fn update<T: Sample>(
        &mut self,
        luma: &Grid<T>,
        (row, column): (usize, usize),
        size: TxSize,
        (shift_x, shift_y): (usize, usize),
        end: (usize, usize),
    ) {
        (self.width, self.height) = (size.width(), size.height());
        let (width, height) = (self.width, self.height);
        let count = |start: usize, end: usize, shift: usize, limit: usize| {
            (end >> shift).saturating_sub(start * 4).clamp(1, limit)
        };
        let (rows, columns) =
            (count(row, end.0, shift_y, height), count(column, end.1, shift_x, width));
        let mut sum = 0;
        for y in 0..rows {
            let luma_row = |y: usize| {
                let start = (column * 4) << shift_x;
                luma.row(y, start..start + (columns << shift_x))
            };
            let first = (row * 4 + y) << shift_y;
            let (upper, lower) = (luma_row(first), luma_row(first + shift_y));
            let output = &mut self.values[y * width..][..width];
            // Samples count twice where there is only one row or column of them.
            if shift_x > 0 {
                let pairs = upper.chunks_exact(2).zip(lower.chunks_exact(2));
                for (value, (upper, lower)) in output.iter_mut().zip(pairs) {
                    let samples = [upper[0], upper[1], lower[0], lower[1]].map(T::to_i16);
                    *value = samples.iter().sum::<i16>() << 1;
                }
            } else {
                for (value, (upper, lower)) in output.iter_mut().zip(upper.iter().zip(lower)) {
                    *value = (upper.to_i16() + lower.to_i16()) << 2;
                }
            }
            // Behind the end, the last one is repeated.
            let last = output[columns - 1];
            output[columns..].fill(last);
            sum += output.iter().map(|&value| i32::from(value)).sum::<i32>();
        }
        for y in rows..height {
            self.values.copy_within((rows - 1) * width..rows * width, y * width);
        }
        if rows < height {
            let last = &self.values[(rows - 1) * width..rows * width];
            sum += last.iter().map(|&value| i32::from(value)).sum::<i32>() * (height - rows) as i32;
        }
        let area_log2 = size.width_log2() + size.height_log2();
        let average = ((sum + (1 << area_log2 >> 1)) >> area_log2) as i16;
        self.values[..width * height].iter_mut().for_each(|value| *value -= average);
    }

    /// The differences row after row, in units of 1/8.
    pub fn values(&self) -> &[i16] {
        &self.values[..self.width * self.height]
    }

    /// Changes color samples by `alpha` / 8 times the difference.
    pub fn add<T: Sample>(&self, alpha: i8, output: &mut [T], stride: usize, bit_depth: u8) {
        let alpha = i32::from(alpha);
        let max = (1 << bit_depth) - 1;
        let rows = output.chunks_mut(stride).zip(self.values().chunks_exact(self.width));
        for (row, values) in rows {
            for (sample, &value) in row.iter_mut().zip(values) {
                let change = alpha * i32::from(value);
                // Rounded to the nearest number, and away from zero in the middle
                let change = ((change.abs() + 32) >> 6) * change.signum();
                *sample = T::new((sample.to_i32() + change).clamp(0, max));
            }
        }
    }
}
