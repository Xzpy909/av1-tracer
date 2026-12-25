//! Predicting color samples from the luma samples at the same place.

use crate::block::{BlockSize, TxSize};
use crate::grid::Grid;
use crate::header::FrameSize;

/// By how much luma samples differ from their average, for the area of a color transform.
pub(crate) struct LumaChanges {
    /// Row after row, in units of 1/8.
    values: [i32; 32 * 32],
    width: usize,
    height: usize,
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
    /// samples of that plane.
    pub fn new(
        luma: &Grid<u16>,
        (row, column): (usize, usize),
        size: TxSize,
        (shift_x, shift_y): (usize, usize),
        (end_y, end_x): (usize, usize),
    ) -> Self {
        let (width, height) = (size.width(), size.height());
        let mut values = [0i32; 32 * 32];
        let mut sum = 0;
        for y in 0..height {
            let luma_y = ((row * 4 + y) << shift_y).min(end_y - (1 << shift_y));
            for x in 0..width {
                let luma_x = ((column * 4 + x) << shift_x).min(end_x - (1 << shift_x));
                let mut total = 0;
                for dy in 0..=shift_y {
                    for dx in 0..=shift_x {
                        total += i32::from(luma[(luma_y + dy, luma_x + dx)]);
                    }
                }
                let value = total << (3 - shift_x - shift_y);
                values[y * width + x] = value;
                sum += value;
            }
        }
        let area_log2 = size.width_log2() + size.height_log2();
        let average = (sum + (1 << area_log2 >> 1)) >> area_log2;
        values[..width * height].iter_mut().for_each(|value| *value -= average);
        LumaChanges { values, width, height }
    }

    /// The differences row after row, in units of 1/8.
    pub fn values(&self) -> &[i32] {
        &self.values[..self.width * self.height]
    }

    /// Changes color samples by `alpha` / 8 times the difference.
    pub fn add(&self, alpha: i8, output: &mut [u16], stride: usize, bit_depth: u8) {
        let alpha = i32::from(alpha);
        let max = (1 << bit_depth) - 1;
        let rows = output.chunks_mut(stride).zip(self.values().chunks_exact(self.width));
        for (row, values) in rows {
            for (sample, value) in row.iter_mut().zip(values) {
                let change = alpha * value;
                // Rounded to the nearest number, and away from zero in the middle
                let change = ((change.abs() + 32) >> 6) * change.signum();
                *sample = (i32::from(*sample) + change).clamp(0, max) as u16;
            }
        }
    }
}
