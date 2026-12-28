//! Super-resolution: widens frames that were coded with fewer columns.

use crate::draw::Drawing;
use crate::grid::{Grid, GridMut};
use crate::sample::Sample;
use crate::tables::interpolation::UPSCALE_FILTERS;
use std::ops::Range;

/// Positions are in units of 1/16384 sample.
const SCALE_BITS: u32 = 14;
const ONE: i32 = 1 << SCALE_BITS;

/// Widens some rows of a plane to the final width of the frame.
pub(super) fn upscale<T: Sample>(
    drawing: &Drawing<T>,
    plane: usize,
    input: &Grid<T>,
    output: &mut GridMut<T>,
    rows: Range<usize>,
) {
    let size = &drawing.header.size;
    let max = (1 << drawing.sequence.info.bit_depth) - 1;
    let (shift_x, shift_y) = drawing.shifts(plane);
    let narrow = (size.width + shift_x) >> shift_x;
    let (wide, _) = size.plane_size(shift_x, shift_y);
    // The samples behind the edge of the frame are used too, up to a multiple of 8.
    let available = (size.mi_cols * 4) >> shift_x;

    let (narrow, wide_size) = (narrow as i32, wide as i32);
    let step = ((narrow << SCALE_BITS) + wide_size / 2) / wide_size;
    let error = wide_size * step - (narrow << SCALE_BITS);
    let start = (-((wide_size - narrow) << (SCALE_BITS - 1)) + wide_size / 2) / wide_size
        + (1 << 7)
        - error / 2;
    let start = (start & (ONE - 1)) - ONE;

    // The row with copies of the first and last sample on both sides
    let mut padded = vec![T::default(); available + 16];
    for y in rows {
        let row = input.row(y, 0..available);
        padded[..8].fill(row[0]);
        padded[8..8 + available].copy_from_slice(row);
        padded[8 + available..].fill(row[available - 1]);
        for (x, output) in output.row_mut(y, 0..wide).iter_mut().enumerate() {
            let position = start + x as i32 * step;
            let first = ((position >> SCALE_BITS) + 8 - 3).clamp(0, available as i32 + 8);
            let taps = &UPSCALE_FILTERS[((position & (ONE - 1)) >> 8) as usize];
            let samples = &padded[first as usize..][..8];
            let sum: i32 = samples.iter().zip(taps).map(|(&s, &t)| s.to_i32() * i32::from(t)).sum();
            *output = T::new(((sum + 64) >> 7).clamp(0, max));
        }
    }
}
