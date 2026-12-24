//! Prediction of blocks that are rotated, scaled or sheared.

use super::inter::{first_shift, Rounding, Source};
use crate::block::Mv;
use crate::header::WARP_PRECISION;
use crate::tables::interpolation::WARP_FILTERS;

const ONE: i32 = 1 << WARP_PRECISION;

/// A motion model that can be done as a horizontal and a vertical shear.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Warp {
    params: [i32; 6],
    alpha: i32,
    beta: i32,
    gamma: i32,
    delta: i32,
}

/// Finds a factor and a shift that replace a division.
fn resolve_divisor(divisor: i64) -> (i64, u32) {
    let size = divisor.unsigned_abs();
    let log2 = size.ilog2();
    let rest = size - (1 << log2);
    let index =
        if log2 > 8 { (rest + (1 << (log2 - 8) >> 1)) >> (log2 - 8) } else { rest << (8 - log2) };
    // 1 divided by a number from 1 to 2, in units of 1/16384
    let factor = ((1 << 22) + (256 + index) / 2) / (256 + index);
    (factor as i64 * divisor.signum(), log2 + 14)
}

/// Divides by a power of two. The result is rounded to the nearest number, and away from zero in
/// the middle.
fn round_signed(value: i64, shift: u32) -> i64 {
    ((value.abs() + (1 << shift >> 1)) >> shift) * value.signum()
}

impl Warp {
    /// Prepares a motion model. There is none if the block would be distorted too much.
    pub fn new(params: [i32; 6]) -> Option<Self> {
        if params[2] <= 0 {
            return None;
        }
        let clamp = |value: i64| value.clamp(-32768, 32767);
        let (factor, shift) = resolve_divisor(i64::from(params[2]));
        let wide = params.map(i64::from);
        let one = i64::from(ONE);
        // Coarser steps, so the filters change less often
        let reduce = |value: i64| (round_signed(clamp(value), 6) * 64) as i32;
        let alpha = reduce(wide[2] - one);
        let beta = reduce(wide[3]);
        let gamma = reduce(round_signed(wide[4] * one * factor, shift));
        let delta = reduce(wide[5] - round_signed(wide[3] * wide[4] * factor, shift) - one);
        let is_valid =
            4 * alpha.abs() + 7 * beta.abs() < ONE && 4 * gamma.abs() + 4 * delta.abs() < ONE;
        is_valid.then_some(Warp { params, alpha, beta, gamma, delta })
    }

    /// Finds the motion model that fits best to the motion of the blocks around. The position is
    /// that of the center of the block in samples. The samples have the row and column of another
    /// block, and of the place it comes from, in units of 1/8 sample.
    pub fn estimate(center: (usize, usize), mv: Mv, samples: &[[i32; 4]]) -> Option<Self> {
        const LIMIT: i32 = 256;
        let (y, x) = (center.0 as i32, center.1 as i32);
        let (mv_y, mv_x) = (i32::from(mv.row), i32::from(mv.col));
        let mut a = [[0i64; 2]; 2];
        let mut b_x = [0i64; 2];
        let mut b_y = [0i64; 2];
        let product = |a: i32, b: i32| i64::from(((a * b) >> 2) + (a + b));
        for sample in samples {
            let from_y = sample[0] - y * 8;
            let from_x = sample[1] - x * 8;
            let to_y = sample[2] - y * 8 - mv_y;
            let to_x = sample[3] - x * 8 - mv_x;
            if (from_x - to_x).abs() < LIMIT && (from_y - to_y).abs() < LIMIT {
                a[0][0] += product(from_x, from_x) + 8;
                a[0][1] += product(from_x, from_y) + 4;
                a[1][1] += product(from_y, from_y) + 8;
                b_x[0] += product(from_x, to_x) + 8;
                b_x[1] += product(from_y, to_x) + 4;
                b_y[0] += product(from_x, to_y) + 4;
                b_y[1] += product(from_y, to_y) + 8;
            }
        }
        let determinant = a[0][0] * a[1][1] - a[0][1] * a[0][1];
        if determinant == 0 {
            return None;
        }
        let (mut factor, shift) = resolve_divisor(determinant);
        let shift = if shift < WARP_PRECISION {
            factor <<= WARP_PRECISION - shift;
            0
        } else {
            shift - WARP_PRECISION
        };
        const RANGE: i64 = 1 << 13;
        let divide = |value: i64, middle: i32| {
            let product = i128::from(value) * i128::from(factor);
            let rounded = (product.abs() + (1 << shift >> 1)) >> shift;
            let rounded = rounded.min(i128::from(i64::MAX)) as i64 * product.signum() as i64;
            let middle = i64::from(middle);
            rounded.clamp(middle - RANGE + 1, middle + RANGE - 1) as i32
        };
        let mut params = [0; 6];
        params[2] = divide(a[1][1] * b_x[0] - a[0][1] * b_x[1], ONE);
        params[3] = divide(a[0][0] * b_x[1] - a[0][1] * b_x[0], 0);
        params[4] = divide(a[1][1] * b_y[0] - a[0][1] * b_y[1], 0);
        params[5] = divide(a[0][0] * b_y[1] - a[0][1] * b_y[0], ONE);
        // The vector is right for the center of the block.
        let offset = |mv: i32, factor_x: i32, factor_y: i32| {
            let moved = i64::from(x) * i64::from(factor_x) + i64::from(y) * i64::from(factor_y);
            let offset = i64::from(mv) * i64::from(ONE / 8) - moved;
            offset.clamp(-(1 << 23), (1 << 23) - 1) as i32
        };
        params[0] = offset(mv_x, params[2] - ONE, params[3]);
        params[1] = offset(mv_y, params[4], params[5] - ONE);
        Self::new(params)
    }

    /// Predicts a block, whose position and size are given in samples of the plane.
    #[allow(clippy::too_many_arguments)]
    pub fn predict<R: Rounding>(
        &self,
        source: &Source,
        (row, column): (usize, usize),
        (width, height): (usize, usize),
        (shift_x, shift_y): (usize, usize),
        bit_depth: u8,
        rounding: R,
        output: &mut [R::Sample],
        stride: usize,
    ) {
        for y in (0..height).step_by(8) {
            for x in (0..width).step_by(8) {
                let output = &mut output[y * stride + x..];
                let place = (row + y, column + x);
                let shifts = (shift_x, shift_y);
                self.predict_part(source, place, shifts, bit_depth, rounding, output, stride);
            }
        }
    }

    /// Predicts 8x8 samples.
    #[allow(clippy::too_many_arguments)]
    fn predict_part<R: Rounding>(
        &self,
        source: &Source,
        (row, column): (usize, usize),
        (shift_x, shift_y): (usize, usize),
        bit_depth: u8,
        rounding: R,
        output: &mut [R::Sample],
        stride: usize,
    ) {
        let params = self.params.map(i64::from);
        // Where the center comes from
        let x = ((column + 4) << shift_x) as i64;
        let y = ((row + 4) << shift_y) as i64;
        let from_x = (params[2] * x + params[3] * y + params[0]) >> shift_x;
        let from_y = (params[4] * x + params[5] * y + params[1]) >> shift_y;
        let whole = |position: i64| (position >> WARP_PRECISION) as isize;
        let part = |position: i64| (position & i64::from(ONE - 1)) as i32;
        let find_filter = |position: i32| &WARP_FILTERS[(((position + 512) >> 10) + 64) as usize];

        let mut buffer = [0; 15 * 15];
        let (rows, columns) = ((whole(from_y) - 7, 15), (whole(from_x) - 7, 15));
        let (input, input_stride) = source.fetch(rows, columns, &mut buffer);
        let shift = first_shift(bit_depth);
        let mut filtered = [[0i32; 8]; 15];
        for (i, (filtered, input)) in
            filtered.iter_mut().zip(input.chunks(input_stride)).enumerate()
        {
            let start = part(from_x) + self.beta * (i as i32 - 7);
            for (j, value) in filtered.iter_mut().enumerate() {
                let taps = find_filter(start + self.alpha * (j as i32 - 4));
                let samples = &input[j..j + 8];
                let sum: i32 =
                    samples.iter().zip(taps).map(|(&s, &t)| i32::from(s) * i32::from(t)).sum();
                *value = (sum + (1 << shift >> 1)) >> shift;
            }
        }
        for (i, output) in output.chunks_mut(stride).take(8).enumerate() {
            let start = part(from_y) + self.delta * (i as i32 - 4);
            for (j, value) in output[..8].iter_mut().enumerate() {
                let taps = find_filter(start + self.gamma * (j as i32 - 4));
                let sum = (0..8).map(|k| filtered[i + k][j] * i32::from(taps[k])).sum();
                *value = rounding.store(sum);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::tests::picture;
    use crate::grid::Grid;
    use crate::predict::inter::ToSamples;

    #[test]
    fn divisors() {
        assert_eq!(resolve_divisor(1), (16384, 14));
        assert_eq!(resolve_divisor(3), (10923, 15));
        assert_eq!(resolve_divisor(-65536), (-16384, 30));
        for divisor in [5, 77, 256, 1000, 123456789, 1 << 40] {
            let (factor, shift) = resolve_divisor(divisor);
            let quotient = factor as f64 / 2f64.powi(shift as i32) * divisor as f64;
            assert!((quotient - 1.0).abs() < 0.002);
        }
    }

    #[test]
    fn model_from_neighbors() {
        // All blocks move by the same vector, so there is only translation.
        let mv = Mv { row: 24, col: -40 };
        let samples = [[-104, 24, -80, -16], [24, -104, 48, -144], [-104, -104, -80, -144]];
        let warp = Warp::estimate((15, 15), mv, &samples).unwrap();
        for (param, expected) in warp.params[2..].iter().zip([ONE, 0, 0, ONE]) {
            assert!((param - expected).abs() < 600, "{:?}", warp.params);
        }
    }

    #[test]
    fn identity_copies_samples() {
        let mut samples = Grid::new(0..32, 0..32, 0);
        for row in 0..32 {
            for column in 0..32 {
                samples[(row, column)] = (row * 7 + column * 3) as u16;
            }
        }
        let warp = Warp::new([0, 0, ONE, 0, 0, ONE]).unwrap();
        let picture = picture(samples.clone(), 32, 32, 10);
        let source = Source::new(&picture, 0);
        let mut output = [0; 16 * 8];
        warp.predict(&source, (8, 8), (16, 8), (0, 0), 10, ToSamples::new(10), &mut output, 16);
        for (i, output) in output.chunks(16).enumerate() {
            assert_eq!(output, samples.row(8 + i, 8..24));
        }
    }
}
