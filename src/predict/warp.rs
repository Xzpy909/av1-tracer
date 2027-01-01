//! Prediction of blocks that are rotated, scaled or sheared.

use super::inter::{first_shift, Limit, Source};
use crate::block::Mv;
use crate::header::WARP_PRECISION;
use crate::sample::Sample;
use crate::simd::{dispatch, Aligned, Ints, Rows, RowsMut, Short, Shorts, Simd};
use crate::tables::interpolation::WARP_FILTERS;

const ONE: i32 = 1 << WARP_PRECISION;

/// The filters, and behind them some that are never used. So each byte is the number of a filter.
static FILTERS: Aligned<[[i16; 8]; 256]> = {
    let mut filters = [[0; 8]; 256];
    let mut i = 0;
    while i < WARP_FILTERS.len() {
        filters[i] = WARP_FILTERS[i];
        i += 1;
    }
    Aligned(filters)
};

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

    /// How far a luma sample moves, in units of 1/16 sample.
    pub fn motion_at(&self, (row, column): (usize, usize)) -> Mv {
        let params = self.params.map(i64::from);
        let (y, x) = (row as i64, column as i64);
        let one = i64::from(ONE);
        let row = params[4] * x + (params[5] - one) * y + params[1];
        let column = (params[2] - one) * x + params[3] * y + params[0];
        let [row, col] = [row, column].map(|distance| {
            let distance = (distance + one / 32) >> (WARP_PRECISION - 4);
            distance.clamp(i16::MIN.into(), i16::MAX.into()) as i16
        });
        Mv { row, col }
    }

    /// Predicts a block, whose position and size are given in samples of the plane.
    #[allow(clippy::too_many_arguments)]
    pub fn predict<T: Sample, R: Limit>(
        &self,
        source: &mut Source<T>,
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
                self.predict_part::<T, R>(
                    source, place, shifts, bit_depth, rounding, output, stride,
                );
            }
        }
    }

    /// Predicts 8x8 samples.
    #[allow(clippy::too_many_arguments)]
    fn predict_part<T: Sample, R: Limit>(
        &self,
        source: &mut Source<T>,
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
        let mut buffer = [T::default(); 15 * 15];
        let (rows, columns) = ((whole(from_y) - 7, 15), (whole(from_x) - 7, 15));
        let input = source.fetch(rows, columns, &mut buffer);
        let (part_x, part_y) = (part(from_x), part(from_y));
        let starts = (
            [part_x - 7 * self.beta - 4 * self.alpha, self.beta, self.alpha],
            [part_y - 4 * self.delta - 4 * self.gamma, self.delta, self.gamma],
        );
        shear(input, starts, first_shift(bit_depth), rounding, output, stride);
    }
}

/// Where the filter of a sample is in the table: the value for the first one, and what each row
/// and each column adds.
type Shear = [i32; 3];

dispatch! {
    /// Filters 15x15 samples in both directions, so 8x8 are left. `shift` is the number of bits
    /// that are removed in between.
    fn shear[T: Sample, R: Limit](
        input: (&[T], usize),
        shears: (Shear, Shear),
        shift: u32,
        rounding: R,
        output: &mut [R::Sample],
        stride: usize,
    ) = shear_twice;
}

#[inline(always)]
fn shear_twice<S: Simd, T: Sample, R: Limit>(
    simd: S,
    input: (&[T], usize),
    (across, down): (Shear, Shear),
    shift: u32,
    rounding: R,
    output: &mut [R::Sample],
    stride: usize,
) {
    // Each half of a vector has its own row.
    let simd = simd.eight();
    let input = Rows::<_, 15>::new(input, 15);
    // Each row has the results for a column.
    let mut columns = Aligned([[0i16; 16]; 8]);
    let filters = find_filters::<_, 16>(simd, across);
    for (x, column) in columns.iter_mut().enumerate() {
        let mut sums = [simd.ints(0); 8];
        for (y, sums) in sums.iter_mut().enumerate() {
            // The row in the middle is there twice.
            let samples = [&input.row(y)[x..], &input.row(y + 7)[x..]];
            *sums = multiply(simd, samples, [filters[x][y], filters[x][y + 7]]);
        }
        let results = add_up(sums, (1 << shift >> 1, shift));
        results.store_rows(&mut RowsMut::<_, 8>::new((column, 7), 2), 0);
    }
    let mut output = RowsMut::<_, 8>::new((output, stride), 8);
    let filters = find_filters::<_, 8>(simd, down);
    for y in (0..8).step_by(2) {
        let mut sums = [simd.ints(0); 8];
        for (x, sums) in sums.iter_mut().enumerate() {
            let samples = [&columns[x][y..], &columns[x][y + 1..]];
            *sums = multiply(simd, samples, [filters[x][y], filters[x][y + 1]]);
        }
        rounding.limit(simd, add_up(sums, rounding.steps())).store_rows(&mut output, y);
    }
}

/// The numbers of the filters for some rows of each column.
#[inline(always)]
fn find_filters<S: Simd, const ROWS: usize>(
    simd: S,
    [start, for_row, for_column]: Shear,
) -> [[i32; ROWS]; 8] {
    let mut numbers = [[0; ROWS]; 8];
    let rows = simd.load_ints(&[0, 1, 2, 3, 4, 5, 6, 7]) * for_row;
    for (x, numbers) in numbers.iter_mut().enumerate() {
        let start = start + x as i32 * for_column + (64 << 10) + 512;
        for (i, numbers) in numbers.chunks_exact_mut(S::LANES).enumerate() {
            let positions = rows + simd.ints(start + (i * S::LANES) as i32 * for_row);
            positions.shift_right(10).store(numbers);
        }
    }
    numbers
}

/// Multiplies the first 8 numbers of two arrays with the factors of a filter for each. The sums of
/// the results are the filtered samples.
#[inline(always)]
fn multiply<S: Simd, T: Short>(simd: S, samples: [&[T]; 2], filters: [i32; 2]) -> S::Ints {
    let samples = samples.map(|samples| samples.first_chunk().expect("there are enough samples"));
    let taps = filters.map(|number| &FILTERS[usize::from(number as u8)]);
    simd.load_parts(&samples).multiply_pairs(simd.load_parts(&taps))
}

/// Adds up the numbers of each vector. `steps` says what is added to the sums, and by how many bits
/// the results are shifted.
#[inline(always)]
fn add_up<V: Ints>(sums: [V; 8], (offset, shift): (i32, u32)) -> V::Shorts {
    let [a, b, c, d, e, f, g, h] = sums;
    let first = a.add_neighbors(b).add_neighbors(c.add_neighbors(d));
    let last = e.add_neighbors(f).add_neighbors(g.add_neighbors(h));
    first.offset(offset).shift_right(shift).pack(last.offset(offset).shift_right(shift))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::tests::Random;
    use crate::frame::tests::picture;
    use crate::grid::Grid;
    use crate::predict::inter::{to_i16, ToPrediction, ToSamples};
    use crate::simd::{with_all_vectors, Portable};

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
        let picture = picture::<u16>(samples.clone(), 32, 32, 10);
        let mut source = Source::new(&picture, 0);
        let mut output = [0; 16 * 8];
        warp.predict::<u16, _>(
            &mut source,
            (8, 8),
            (16, 8),
            (0, 0),
            10,
            ToSamples::new(10),
            &mut output,
            16,
        );
        for (i, output) in output.chunks(16).enumerate() {
            assert_eq!(output, samples.row(8 + i, 8..24));
        }
    }

    #[test]
    fn motion_of_samples() {
        // Everything moves down by 2 samples and to the left by 3, and rows become longer.
        let warp = Warp::new([-3 * ONE, 2 * ONE, ONE + ONE / 64, 0, 0, ONE]).unwrap();
        assert_eq!(warp.motion_at((100, 0)), Mv { row: 32, col: -48 });
        assert_eq!(warp.motion_at((7, 640)), Mv { row: 32, col: 112 });
    }

    /// Filters one sample after the other, like the specification.
    fn slow_shear<R: Limit>(
        input: &[u16],
        stride: usize,
        (across, down): (Shear, Shear),
        shift: u32,
        rounding: R,
    ) -> Vec<R::Sample> {
        let taps = |[start, for_row, for_column]: Shear, y: usize, x: usize| {
            let position = start + y as i32 * for_row + x as i32 * for_column;
            WARP_FILTERS[(((position + 512) >> 10) + 64) as usize].map(i32::from)
        };
        let filtered = |y: usize, x: usize| {
            let samples = input[y * stride + x..].iter().map(|&sample| i32::from(sample));
            let sum: i32 = samples.zip(taps(across, y, x)).map(|(a, b)| a * b).sum();
            (sum + (1 << shift >> 1)) >> shift
        };
        let (offset, last_shift) = rounding.steps();
        let mut output = vec![R::Sample::default(); 64];
        for (i, output) in output.chunks_mut(8).enumerate() {
            for (x, output) in output.iter_mut().enumerate() {
                let sum: i32 = (0..8).map(|k| filtered(i + k, x) * taps(down, i, x)[k]).sum();
                *output = R::Sample::from_i16(to_i16((sum + offset) >> last_shift));
            }
            let simd = Portable::<4>;
            rounding.limit(simd, simd.load_shorts::<_, 8>(output)).store::<_, 8>(output);
        }
        output
    }

    #[test]
    fn matches_formula() {
        fn check<S: Simd, R: Limit>(
            simd: S,
            input: &[u16],
            shears: (Shear, Shear),
            shift: u32,
            rounding: R,
        ) {
            let mut output = [R::Sample::default(); 8 * 11];
            shear_twice(simd, (input, 17), shears, shift, rounding, &mut output, 11);
            let expected = slow_shear(input, 17, shears, shift, rounding);
            for (output, expected) in output.chunks(11).zip(expected.chunks(8)) {
                assert!(output[..8].iter().zip(expected).all(|(a, b)| a.to_i16() == b.to_i16()));
                assert!(output[8..].iter().all(|value| value.to_i16() == 0));
            }
        }

        let mut random = Random::new(1);
        for i in 0..200 {
            let bit_depth = [8, 10, 12][i % 3];
            let max = (1 << bit_depth) - 1;
            // Mostly extreme values
            let mut sample = || [0, 0, max, max, random.below(max + 1)][random.below(5)] as u16;
            let input: Vec<_> = (0..15 * 17).map(|_| sample()).collect();
            let mut shear = |rows: i32, row: i32| {
                // Rows and columns are counted from the center.
                let mut step = |limit: i32| (random.below(2 * limit as usize) as i32 - limit) * 64;
                let (for_row, for_column) = (step(60), step(120));
                let start = random.below(1 << 16) as i32 - row * for_row - 4 * for_column;
                assert!(rows * 60 * 64 + 4 * 120 * 64 < ONE);
                [start, for_row, for_column]
            };
            let shears = (shear(7, 7), shear(4, 4));
            let shift = first_shift(bit_depth as u8);
            with_all_vectors!(check(&input, shears, shift, ToSamples::<u16>::new(bit_depth as u8)));
            with_all_vectors!(check(&input, shears, shift, ToPrediction));
        }
    }
}
