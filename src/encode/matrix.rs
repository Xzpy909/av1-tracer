//! Quantizer matrices, which make the steps larger for high frequencies. People do not see errors
//! there as well as in low ones.

use super::quantizer::SCALE;
use crate::block::TxSize;
use crate::simd::{dispatch, Floats, Simd};
use crate::tile::coefficients::QuantizerMatrix;
use crate::transform::TxType;

/// The matrices of a plane for all sizes of transforms, or none.
#[derive(Default)]
pub(super) struct Matrices(Vec<Matrix>);

/// The matrix for the transforms of a size. The coefficients go column after column.
pub(super) struct Matrix {
    /// The step of the decoder for each coefficient. Those are rounded to whole numbers.
    pub steps: Vec<u32>,
    /// The inverse of how much larger each of them is than without a matrix. It says how well errors
    /// are seen.
    inverse: Vec<f32>,
    /// The squares of what `inverse` is the inverse of. They turn the squares of scaled coefficients
    /// into those of the original ones.
    squares: Vec<f32>,
    /// The same as `inverse` for `ForwardTransform::finish_all`, if it takes this size. Each column
    /// comes for all kernels. The last one is `Kernel::Identity`, which does not go with a matrix.
    pub all_ways: Vec<f32>,
    /// How much squared errors count that are the same for all coefficients.
    average: f32,
    /// What makes up for the different averages of the sizes. With it, the choice of a size does not
    /// depend on them.
    pub weight: f32,
}

impl Matrices {
    /// The matrices with a certain level, for a plane with these steps. Those with lower levels
    /// differ more between low and high frequencies, and there are none for the level 15.
    pub fn new(level: u8, plane: usize, steps: [u32; 2]) -> Self {
        if level > 14 {
            return Matrices::default();
        }
        // Large transforms have only the lower half of the frequencies. There are no transforms with
        // 4x32 samples, so what comes out for them does not matter.
        let sizes = (2..6).flat_map(|width| (2..6).map(move |height| (width, height)));
        let new = |(width, height)| Matrix::new((level, plane), (width, height), steps);
        let mut matrices = Matrices(sizes.map(new).collect());
        let average = matrices.average();
        matrices.0.iter_mut().for_each(|matrix| matrix.weight = average / matrix.average);
        matrices
    }

    /// The matrix for a transform. Some types do not have one.
    pub fn get(&self, size: TxSize, kind: TxType) -> Option<&Matrix> {
        self.for_size(size).filter(|_| (kind as u8) < TxType::Identity as u8)
    }

    /// How much squared errors count that are the same for all coefficients, for transforms of any
    /// size. Without matrices, all errors count the same.
    pub fn average(&self) -> f32 {
        self.for_size(TxSize::T16x16).map_or(1.0, |matrix| matrix.average)
    }

    /// The matrix for the transforms of a size, for those types that have one.
    pub fn for_size(&self, size: TxSize) -> Option<&Matrix> {
        let index = |log2: usize| log2.min(5) - 2;
        self.0.get(index(size.width_log2()) * 4 + index(size.height_log2()))
    }
}

impl Matrix {
    fn new(
        (level, plane): (u8, usize),
        (width_log2, height_log2): (usize, usize),
        steps: [u32; 2],
    ) -> Self {
        let matrix = QuantizerMatrix::new(level, plane.min(1), width_log2, height_log2);
        let places = (0..1 << width_log2).flat_map(|x| (0..1 << height_log2).map(move |y| (x, y)));
        let usual_step = |index: usize| steps[usize::from(index > 0)];
        // The factors are in units of 1/32.
        let step = |(index, (x, y))| (usual_step(index) * matrix.get(x, y) + 16) >> 5;
        let own_steps: Vec<u32> = places.enumerate().map(step).collect();
        let inverse = |(index, &step): (usize, &u32)| usual_step(index) as f32 / step as f32;
        let inverse: Vec<f32> = own_steps.iter().enumerate().map(inverse).collect();
        let squares = inverse.iter().map(|&inverse| inverse.powi(-2)).collect();
        let average = inverse.iter().map(|v| v * v).sum::<f32>() / inverse.len() as f32;
        let mut all_ways = Vec::new();
        if width_log2.max(height_log2) <= 4 {
            for column in inverse.chunks_exact(1 << height_log2) {
                all_ways.extend_from_slice(&column.repeat(3));
                all_ways.resize(all_ways.len() + column.len(), 1.0);
            }
        }
        Matrix { steps: own_steps, inverse, squares, all_ways, average, weight: 1.0 }
    }

    /// Divides coefficients by their factors, so that they all have steps of the same size.
    pub fn scale(&self, coefficients: &mut [f32]) {
        for (value, inverse) in coefficients.iter_mut().zip(&self.inverse) {
            *value *= inverse;
        }
    }

    /// The part of a squared error that is seen, given its scaled coefficients.
    pub fn visible_error(&self, error: f32, coefficients: &[f32]) -> f32 {
        let [visible, all] = add_up_squares(coefficients, &self.squares);
        // Large transforms do not store the highest frequencies.
        let lost = (error - all / SCALE).max(0.0);
        let last = self.inverse[self.inverse.len() - 1];
        (visible / SCALE + lost * last * last) * self.weight
    }
}

dispatch! {
    /// The sum of the squares of at least 16 values, and the same after they have been multiplied
    /// with their weights.
    fn add_up_squares(values: &[f32], weights: &[f32]) -> [f32; 2] = add_up_squares_with;
}

#[inline(always)]
fn add_up_squares_with<S: Simd>(simd: S, values: &[f32], weights: &[f32]) -> [f32; 2] {
    // All processors have to add up the squares in the same order.
    add_up_squares_of_eight(simd.eight(), values, weights)
}

#[inline(always)]
fn add_up_squares_of_eight<S: Simd>(simd: S, values: &[f32], weights: &[f32]) -> [f32; 2] {
    // An addition takes longer than it takes to start the next one, so there are two of each sum.
    let mut sums = [[simd.floats(0.0); 2]; 2];
    let parts = values.chunks_exact(8 * 2).zip(weights.chunks_exact(8 * 2));
    for (values, weights) in parts {
        for (i, [plain, weighted]) in sums.iter_mut().enumerate() {
            let values = simd.load_floats(&values[8 * i..]);
            let squares = values * values;
            *plain = *plain + squares;
            *weighted = *weighted + squares * simd.load_floats(&weights[8 * i..]);
        }
    }
    // Without a closure, which the compiler would make a slow function of its own
    let mut parts = [[0.0; 8]; 2];
    (sums[0][0] + sums[1][0]).store(&mut parts[0]);
    (sums[0][1] + sums[1][1]).store(&mut parts[1]);
    [parts[0].iter().sum(), parts[1].iter().sum()]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::quantizer::Quantizer;
    use crate::encode::tests::Random;
    use crate::encode::transform::ForwardTransform;
    use crate::simd::with_all_vectors;

    #[test]
    fn sums_of_squares_are_the_same() {
        let mut random = Random::new(1);
        for count in [16, 32, 64, 256, 1024] {
            let mut numbers = |most| (0..count).map(|_| random.below(most) as f32 / 7.0).collect();
            let (values, weights): (Vec<f32>, Vec<f32>) = (numbers(20_000), numbers(100));
            let sums = add_up_squares(&values, &weights);
            let exact = |weights: &[f32]| -> f64 {
                let parts = values.iter().zip(weights);
                parts.map(|(&value, &weight)| f64::from(value).powi(2) * f64::from(weight)).sum()
            };
            for (sum, exact) in sums.into_iter().zip([exact(&vec![1.0; count]), exact(&weights)]) {
                assert!((f64::from(sum) / exact - 1.0).abs() < 1e-5, "{sum} {exact}");
            }
            with_all_vectors!(check_sums(&values, &weights, sums));
        }
    }

    fn check_sums<S: Simd>(simd: S, values: &[f32], weights: &[f32], expected: [f32; 2]) {
        assert_eq!(add_up_squares_with(simd, values, weights), expected);
    }

    /// Decoders round the steps to whole numbers, which makes a difference if these are small.
    #[test]
    fn matrices_know_the_steps_of_the_decoder() {
        let size = TxSize::T8x8;
        for steps in [[4, 4], [15, 17], [60, 73]] {
            let matrices = Matrices::new(11, 0, steps);
            let matrix = matrices.for_size(size).expect("all sizes have one");
            let mut decoded = vec![50; 64];
            let quantizer = Quantizer { steps, bit_depth: 8 }.inverse(size);
            quantizer.run(&mut decoded, Some(&matrix.steps));
            let mut coefficients: Vec<f32> =
                decoded.into_iter().map(|value| value as f32).collect();
            matrix.scale(&mut coefficients);
            for (index, coefficient) in coefficients.into_iter().enumerate() {
                let levels = coefficient / steps[usize::from(index > 0)] as f32;
                assert!((levels - 50.0).abs() < 1e-3, "{levels} for {steps:?} at {index}");
            }
        }
    }

    #[test]
    fn fine_texture_is_less_visible() {
        let size = TxSize::T16x16;
        let matrices = Matrices::new(6, 0, [1000; 2]);
        let average = matrices.average();
        assert!(average > 0.1 && average < 0.7);
        let matrix = matrices.get(size, TxType::DctDct).expect("this type has one");
        assert!(matrices.get(size, TxType::Identity).is_none());
        let mut transform = ForwardTransform::default();
        let mut share = |sample: fn(usize) -> i16| {
            let differences: Vec<i16> = (0..256).map(sample).collect();
            let error = differences.iter().map(|&v| f32::from(v).powi(2)).sum::<f32>();
            transform.start(size);
            let coefficients = transform.run(TxType::DctDct, &differences, 0);
            matrix.scale(coefficients);
            matrix.visible_error(error, coefficients) / error
        };
        assert!((share(|_| 50) - 1.0).abs() < 0.01);
        let fine = share(|i| ((i + i / 16) % 2) as i16 * 100 - 50);
        assert!(fine < 0.3 * average, "{fine} and {average}");
        let mixed = share(|i| ((i + i / 16) % 2) as i16 * 100);
        assert!((mixed - (1.0 + fine) / 2.0).abs() < 0.01, "{mixed}");

        assert!(Matrices::new(15, 0, [1000; 2]).get(size, TxType::DctDct).is_none());
        assert_eq!(Matrices::new(15, 0, [1000; 2]).average(), 1.0);
    }
}
