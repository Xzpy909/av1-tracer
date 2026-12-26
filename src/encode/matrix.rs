//! Quantizer matrices, which make the steps larger for high frequencies. People do not see errors
//! there as well as in low ones.

use super::quantizer::SCALE;
use crate::block::TxSize;
use crate::tile::coefficients::QuantizerMatrix;
use crate::transform::TxType;

/// The matrices of a plane for all sizes of transforms, or none.
#[derive(Default)]
pub(super) struct Matrices(Vec<Matrix>);

/// The matrix for the transforms of a size. The coefficients go column after column.
pub(super) struct Matrix {
    /// How much larger the step of each coefficient is, in units of 1/32.
    factors: Vec<u8>,
    /// The inverse of each factor. It says how well errors are seen.
    inverse: Vec<f32>,
    /// The same for `ForwardTransform::finish_all`, if it takes this size. Each column comes for all
    /// kernels. The last one is `Kernel::Identity`, which does not go with a matrix.
    pub all_ways: Vec<f32>,
    /// How much squared errors count that are the same for all coefficients.
    average: f32,
    /// What makes up for the different averages of the sizes. With it, the choice of a size does not
    /// depend on them.
    pub weight: f32,
}

impl Matrices {
    /// The matrices with a certain level. Those with lower levels differ more between low and high
    /// frequencies, and there are none for the level 15.
    pub fn new(level: u8, plane: usize) -> Self {
        if level > 14 {
            return Matrices::default();
        }
        // Large transforms have only the lower half of the frequencies. There are no transforms with
        // 4x32 samples, so what comes out for them does not matter.
        let sizes = (2..6).flat_map(|width| (2..6).map(move |height| (width, height)));
        let all = sizes.map(|(width, height)| Matrix::new(level, plane, width, height)).collect();
        let mut matrices = Matrices(all);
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
    fn new(level: u8, plane: usize, width_log2: usize, height_log2: usize) -> Self {
        let matrix = QuantizerMatrix::new(level, plane.min(1), width_log2, height_log2);
        let places = (0..1 << width_log2).flat_map(|x| (0..1 << height_log2).map(move |y| (x, y)));
        let factors: Vec<u8> = places.map(|(x, y)| matrix.get(x, y) as u8).collect();
        let inverse: Vec<f32> = factors.iter().map(|&factor| 32.0 / f32::from(factor)).collect();
        let average = inverse.iter().map(|v| v * v).sum::<f32>() / inverse.len() as f32;
        let mut all_ways = Vec::new();
        if width_log2.max(height_log2) <= 4 {
            for column in inverse.chunks_exact(1 << height_log2) {
                all_ways.extend_from_slice(&column.repeat(3));
                all_ways.resize(all_ways.len() + column.len(), 1.0);
            }
        }
        Matrix { factors, inverse, all_ways, average, weight: 1.0 }
    }

    /// The factor for the step of a coefficient, in units of 1/32.
    pub fn factor(&self, index: usize) -> u32 {
        u32::from(self.factors[index])
    }

    /// What to multiply the coefficients by, so that they all have steps of the same size.
    pub fn inverse(&self) -> &[f32] {
        &self.inverse
    }

    /// Divides coefficients by their factors, so that they all have steps of the same size.
    pub fn scale(&self, coefficients: &mut [f32]) {
        for (value, inverse) in coefficients.iter_mut().zip(&self.inverse) {
            *value *= inverse;
        }
    }

    /// The part of a squared error that is seen, given its scaled coefficients.
    pub fn visible_error(&self, error: f32, coefficients: &[f32]) -> f32 {
        const LANES: usize = 8;
        let (mut visible, mut all) = ([0.0; LANES], [0.0; LANES]);
        let parts = coefficients.chunks_exact(LANES).zip(self.inverse.chunks_exact(LANES));
        for (values, inverse) in parts {
            for i in 0..LANES {
                let original = values[i] / inverse[i];
                visible[i] += values[i] * values[i];
                all[i] += original * original;
            }
        }
        // Large transforms do not store the highest frequencies.
        let lost = (error - all.iter().sum::<f32>() / SCALE).max(0.0);
        let last = self.inverse[self.inverse.len() - 1];
        (visible.iter().sum::<f32>() / SCALE + lost * last * last) * self.weight
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::transform::ForwardTransform;

    #[test]
    fn fine_texture_is_less_visible() {
        let size = TxSize::T16x16;
        let matrices = Matrices::new(6, 0);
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

        assert!(Matrices::new(15, 0).get(size, TxType::DctDct).is_none());
        assert_eq!(Matrices::new(15, 0).average(), 1.0);
    }
}
