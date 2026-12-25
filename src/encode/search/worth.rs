//! Guessing which ways to split a square are worth trying.
//!
//! Most of the time goes into splitting squares, and many of them stay whole in the end. After a
//! square has been encoded as a single block, a few signs tell how much its cost will probably sink
//! if it is split. The logarithm of this, compared with the time that it takes, is close to a
//! weighted sum of the signs. The weights come from a search that tried everything: with 16 clips
//! of all kinds and five qualities for frames that are predicted from others, and with 19 images
//! and three qualities for the rest. It went through 3.7 million squares.

use super::super::plan::{InterMode, PlannedBlock, Square};
use super::Search;
use crate::tile::MotionMode;

/// What the signs say about squares of all sizes. The weighted sum of the signs is the logarithm of
/// how much a way to split a square is worth. For a usual frame, this has to be positive.
struct Weights<const N: usize> {
    /// For splitting squares with 16, 32 and 64 samples on each side into quarters
    quarters: [[f32; N]; 3],
    /// For all other ways to split squares, with 8 to 64 samples on each side
    others: [[f32; N]; 4],
}

/// The signs for frames with reference frames. The costs are logarithms, and for each sample. In
/// this order:
///
/// 1. Always 1
/// 2. The cost as a single block
/// 3. The square of this number
/// 4. Whether it is predicted from other frames
/// 5. How much of what is next to it belongs to blocks without coefficients
/// 6. How much less the errors of the prediction would cost with the best motion for each part
/// 7. What the errors of the prediction would cost then
/// 8. The quantizer of the frame
const INTER: Weights<8> = Weights {
    quarters: [
        [-3.37, 2.41, -0.12, 1.34, 0.41, 0.52, -0.54, 1.06],
        [-0.24, 1.69, -0.14, 0.92, 0.24, 0.53, -0.58, 0.95],
        [0.97, 1.17, -0.09, 1.04, 0.03, 0.41, -0.5, 0.82],
    ],
    others: [
        [-4.77, 2.04, -0.04, 1.15, 0.69, 0.17, -0.23, 1.14],
        [-2.32, 1.92, -0.32, 2.04, -0.06, 0.37, -0.64, 0.8],
        [-0.94, 0.88, -0.45, 1.93, -0.59, 0.28, -0.65, 0.5],
        [-2.06, 0.07, -0.47, 2.37, -1.35, 0.08, -0.7, 0.36],
    ],
};

/// The signs for images and other frames without reference frames. The first three are the same.
/// Then:
///
/// 4. The quantizer of the frame
/// 5. How much the contrast differs between the quarters
/// 6. The size of the blocks next to it, compared with its own
/// 7. How much errors in it count
const INTRA: Weights<7> = Weights {
    quarters: [
        [-5.93, 2.34, -0.2, -0.08, 0.26, -0.69, -1.07],
        [-1.59, 1.42, -0.2, -0.14, 0.21, -0.44, -0.97],
        [0.26, 1.18, -0.16, -0.21, 0.25, -0.02, -0.97],
    ],
    others: [
        [-9.06, 2.77, -0.19, 0.21, 0.21, -0.64, -0.57],
        [-3.21, 2.09, -0.39, 0.04, 0.17, -0.25, -0.84],
        [-0.37, 0.7, -0.26, 0.35, 0.04, 0.19, -0.61],
        [0.56, -0.41, -0.51, -0.35, -0.15, 0.04, -1.48],
    ],
};

/// Hardly any square had a higher cost when the weights were learned. Then they say nothing, and
/// all ways are tried.
const HIGHEST_COST: f32 = 6.0;

/// Which ways to split a square are worth trying.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Worth {
    pub quarters: bool,
    pub others: bool,
}

impl<const N: usize> Weights<N> {
    /// Finds the ways to split a square that are worth more than a limit.
    fn judge(&self, log2: usize, signs: &[f32; N], limit: f32) -> Worth {
        let is_worth = |weights: &[f32; N]| {
            let sum: f32 = weights.iter().zip(signs).map(|(weight, sign)| weight * sign).sum();
            sum > limit || signs[1] > HIGHEST_COST
        };
        Worth {
            quarters: log2 > 3 && is_worth(&self.quarters[log2 - 4]),
            others: is_worth(&self.others[log2 - 3]),
        }
    }
}

impl Search<'_> {
    /// Guesses which ways to split a square are worth trying, after it has been encoded as a single
    /// block with a certain cost.
    pub(super) fn guess_worth(&mut self, square: Square, block: &PlannedBlock, cost: f32) -> Worth {
        let samples = (block.size.width() * block.size.height()) as f32;
        let logarithm = |cost: f32| (cost / samples + 1.0 / 512.0).log2() + 6.0;
        let cost = logarithm(cost);
        let quantizer = f32::from(self.frame.header.quantization.base_index) / 64.0 - 2.0;
        if self.frame.inter.is_none() {
            let size = (block.size.width4(), block.size.height4());
            let weight = self.frame.quality.average_weight((block.row, block.column), size);
            let signs = [
                1.0,
                cost,
                cost * cost,
                quantizer,
                self.contrast_range(square),
                self.edges.sizes_around(square),
                weight.log2(),
            ];
            return INTRA.judge(square.log2, &signs, self.effort.lowest_worth);
        }
        let [mut saving, mut lowest] = [0.0; 2];
        if let Some(mode) = block.inter {
            let price = self.quality.estimate_prices[0];
            let mode = InterMode { motion_mode: MotionMode::Simple, ..mode };
            lowest = self.inter.memory.lowest((block.row, block.column), block.size) * price;
            saving = (self.difference(block, &mode) * price - lowest).max(0.0);
        }
        let signs = [
            1.0,
            cost,
            cost * cost,
            f32::from(u8::from(block.inter.is_some())),
            self.edges.share_of_skips(square),
            logarithm(saving),
            logarithm(lowest),
            quantizer,
        ];
        INTER.judge(square.log2, &signs, self.effort.lowest_worth)
    }

    /// How much the contrast differs between the quarters of a square: the logarithm of the highest
    /// variance of their samples, compared with the lowest one.
    fn contrast_range(&self, square: Square) -> f32 {
        let unit = f32::from(1u16 << (self.frame.sequence.info.bit_depth - 8));
        let mut contrasts = square.quarters().map(|quarter| {
            let columns = quarter.column * 4..(quarter.column + quarter.length4()) * 4;
            let rows = quarter.row * 4..(quarter.row + quarter.length4()) * 4;
            let lines = rows.map(|row| self.frame.source[0].row(row, columns.clone()));
            (variance(lines) / unit.powi(2) + 1.0).log2()
        });
        contrasts.sort_by(f32::total_cmp);
        contrasts[3] - contrasts[0]
    }
}

/// The variance of the samples in some lines.
fn variance<'a>(lines: impl Iterator<Item = &'a [u16]>) -> f32 {
    let (mut count, mut sum, mut squares) = (0, 0, 0);
    for line in lines {
        count += line.len();
        sum += line.iter().map(|&sample| u32::from(sample)).sum::<u32>();
        // At most 32 numbers with 24 bits
        let line_squares: u32 = line.iter().map(|&sample| u32::from(sample).pow(2)).sum();
        squares += u64::from(line_squares);
    }
    let average = f64::from(sum) / count as f64;
    (squares as f64 / count as f64 - average.powi(2)) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    const NOTHING: Worth = Worth { quarters: false, others: false };
    const ONLY_QUARTERS: Worth = Worth { quarters: true, others: false };
    const ONLY_OTHERS: Worth = Worth { quarters: false, others: true };
    const EVERYTHING: Worth = Worth { quarters: true, others: true };

    #[test]
    fn tells_what_is_worth_trying_in_inter_frames() {
        let guess = |signs| [3, 4, 5, 6].map(|log2| INTER.judge(log2, &signs, 0.0));
        // Nearly free, and next to blocks without coefficients
        assert_eq!(guess([1.0, -2.8, 7.84, 1.0, 1.0, -3.0, -2.9, 0.0]), [NOTHING; 4]);
        // Expensive, and with much better motion for the parts. Large squares are split into
        // quarters.
        let expected = [ONLY_OTHERS, EVERYTHING, EVERYTHING, ONLY_QUARTERS];
        assert_eq!(guess([1.0, 2.5, 6.25, 1.0, 0.0, 1.5, -0.5, 0.0]), expected);
    }

    #[test]
    fn tells_what_is_worth_trying_in_other_frames() {
        let guess = |signs, limit| [3, 4, 5, 6].map(|log2| INTRA.judge(log2, &signs, limit));
        // Nearly free
        assert_eq!(guess([1.0, -2.0, 4.0, 0.0, 0.5, 0.0, 0.0], 0.0), [NOTHING; 4]);
        // Expensive, next to small blocks, and with less contrast in some quarters
        let signs = [1.0, 4.0, 16.0, 0.0, 4.0, -1.0, 0.0];
        let [small, large] = [ONLY_OTHERS, ONLY_QUARTERS];
        assert_eq!(guess(signs, 0.0), [small, large, large, large]);
        // The same if there is more time
        assert_eq!(guess(signs, -2.0), [small, EVERYTHING, EVERYTHING, large]);
        // Far more expensive than anything that the weights know
        let signs = [1.0, 10.0, 100.0, 0.0, 0.0, 0.0, 0.0];
        assert_eq!(guess(signs, 0.0), [small, EVERYTHING, EVERYTHING, EVERYTHING]);
    }

    #[test]
    fn variances() {
        let lines = [[0, 4], [0, 4], [2, 2]];
        assert_eq!(variance(lines.iter().map(|line| &line[..])), 8.0 / 3.0);
        assert_eq!(variance([[4095; 32]; 32].iter().map(|line| &line[..])), 0.0);
    }
}
