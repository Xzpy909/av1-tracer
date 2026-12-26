//! Guessing which ways to split a square are worth trying.
//!
//! Most of the time goes into splitting squares, and many of them stay whole in the end. After a
//! square has been encoded as a single block, a few signs tell how much its cost will probably sink
//! if it is split. The logarithm of this, compared with the time that it takes, is close to a
//! weighted sum of the signs. Other signs tell before that whether the single block is worth its
//! time. The weights come from searches that tried everything, in videos and images of all kinds
//! with several qualities.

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
/// 5. Whether it has no coefficients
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
/// 8. What the draft says about the cost, compared with that of the quarters
/// 9. The same for the quarters, compared with their quarters
const INTRA: Weights<9> = Weights {
    quarters: [
        [-6.91, 1.14, 0.06, 0.32, 0.36, -0.73, 0.18, 2.21, 0.0],
        [-5.13, 0.78, 0.06, 0.44, 0.32, -0.48, 0.4, 1.51, 2.83],
        [-2.43, 0.83, -0.02, 0.21, 0.42, -0.49, 0.6, 0.45, 1.06],
    ],
    others: [
        [-9.1, 2.06, -0.01, 0.51, 0.31, -0.47, 0.27, 0.0, 0.0],
        [-4.37, 1.97, -0.3, -0.08, 0.16, -0.17, -0.14, 0.42, 0.0],
        [-1.06, 0.89, -0.3, 0.04, 0.11, 0.18, -0.15, 0.36, -1.79],
        [-0.75, -0.08, -0.69, -1.31, -0.24, -0.26, -0.44, 2.47, -3.65],
    ],
};

/// How much it is worth to try squares with 16, 32 and 64 samples on each side as a single block,
/// with the same signs. Instead of the cost, they have the guess from the draft.
const WHOLE: [[f32; 9]; 3] = [
    [3.51, 0.11, -0.14, -0.39, -0.23, 0.6, -0.21, 0.53, 0.0],
    [2.74, -0.17, -0.11, -0.53, -0.4, 0.89, -0.55, 0.24, 1.74],
    [1.81, -0.34, -0.1, 0.3, -0.21, 1.15, -0.34, -1.56, 3.18],
];

/// The same for frames with reference frames, where the signs are:
///
/// 1. Always 1
/// 2. The quantizer of the frame
/// 3. How much the contrast differs between the quarters
/// 4. The size of the blocks next to it, compared with its own
/// 5. How much of what is next to it belongs to blocks without coefficients
/// 6. How much errors in it count
const WHOLE_INTER: [[f32; 6]; 3] = [
    [1.25, 0.05, -0.08, 0.55, 0.24, 0.36],
    [0.58, 0.39, -0.12, 1.12, 0.72, 0.53],
    [-0.78, 0.57, -0.14, 1.59, 0.7, 0.73],
];

/// Hardly any square had a higher cost when the weights were learned, so they only know what is
/// worth trying up to there.
const HIGHEST_COST: f32 = 6.0;

/// Which ways to split a square are worth trying.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Worth {
    pub quarters: bool,
    pub others: bool,
}

impl<const N: usize> Weights<N> {
    /// Finds the ways to split a square that are worth more than a limit. There is one for quarters
    /// and one for the others.
    fn judge(&self, log2: usize, signs: &[f32; N], limits: [f32; 2]) -> Worth {
        let mut signs = *signs;
        if signs[1] > HIGHEST_COST {
            [signs[1], signs[2]] = [HIGHEST_COST, HIGHEST_COST.powi(2)];
        }
        let is_worth = |weights: &[f32; N], limit: f32| {
            let sum: f32 = weights.iter().zip(signs).map(|(weight, sign)| weight * sign).sum();
            sum > limit
        };
        Worth {
            quarters: log2 > 3 && is_worth(&self.quarters[log2 - 4], limits[0]),
            others: is_worth(&self.others[log2 - 3], limits[1]),
        }
    }
}

/// What is known about a square of a frame without reference frames before it is encoded. The
/// numbers are the signs from the fourth on.
#[derive(Clone, Copy)]
pub(super) struct Signs {
    others: [f32; 6],
    /// What the draft says about the cost
    cost: f32,
}

impl Signs {
    fn with_cost(&self, cost: f32) -> [f32; 9] {
        let [a, b, c, d, e, f] = self.others;
        [1.0, cost, cost * cost, a, b, c, d, e, f]
    }
}

impl Search<'_> {
    /// Finds out what tells how to split a square of a frame without reference frames. This must
    /// happen before the square is encoded.
    pub(super) fn find_signs(&mut self, square: Square) -> Signs {
        let length = square.length4();
        let weight =
            self.frame.quality.average_weight((square.row, square.column), (length, length));
        self.quality.start_block(weight);
        let price = self.quality.estimate_prices[0] / (length * length * 16) as f32;
        let [whole, quarters, smaller] =
            [0, 1, 2].map(|splits| logarithm(self.draft.parts(square, splits) * price));
        let others = [
            self.quantizer_sign(),
            self.contrast_range(square),
            self.edges.sizes_around(square),
            weight.log2(),
            whole - quarters,
            quarters - smaller,
        ];
        Signs { others, cost: whole }
    }

    /// The quantizer of the frame as a sign.
    fn quantizer_sign(&self) -> f32 {
        f32::from(self.frame.header.quantization.base_index) / 64.0 - 2.0
    }

    /// Whether it is worth trying a square of a frame with reference frames as a single block.
    pub(super) fn is_whole_worth_inter(&self, square: Square) -> bool {
        if square.log2 == 3 {
            return true;
        }
        let length = square.length4();
        let weight =
            self.frame.quality.average_weight((square.row, square.column), (length, length));
        let signs = [
            1.0,
            self.quantizer_sign(),
            self.contrast_range(square),
            self.edges.sizes_around(square),
            self.edges.share_of_skips(square),
            weight.log2(),
        ];
        let sum: f32 = WHOLE_INTER[square.log2 - 4].iter().zip(signs).map(|(a, b)| a * b).sum();
        sum > self.effort.whole
    }

    /// Whether it is worth trying a square as a single block.
    pub(super) fn is_whole_worth(&self, square: Square, signs: &Signs) -> bool {
        // In most JPEG files, the color planes have only half as many rows and columns. A transform
        // there belongs to this many luma samples.
        if square.log2 == 4 && self.frame.jpeg_share.is_some() {
            return true;
        }
        let signs = signs.with_cost(signs.cost);
        let sum: f32 = WHOLE[square.log2 - 4].iter().zip(signs).map(|(a, b)| a * b).sum();
        sum > self.effort.whole
    }

    /// Guesses which ways to split a square are worth trying, after it has been encoded as a single
    /// block with a certain cost. The signs are those from before, if there are no reference
    /// frames.
    pub(super) fn guess_worth(
        &mut self,
        square: Square,
        signs: Option<&Signs>,
        block: &PlannedBlock,
        cost: f32,
    ) -> Worth {
        let samples = (block.size.width() * block.size.height()) as f32;
        let logarithm = |cost: f32| logarithm(cost / samples);
        let cost = logarithm(cost);
        let limits = [self.effort.quarters, self.effort.others];
        if let Some(signs) = signs {
            return INTRA.judge(square.log2, &signs.with_cost(cost), limits);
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
            f32::from(u8::from(block.skip)),
            logarithm(saving),
            logarithm(lowest),
            self.quantizer_sign(),
        ];
        INTER.judge(square.log2, &signs, limits)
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

/// The logarithm of the cost for each sample.
fn logarithm(cost: f32) -> f32 {
    (cost + 1.0 / 512.0).log2() + 6.0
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
        let guess = |signs| [3, 4, 5, 6].map(|log2| INTER.judge(log2, &signs, [0.0; 2]));
        // Nearly free, and next to blocks without coefficients
        assert_eq!(guess([1.0, -2.8, 7.84, 1.0, 1.0, -3.0, -2.9, 0.0]), [NOTHING; 4]);
        // Expensive, and with much better motion for the parts. Large squares are split into
        // quarters.
        let expected = [ONLY_OTHERS, EVERYTHING, EVERYTHING, ONLY_QUARTERS];
        assert_eq!(guess([1.0, 2.5, 6.25, 1.0, 0.0, 1.5, -0.5, 0.0]), expected);
    }

    #[test]
    fn tells_what_is_worth_trying_in_other_frames() {
        let guess = |signs, limit| [3, 4, 5, 6].map(|log2| INTRA.judge(log2, &signs, [limit; 2]));
        // Nearly free
        assert_eq!(guess([1.0, -2.0, 4.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0], 0.0), [NOTHING; 4]);
        // Expensive, next to small blocks, and with less contrast in some quarters
        let signs = [1.0, 4.0, 16.0, 0.0, 4.0, -1.0, 0.0, 0.0, 0.0];
        let [small, large] = [ONLY_OTHERS, ONLY_QUARTERS];
        assert_eq!(guess(signs, 0.0), [small, large, large, large]);
        // The same if there is more time
        assert_eq!(guess(signs, -3.0), [small, EVERYTHING, EVERYTHING, large]);
        // Far more expensive than anything that the weights know
        let signs = [1.0, 10.0, 100.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        assert_eq!(guess(signs, 0.0), [small, large, large, large]);
    }

    #[test]
    fn variances() {
        let lines = [[0, 4], [0, 4], [2, 2]];
        assert_eq!(variance(lines.iter().map(|line| &line[..])), 8.0 / 3.0);
        assert_eq!(variance([[4095; 32]; 32].iter().map(|line| &line[..])), 0.0);
    }
}
